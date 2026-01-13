import torch

import torch.nn.functional as F
from einops import rearrange, repeat
from functools import lru_cache
import triton
import triton.language as tl

# ============================================================================
# Triton-accelerated CompressK Implementation
# ============================================================================

@triton.jit
def compress_mean_kernel(
    input_ptr,
    output_ptr,
    num_chunks,
    kernel_size: tl.constexpr,
    head_num_k: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel for computing mean over chunks.

    Args:
        input_ptr: Input tensor [num_chunks, kernel_size, head_num_k, head_dim]
        output_ptr: Output tensor [num_chunks, head_num_k, head_dim]
        num_chunks: Number of chunks
        kernel_size: Size of each chunk to average over
        head_num_k: Number of heads (compile-time)
        head_dim: Head dimension (compile-time)
        BLOCK_SIZE: Block size for memory access
    """
    # Program IDs
    pid_chunk = tl.program_id(0)  # [0, num_chunks)
    pid_head = tl.program_id(1)   # [0, head_num_k)

    # Boundary check
    if pid_chunk >= num_chunks or pid_head >= head_num_k:
        return

    # Accumulator
    acc = tl.zeros([head_dim], dtype=tl.float32)

    # Sum over kernel_size dimension
    for i in range(kernel_size):
        # Compute input offset
        offset = pid_chunk * kernel_size * head_num_k * head_dim + i * head_num_k * head_dim + pid_head * head_dim

        # Load vector
        x = tl.load(
            input_ptr + offset + tl.arange(0, BLOCK_SIZE),
            mask=tl.arange(0, BLOCK_SIZE) < head_dim,
            other=0.0
        ).to(tl.float32)

        # Accumulate
        acc = acc + x

    # Compute mean
    acc = acc / kernel_size

    # Store result
    out_offset = pid_chunk * head_num_k * head_dim + pid_head * head_dim
    tl.store(
        output_ptr + out_offset + tl.arange(0, BLOCK_SIZE),
        acc,
        mask=tl.arange(0, BLOCK_SIZE) < head_dim
    )


def compress_k_triton(filtered_k, kernel_size, head_num_k, head_dim):
    """
    Triton-accelerated compression using mean pooling.

    Args:
        filtered_k: [num_chunks * kernel_size, head_num_k, head_dim]
        kernel_size: Size of each chunk
        head_num_k: Number of key heads
        head_dim: Head dimension

    Returns:
        compressed_k: [num_chunks, head_num_k, head_dim]
    """
    # Reshape input to [num_chunks, kernel_size, head_num_k, head_dim]
    num_elements = filtered_k.shape[0]
    num_chunks = num_elements // kernel_size

    filtered_k = filtered_k.view(num_chunks, kernel_size, head_num_k, head_dim)

    # Allocate output
    compressed_k = torch.empty(
        (num_chunks, head_num_k, head_dim),
        dtype=filtered_k.dtype,
        device=filtered_k.device
    )

    # Choose BLOCK_SIZE based on head_dim (power of 2 for efficiency)
    BLOCK_SIZE = min(128, triton.next_power_of_2(head_dim))

    # Launch kernel
    grid = (num_chunks, head_num_k)
    compress_mean_kernel[grid](
        filtered_k,
        compressed_k,
        num_chunks,
        kernel_size,
        head_num_k,
        head_dim,
        BLOCK_SIZE,
    )

    return compressed_k


class CompressKTriton(torch.nn.Module):
    """
    Triton-accelerated version of CompressK.
    """
    def __init__(self, head_num_k, head_dim, kernel_size, kernel_stride=16):
        super().__init__()
        self.kernel_size = kernel_size
        self.head_num_k = head_num_k
        self.head_dim = head_dim
        self.kernel_stride = kernel_stride

    def forward(self, k: torch.Tensor, cu_seqlens):
        """
        Forward pass using Triton kernel.

        Args:
            k: Input key tensor of shape (total_seq_len, num_heads, head_dim)
            cu_seqlens: Cumulative sequence lengths

        Returns:
            compressed_k: Compressed key tensor
            cu_seqlens_compressed: Updated cumulative sequence lengths
        """
        # Compute chunk metadata (reuse existing function)
        filtered_k_indices, cu_seqlens_compressed = calc_chunks_with_stride(
            cu_seqlens, self.kernel_size, self.kernel_stride
        )

        # Extract filtered key vectors
        filtered_k = k.index_select(0, filtered_k_indices.view(-1))

        # Call Triton-accelerated compression
        compressed_k = compress_k_triton(
            filtered_k,
            self.kernel_size,
            self.head_num_k,
            self.head_dim
        )

        return compressed_k, cu_seqlens_compressed


def triton_get_compress_k(key_states, attention_mask,
                          layer,
                          forward_batch,
                          compress_k: CompressK,
                          compress_k2: CompressK,
                          batch_id=0):
    """
    Triton-accelerated version of get_compress_k.

    This function uses Triton kernels for faster key compression.

    Args:
        key_states: Key states tensor
        attention_mask: Attention mask
        layer: Transformer layer
        forward_batch: Forward batch info
        compress_k: CompressK for stride=16
        compress_k2: CompressK for stride=64
        batch_id: Batch ID

    Returns:
        compressed_k1, cu_seqlens1, compressed_k2, cu_seqlens2
    """
    req_id = forward_batch.req_pool_indices[batch_id]

    req_to_token_pool = forward_batch.req_to_token_pool
    past_compress_k1_token_num = req_to_token_pool.compress_k1_len[req_id]
    past_compress_k2_token_num = req_to_token_pool.compress_k2_len[req_id]

    token_num = forward_batch.seq_lens_cpu[batch_id].item()

    # Compression parameters
    k1_stride = 16
    k1_l = 32
    k2_stride = 64
    k2_l = 128

    token_to_kv_pool = forward_batch.token_to_kv_pool

    key_cache, _ = token_to_kv_pool.get_kv_buffer(layer.layer_id)

    # Get contiguous key from key cache
    key_cache = key_cache.view(
        -1, layer.tp_k_head_num, layer.head_dim
    )[req_to_token_pool.req_to_token[req_id][:token_num]]

    k1 = key_cache[(past_compress_k1_token_num * k1_stride):token_num, :, :]
    k2 = key_cache[(past_compress_k2_token_num * k2_stride):token_num, :, :]

    new_k1_num, new_k2_num = 0, 0

    # Create Triton compress modules
    compress_k_triton = CompressKTriton(layer.tp_k_head_num, layer.head_dim, k1_l, k1_stride)
    compress_k2_triton = CompressKTriton(layer.tp_k_head_num, layer.head_dim, k2_l, k2_stride)

    # Compress k1
    if k1.shape[0] >= k1_l:
        seq_len = k1.shape[0]
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=k1.device)
        compressed_k1, compressed_cu_seqlens = compress_k_triton(k1, cu_seqlens)
        new_k1_num = (seq_len - k1_l) // k1_stride + 1

        sparse_16_loc_one_batch = forward_batch.sparse_16_loc[
            torch.sum(forward_batch.token_num_sparse_16_cpu[:batch_id])
            : torch.sum(forward_batch.token_num_sparse_16_cpu[:batch_id + 1])]

        token_to_kv_pool.set_kv_buffer(
            layer, sparse_16_loc_one_batch, compressed_k1, compressed_k1, None, None
        )

    # Compress k2
    if k2.shape[0] >= k2_l:
        seq_len = k2.shape[0]
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=k2.device)
        compressed_k2, compressed_cu_seqlens2 = compress_k2_triton(k2, cu_seqlens)
        new_k2_num = (seq_len - k2_l) // k2_stride + 1

        sparse_64_loc_one_batch = forward_batch.sparse_64_loc[
            torch.sum(forward_batch.token_num_sparse_64_cpu[:batch_id])
            : torch.sum(forward_batch.token_num_sparse_64_cpu[:batch_id + 1])]

        token_to_kv_pool.set_kv_buffer(
            layer, sparse_64_loc_one_batch, compressed_k2, compressed_k2, None, None
        )

    # Read back compressed keys
    compressed_k1, _ = token_to_kv_pool.get_kv_buffer(layer.layer_id)
    compressed_k1 = compressed_k1[req_to_token_pool.req_to_sparse_16_token[req_id][:req_to_token_pool.compress_k1_len[req_id] + new_k1_num]]
    compressed_cu_seqlens = torch.tensor([0, compressed_k1.shape[0]], device=compressed_k1.device, dtype=torch.int32)

    compressed_k2, _ = token_to_kv_pool.get_kv_buffer(layer.layer_id)
    compressed_k2 = compressed_k2[req_to_token_pool.req_to_sparse_64_token[req_id][:req_to_token_pool.compress_k2_len[req_id] + new_k2_num]]
    compressed_cu_seqlens2 = torch.tensor([0, compressed_k2.shape[0]], device=compressed_k2.device, dtype=torch.int32)

    return compressed_k1, compressed_cu_seqlens, compressed_k2, compressed_cu_seqlens2
