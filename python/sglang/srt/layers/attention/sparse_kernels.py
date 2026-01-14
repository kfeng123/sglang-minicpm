import torch
import triton
import triton.language as tl

# ============================================================================
# Triton Kernels for CompressK
# ============================================================================

@triton.jit
def compress_mean_kernel(
    key_ptr,
    filtered_k_indices_ptr,
    output_ptr,
    num_chunks,
    kernel_size: tl.constexpr,
    head_num_k: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Triton kernel for compressing key tensor using mean pooling over selected indices.

    Replaces PyTorch operations:
        filtered_k = k.index_select(0, filtered_k_indices.view(-1))
        filtered_k = filtered_k.view(num_chunks, kernel_size, head_num_k, head_dim)
        compressed_k = filtered_k.mean(dim=1)

    Parallelization:
        - grid[0]: chunks (num_chunks)
        - grid[1]: heads (head_num_k)
        - Each thread processes one head for one chunk, averaging kernel_size elements

    Args:
        key_ptr: Pointer to key tensor with shape [total_seq_len, head_num_k, head_dim]
                 (contiguous, layout: major-to-minor: seq -> head -> dim)
        filtered_k_indices_ptr: Pointer to indices array [num_chunks * kernel_size]
                                Contiguous indices indicating which rows from key to include
                                in each chunk (e.g., [chunk0_idx0, chunk0_idx1, ..., chunkN_idxK])
        output_ptr: Pointer to output tensor [num_chunks, head_num_k, head_dim]
        num_chunks: Total number of chunks to process
        kernel_size: Number of indices per chunk to average (compile-time constant)
        head_num_k: Number of attention heads in key tensor (compile-time constant)
        head_dim: Dimension of each attention head (compile-time constant)
        BLOCK_SIZE: Vectorized load/store width in elements (power of 2, >= head_dim)
    """
    pid_chunk = tl.program_id(0)
    pid_head = tl.program_id(1)

    if pid_chunk >= num_chunks or pid_head >= head_num_k:
        return

    acc = tl.zeros([head_dim], dtype=tl.float32)

    indices_start = pid_chunk * kernel_size
    for i in range(kernel_size):
        seq_idx = tl.load(filtered_k_indices_ptr + indices_start + i)

        key_offset = seq_idx * head_num_k * head_dim + pid_head * head_dim

        x = tl.load(
            key_ptr + key_offset + tl.arange(0, BLOCK_SIZE),
            mask=tl.arange(0, BLOCK_SIZE) < head_dim,
            other=0.0
        ).to(tl.float32)

        acc += x

    acc = acc / kernel_size

    out_offset = pid_chunk * head_num_k * head_dim + pid_head * head_dim
    tl.store(
        output_ptr + out_offset + tl.arange(0, BLOCK_SIZE),
        acc,
        mask=tl.arange(0, BLOCK_SIZE) < head_dim
    )


def compress_k_triton(key, filtered_k_indices, kernel_size, head_num_k, head_dim):
    """
    Triton-accelerated key compression using mean pooling over selected indices.

    Equivalent to:
        filtered_k = key[filtered_k_indices]  # [num_chunks*kernel_size, head_num_k, head_dim]
        filtered_k = filtered_k.view(num_chunks, kernel_size, head_num_k, head_dim)
        compressed_k = filtered_k.mean(dim=1)  # [num_chunks, head_num_k, head_dim]

    Args:
        key: Input key tensor, shape [total_seq_len, head_num_k, head_dim], contiguous
        filtered_k_indices: Index tensor selecting which key rows to include,
                           shape [num_chunks * kernel_size], dtype=int64
        kernel_size: Number of consecutive indices per chunk to average (must divide indices length)
        head_num_k: Number of attention heads in key tensor
        head_dim: Dimension of each attention head

    Returns:
        compressed_k: Averaged key tensor, shape [num_chunks, head_num_k, head_dim]
                     Same dtype and device as input key

    Raises:
        ValueError: If filtered_k_indices.numel() is not divisible by kernel_size
    """
    num_elements = filtered_k_indices.numel()
    num_chunks = num_elements // kernel_size

    compressed_k = torch.empty(
        (num_chunks, head_num_k, head_dim),
        dtype=key.dtype,
        device=key.device
    )

    BLOCK_SIZE = triton.next_power_of_2(head_dim)

    grid = (num_chunks, head_num_k)
    compress_mean_kernel[grid](
        key,
        filtered_k_indices,
        compressed_k,
        num_chunks,
        kernel_size,
        head_num_k,
        head_dim,
        BLOCK_SIZE,
    )

    return compressed_k

