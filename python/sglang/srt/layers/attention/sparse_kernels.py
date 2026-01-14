import torch
import triton
import triton.language as tl

# ============================================================================
# Triton Kernels for CompressK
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

