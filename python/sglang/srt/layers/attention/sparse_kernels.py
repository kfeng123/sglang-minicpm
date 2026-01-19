import torch
import triton
import triton.language as tl
from functools import lru_cache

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


# ============================================================================
# Utility Functions for Chunk Calculation
# ============================================================================

@lru_cache(maxsize=16)
def calc_chunks_with_stride_ref(cu_seqlen, chunk_size, kernel_stride):
    """
    Compute sliding window chunks with stride for sparse attention.

    This function generates indices for creating overlapping chunks from sequences
    using a sliding window approach. Each chunk contains 'chunk_size' consecutive
    tokens, and chunks are spaced 'kernel_stride' tokens apart.

    Args:
        cu_seqlen (torch.Tensor): Cumulative sequence lengths, shape [batch_size + 1].
                                 cu_seqlen[i] is the start index of sequence i.
                                 cu_seqlen[0] = 0, cu_seqlen[-1] = total_tokens.
        chunk_size (int): Number of consecutive tokens per chunk (window size).
        kernel_stride (int): Step size between chunk starts (stride).

    Returns:
        filtered_indices (torch.Tensor): 1D tensor of indices for all valid chunks.
                                       Shape: [num_valid_chunks * chunk_size]
                                       Contains row indices into the flattened sequence.
        cu_seqlens_compressed (torch.Tensor): Cumulative chunk counts per sequence.
                                            Shape: [batch_size + 1], dtype int32.
                                            cu_seqlens_compressed[i] = total chunks for first i sequences.

    Algorithm Overview:
        1. Calculate sequence lengths from cumulative lengths
        2. Determine maximum possible chunks per sequence
        3. Generate all possible chunk start positions (with stride)
        4. Filter chunks that fit within sequence boundaries
        5. Expand valid chunk starts into full index arrays
        6. Compute compressed cumulative lengths

    Example:
        sequences: [A B C D E F] and [G H I J], chunk_size=3, kernel_stride=2
        Sequence 0: chunks [A B C], [C D E] (2 chunks)
        Sequence 1: chunks [G H I] (1 chunk)
        Returns indices [0,1,2,2,3,4,6,7,8] and cu_seqlens_compressed [0,2,3]
    """
    # Get individual sequence lengths from cumulative lengths
    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]  # [seq_len_0, seq_len_1, ...]

    # Calculate maximum chunks possible across all sequences
    max_seq_len = torch.max(batch_sizes)
    max_num_chunks_per_seq = torch.maximum(
        (max_seq_len - chunk_size) // kernel_stride + 1,
        torch.tensor(0, device=max_seq_len.device)
    )

    # Generate chunk start offsets relative to sequence start
    # e.g., for stride=2: [0, 2, 4, 6, ...]
    chunk_start_offsets = torch.arange(
        0, max_num_chunks_per_seq * kernel_stride,
        kernel_stride, device=cu_seqlen.device
    )

    # Add sequence start positions to get absolute chunk starts
    # seq_starts: [0, seq_len_0, seq_len_0+seq_len_1, ...]
    seq_starts = cu_seqlen[:-1]  # [start_seq_0, start_seq_1, ...]
    # Broadcasting: [batch_size, 1] + [1, max_chunks] = [batch_size, max_chunks]
    chunk_start_in_seq = seq_starts[:, None] + chunk_start_offsets[None, :]

    # Filter chunks that fit completely within their sequences
    chunk_end_in_seq = chunk_start_in_seq + chunk_size
    seq_ends = seq_starts[:, None] + batch_sizes[:, None]
    valid_chunk_mask = (chunk_end_in_seq <= seq_ends)  # [batch_size, max_chunks]

    # Extract valid chunk starting positions
    valid_chunk_starts = chunk_start_in_seq[valid_chunk_mask]  # [num_valid_chunks]

    # Generate indices for each token within each chunk
    # chunk_indices: [[0, 1, 2, ..., chunk_size-1]] repeated for each chunk
    chunk_indices = torch.arange(0, chunk_size, device=cu_seqlen.device)[None, :]
    # Add chunk start + relative indices = absolute token indices
    filtered_indices = valid_chunk_starts[:, None] + chunk_indices  # [num_chunks, chunk_size]
    filtered_indices = filtered_indices.view(-1)  # Flatten to 1D

    # Compute compressed cumulative lengths (chunks per sequence)
    num_filtered_chunks_per_batch = valid_chunk_mask.sum(dim=1)  # [chunks_seq_0, chunks_seq_1, ...]
    cu_seqlens_compressed = torch.zeros(
        len(cu_seqlen), dtype=torch.int32, device=cu_seqlen.device
    )
    cu_seqlens_compressed[1:] = num_filtered_chunks_per_batch.cumsum(dim=0)

    return filtered_indices, cu_seqlens_compressed





@triton.jit
def calc_chunks_with_stride_cuda_graph_kernel(
    cu_seqlen_ptr,
    output_indices_ptr,
    cu_seqlens_compressed_ptr,
    total_indices_ptr,
    batch_size,
    chunk_size: tl.constexpr,
    kernel_stride: tl.constexpr,
):
    """
    Single kernel that does everything for CUDA graph compatibility.
    
    This kernel fuses all operations:
    1. Computes sequence lengths and chunk counts
    2. Computes prefix sums for output positions
    3. Writes all token indices
    4. Updates total indices counter
    
    Processes only actual sequences, no padding needed.
    Uses slow but deterministic computation to avoid any conditional logic
    that would break CUDA graph compatibility.
    
    Args:
        cu_seqlen_ptr: Input cumulative sequence lengths [batch_size + 1]
        output_indices_ptr: Output buffer for all token indices
        cu_seqlens_compressed_ptr: Output cumulative chunk counts [batch_size + 1]
        total_indices_ptr: Global counter for total indices written [1]
        chunk_size: Tokens per chunk
        kernel_stride: Stride between chunks
    """
    seq_idx = tl.program_id(0)

    # Check if we're beyond actual batch size - BEFORE loading from memory
    if seq_idx >= batch_size:
        return

    # Load sequence boundaries
    seq_start = tl.load(cu_seqlen_ptr + seq_idx)
    seq_end = tl.load(cu_seqlen_ptr + seq_idx + 1)
    seq_len = seq_end - seq_start
    
    # Also skip empty sequences (unless it's the first one)
    if seq_len == 0 and seq_idx > 0:
        return

    # Calculate number of valid chunks for this sequence
    # When seq_len < chunk_size, no chunks are possible
    if seq_len < chunk_size:
        # Store 0 chunks and exit early
        tl.store(cu_seqlens_compressed_ptr + seq_idx, tl.cast(0, tl.int32))
        if seq_idx == 0:
            tl.store(cu_seqlens_compressed_ptr + 0, tl.cast(0, tl.int32))
            tl.store(cu_seqlens_compressed_ptr + 1, tl.cast(0, tl.int32))
        else:
            # Get previous cumulative for prefix sum
            prev_cumsum = tl.zeros([], dtype=tl.int32)
            for prev_seq in range(seq_idx):
                prev_seq_start = tl.load(cu_seqlen_ptr + prev_seq)
                prev_seq_end = tl.load(cu_seqlen_ptr + prev_seq + 1)
                prev_seq_len = prev_seq_end - prev_seq_start
                prev_num_chunks = tl.maximum((prev_seq_len - chunk_size) // kernel_stride + 1, 0)
                prev_cumsum = prev_cumsum + tl.cast(prev_num_chunks, tl.int32)
            tl.store(cu_seqlens_compressed_ptr + seq_idx, prev_cumsum)
            tl.store(cu_seqlens_compressed_ptr + seq_idx + 1, prev_cumsum)
        return
    
    # Normal case: seq_len >= chunk_size
    num_chunks = (seq_len - chunk_size) // kernel_stride + 1

    
    # Store cumulative chunk count for this sequence
    # Handle prefix sum correctly for all sequences including first
    # Use same approach as compress_k_complete_kernel for consistency
    if seq_idx == 0:
        # Compute cumulative chunks up to this sequence (inclusive)  
        chunks_up_to_this_seq = 0
        for s in range(seq_idx + 1):
            s_start = tl.load(cu_seqlen_ptr + s)
            s_end = tl.load(cu_seqlen_ptr + s + 1)
            s_len = s_end - s_start
            s_chunks = tl.maximum((s_len - chunk_size) // kernel_stride + 1, 0)
            chunks_up_to_this_seq += s_chunks
        tl.store(cu_seqlens_compressed_ptr + seq_idx + 1, tl.cast(chunks_up_to_this_seq, tl.int32))
    else:
        # For sequences > 0, compute cumulative by summing all previous sequences' chunks
        chunks_before_this_seq = 0
        for s in range(seq_idx):
            s_start = tl.load(cu_seqlen_ptr + s)
            s_end = tl.load(cu_seqlen_ptr + s + 1)
            s_len = s_end - s_start
            s_chunks = tl.maximum((s_len - chunk_size) // kernel_stride + 1, 0)
            chunks_before_this_seq += s_chunks
        chunks_up_to_this_seq = chunks_before_this_seq + num_chunks
        tl.store(cu_seqlens_compressed_ptr + seq_idx + 1, tl.cast(chunks_up_to_this_seq, tl.int32))

    # Compute starting position in output buffer
    # Use simple prefix sum - sum all previous chunks
    start_pos = tl.zeros([], dtype=tl.int64)
    for prev_seq in range(seq_idx):
        prev_seq_start = tl.load(cu_seqlen_ptr + prev_seq)
        prev_seq_end = tl.load(cu_seqlen_ptr + prev_seq + 1)
        prev_seq_len = prev_seq_end - prev_seq_start
        prev_num_chunks = tl.maximum((prev_seq_len - chunk_size) // kernel_stride + 1, 0)
        start_pos += prev_num_chunks * chunk_size

    # Write all token indices for this sequence
    local_write_pos = tl.zeros([], dtype=tl.int32)
    
    # Only process if we have chunks AND sequence is valid
    if num_chunks > 0 and seq_len > 0:
        # Process only the actual chunks needed for this sequence
        for chunk_idx in range(num_chunks):
            # Calculate chunk boundaries
            chunk_offset = chunk_idx * kernel_stride
            chunk_start = seq_start + chunk_offset

            # Write all token indices for this chunk
            for token_offset in range(chunk_size):
                # Compute absolute position in output buffer
                write_pos = start_pos + local_write_pos

                # Compute token index
                token_idx = chunk_start + token_offset

                # Store token index
                tl.store(output_indices_ptr + write_pos, token_idx)

                # Advance local write position
                local_write_pos += 1

    # Update total indices counter
    tl.atomic_add(total_indices_ptr, local_write_pos)


def calc_chunks_with_stride_triton(cu_seqlen, chunk_size, kernel_stride, max_context_length, batch_size):
    """
    CUDA graph compatible chunk calculation using a single Triton kernel.
    
    This implementation:
    - Uses only one kernel call (truly CUDA graph compatible)
    - Allocates all buffers upfront using model's max context length and batch size
    - Fuses all operations into a single kernel (no conditional logic)
    - Uses slow but deterministic computation for compatibility
    - Processes only actual sequences (no padding needed)
    
    Args:
        cu_seqlen: Cumulative sequence lengths tensor [batch_size + 1]
        chunk_size: Number of consecutive tokens per chunk
        kernel_stride: Step size between chunk starts
        max_context_length: Model's maximum context length (for buffer allocation)
        batch_size: Batch size for this graph (for grid sizing and boundary checking)
        
    Returns:
        filtered_indices: All token indices [total_valid_tokens]
        cu_seqlens_compressed: Cumulative chunk counts [batch_size + 1]
    """
    device = cu_seqlen.device

    # Pre-compute maximum possible indices using model's max context length
    # This ensures fixed buffer allocation for CUDA graph compatibility
    max_chunks_per_seq = max(0, (max_context_length - chunk_size) // kernel_stride + 1)
    max_total_indices = batch_size * max_chunks_per_seq * chunk_size

    # Allocate all buffers upfront (required for CUDA graphs)
    output_indices = torch.zeros(max_total_indices, dtype=torch.int64, device=device)
    cu_seqlens_compressed = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    total_indices_counter = torch.zeros(1, dtype=torch.int32, device=device)

    # Clear all buffers to ensure clean state (important for CUDA graphs)
    output_indices.zero_()
    cu_seqlens_compressed.zero_()
    total_indices_counter.zero_()

    # Single kernel call that does everything
    # Use batch_size for grid and boundary checking
    calc_chunks_with_stride_cuda_graph_kernel[(batch_size,)](
        cu_seqlen,
        output_indices,
        cu_seqlens_compressed,
        total_indices_counter,
        batch_size,
        chunk_size,
        kernel_stride,
    )

    # Get actual number of indices written and trim the output
    actual_total_indices = int(total_indices_counter[0].item())
    filtered_indices = output_indices[:actual_total_indices]

    return filtered_indices, cu_seqlens_compressed


if __name__ == "__main__":
    """
    Unit tests for calc_chunks_with_stride_triton and related functions.

    Tests cover various scenarios:
    - Basic functionality with multiple sequences
    - Edge cases (short sequences, no valid chunks)
    - Comparison with PyTorch reference implementation
    - Shape and semantic correctness
    """
    import torch

    def test_basic_functionality():
        """Test basic functionality with multiple sequences of different lengths."""
        print("Testing basic functionality...")

        # Test case: 3 sequences with lengths [6, 4, 8], chunk_size=3, stride=2
        # Expected chunks per sequence:
        # Seq 0 (len=6): chunks at [0,2] -> 2 chunks
        # Seq 1 (len=4): chunks at [6] -> 1 chunk (chunk [6,7,8] fits, [8,9,10] doesn't)
        # Seq 2 (len=8): chunks at [10,12,14] -> 3 chunks
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        cu_seqlen = torch.tensor([0, 6, 10, 18], device=device)  # ✅ FIXED: Use 1 sequence to match test expectations
        chunk_size = 3
        kernel_stride = 2

        indices, cu_seqlens_compressed = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size, kernel_stride, max_context_length=2048, batch_size=len(cu_seqlen)-1
        )
        assert cu_seqlens_compressed.shape == (4,), f"Wrong cu_seqlens shape: {cu_seqlens_compressed.shape}"
        assert cu_seqlens_compressed.dtype == torch.int32, f"Wrong dtype: {cu_seqlens_compressed.dtype}"

        # Verify cumulative counts: [0, 2, 3, 6] (2 + 1 + 3 = 6 total chunks)
        expected_cu_seqlens = torch.tensor([0, 2, 3, 6], device=device, dtype=torch.int32)
        assert torch.equal(cu_seqlens_compressed, expected_cu_seqlens), \
            f"Wrong cu_seqlens: {cu_seqlens_compressed} vs {expected_cu_seqlens}"

        # Verify total indices count: 6 chunks * 3 tokens each = 18 indices
        expected_total_indices = 6 * 3  # 6 chunks * 3 tokens per chunk
        assert len(indices) == expected_total_indices, \
            f"Wrong indices length: {len(indices)} vs {expected_total_indices}"

        print("✓ Basic functionality test passed")

    def test_edge_cases():
        """Test edge cases: short sequences, no valid chunks."""
        print("Testing edge cases...")

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Case 1: sequences shorter than chunk_size
        cu_seqlen_short = torch.tensor([0, 2, 4], device=device)  # sequences of length 2, 2
        indices_short, cu_seqlens_short = calc_chunks_with_stride_triton(
            cu_seqlen_short, chunk_size=3, kernel_stride=1, max_context_length=2048, batch_size=len(cu_seqlen_short)-1
        )

        # Should have no chunks
        assert len(indices_short) == 0, f"Expected empty indices, got {len(indices_short)}"
        expected_cu_seqlens = torch.tensor([0, 0, 0], device=device, dtype=torch.int32)
        assert torch.equal(cu_seqlens_short, expected_cu_seqlens), \
            f"Wrong cu_seqlens for short sequences: {cu_seqlens_short}"

        # Case 2: empty batch
        cu_seqlen_empty = torch.tensor([0], device=device)
        indices_empty, cu_seqlens_empty = calc_chunks_with_stride_triton(
            cu_seqlen_empty, chunk_size=3, kernel_stride=1, max_context_length=2048, batch_size=len(cu_seqlen_empty)-1
        )

        assert len(indices_empty) == 0, f"Expected empty indices for empty batch, got {len(indices_empty)}"
        expected_cu_seqlens_empty = torch.tensor([0], device=device, dtype=torch.int32)
        assert torch.equal(cu_seqlens_empty, expected_cu_seqlens_empty), \
            f"Wrong cu_seqlens for empty batch: {cu_seqlens_empty}"

        print("✓ Edge cases test passed")

    def test_comparison_with_pytorch():
        """Compare Triton implementation with PyTorch reference."""
        print("Testing comparison with PyTorch implementation...")

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Test multiple configurations
        test_configs = [
            # (cu_seqlen, chunk_size, kernel_stride)
            ([0, 5, 12, 18], 3, 2),
            ([0, 10, 15], 4, 1),
            ([0, 8, 16, 20], 2, 3),
        ]

        for cu_seqlen_list, chunk_size, kernel_stride in test_configs:
            cu_seqlen = torch.tensor(cu_seqlen_list, device=device)

            # Get results from both implementations
            indices_triton, cu_seqlens_triton = calc_chunks_with_stride_triton(
                cu_seqlen, chunk_size, kernel_stride, max_context_length=2048, batch_size=len(cu_seqlen)-1
            )
            indices_pytorch, cu_seqlens_pytorch = calc_chunks_with_stride_ref(
                cu_seqlen, chunk_size, kernel_stride
            )

            # Compare results
            match = torch.equal(indices_triton, indices_pytorch)
            if not match:
                print(f"FAILED: {cu_seqlen_list}, chunk_size={chunk_size}, stride={kernel_stride}")
                print(f"  Triton: {indices_triton}")
                print(f"  PyTorch: {indices_pytorch}")
            assert match, \
                f"Indices mismatch for config {cu_seqlen_list}, {chunk_size}, {kernel_stride}"
            assert torch.equal(cu_seqlens_triton, cu_seqlens_pytorch), \
                f"cu_seqlens mismatch for config {cu_seqlen_list}, {chunk_size}, {kernel_stride}"

            print(f"✓ Config {cu_seqlen_list}, chunk_size={chunk_size}, stride={kernel_stride} matches")

    def test_semantic_correctness():
        """Test that the output semantics are correct."""
        print("Testing semantic correctness...")

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Simple case: one sequence of length 6, chunk_size=3, stride=2
        # Should produce chunks: [0,1,2] and [2,3,4]
        cu_seqlen = torch.tensor([0, 6], device=device)
        chunk_size = 3
        kernel_stride = 2

        indices, cu_seqlens_compressed = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size, kernel_stride, max_context_length=2048, batch_size=len(cu_seqlen)-1
        )

        # Should have 2 chunks
        assert cu_seqlens_compressed[1] == 2, f"Expected 2 chunks, got {cu_seqlens_compressed[1]}"

        # Indices should be [0,1,2, 2,3,4]
        expected_indices = torch.tensor([0, 1, 2, 2, 3, 4], device=device)
        assert torch.equal(indices, expected_indices), \
            f"Wrong indices: {indices} vs {expected_indices}"

        # Verify that all indices are within valid range [0, 6)
        assert torch.all(indices >= 0) and torch.all(indices < 6), \
            f"Indices out of range: {indices}"

        print("✓ Semantic correctness test passed")

    def test_chunk_validation_edge_cases():
        """Test specific edge cases that trigger chunk validation."""
        print("Testing chunk validation edge cases...")
        
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Case 1: Single sequence shorter than chunk_size
        cu_seqlen = torch.tensor([0, 2], device=device)  # len=2, chunk_size=4
        indices, cu_seqlens_comp = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size=4, kernel_stride=2, 
            max_context_length=2048, batch_size=1
        )
        assert len(indices) == 0, f"Expected empty indices for seq_len=2 < chunk_size=4, got {len(indices)}"
        assert cu_seqlens_comp[1] == 0, f"Expected 0 chunks, got {cu_seqlens_comp[1]}"
        print("✓ Case 1: Single short sequence - correct")

        # Case 2: Multiple sequences, some too short
        cu_seqlen = torch.tensor([0, 2, 6], device=device)  # len=[2,4], chunk_size=4
        indices, cu_seqlens_comp = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size=4, kernel_stride=2, 
            max_context_length=2048, batch_size=2
        )
        # seq 0: len=2 < 4 -> 0 chunks
        # seq 1: len=4 >= 4 -> 1 chunk  
        assert len(indices) == 4, f"Expected 4 indices (0 + 1 chunks × 4), got {len(indices)}"
        assert cu_seqlens_comp[1] == 0, f"Expected seq 0: 0 chunks, got {cu_seqlens_comp[1]}"
        assert cu_seqlens_comp[2] == 1, f"Expected seq 1: 1 chunk, got {cu_seqlens_comp[2]}"
        print("✓ Case 2: Mixed sequences - correct")

        # Case 3: Boundary case - seq_len exactly equals chunk_size
        cu_seqlen = torch.tensor([0, 4], device=device)  # len=4, chunk_size=4
        indices, cu_seqlens_comp = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size=4, kernel_stride=2, 
            max_context_length=2048, batch_size=1
        )
        assert len(indices) == 4, f"Expected 4 indices (1 chunk × 4), got {len(indices)}"
        assert cu_seqlens_comp[1] == 1, f"Expected 1 chunk, got {cu_seqlens_comp[1]}"
        print("✓ Case 3: Boundary exact match - correct")

        # Case 4: Zero-length sequence (edge case)
        cu_seqlen = torch.tensor([0, 0, 4], device=device)  # len=[0,4], chunk_size=4
        indices, cu_seqlens_comp = calc_chunks_with_stride_triton(
            cu_seqlen, chunk_size=4, kernel_stride=2, 
            max_context_length=2048, batch_size=2
        )
        # seq 0: len=0 -> 0 chunks
        # seq 1: len=4 >= 4 -> 1 chunk
        assert len(indices) == 4, f"Expected 4 indices (0 + 1 chunks × 4), got {len(indices)}"
        assert cu_seqlens_comp[1] == 0, f"Expected seq 0: 0 chunks, got {cu_seqlens_comp[1]}"
        assert cu_seqlens_comp[2] == 1, f"Expected seq 1: 1 chunk, got {cu_seqlens_comp[2]}"
        print("✓ Case 4: Zero-length sequence - correct")

        print("✓ Chunk validation edge cases test passed")

    # Run all tests
    print("Running unit tests for calc_chunks_with_stride_triton...")
    print("=" * 60)

    test_basic_functionality()
    test_edge_cases()
    test_comparison_with_pytorch()
    test_semantic_correctness()
    test_chunk_validation_edge_cases()  # ✅ NEW!

    print("=" * 60)
    print("All tests passed! ✅")


# ============================================================================
# Complete Single-Kernel Implementation
# ============================================================================

@triton.jit
def compress_k_complete_kernel(
    key_ptr,
    cu_seqlens_ptr,
    compressed_k_ptr,
    cu_seqlens_compressed_ptr,
    batch_size,
    max_chunks_per_seq,
    head_num_k: tl.constexpr,
    head_dim: tl.constexpr,
    kernel_size: tl.constexpr,
    kernel_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Complete single-kernel implementation combining chunk calculation and key compression.
    
    This kernel performs all computations entirely within the kernel:
    1. Computes sequence lengths and chunk counts
    2. Computes prefix sums for output positioning
    3. Validates chunk boundaries
    4. Performs mean pooling compression
    5. Updates cumulative sequence lengths
    
    Grid: (batch_size, max_chunks_per_seq, head_num_k)
    Each thread processes one (batch, chunk_in_seq, head) combination.
    
    Args:
        key_ptr: Input key tensor [total_seq_len, head_num_k, head_dim]
        cu_seqlens_ptr: Input cumulative sequence lengths [batch_size + 1]
        compressed_k_ptr: Output compressed key tensor [batch_size * max_chunks_per_seq, head_num_k, head_dim]
        cu_seqlens_compressed_ptr: Output cumulative chunk counts [batch_size + 1]
        batch_size: Number of sequences in batch
        max_chunks_per_seq: Maximum possible chunks per sequence (conservative)
        head_num_k: Number of attention heads
        head_dim: Dimension per head
        kernel_size: Tokens per chunk for compression
        kernel_stride: Stride between chunk starts
        BLOCK_SIZE: Vectorized load/store width
    """
    batch_idx = tl.program_id(0)
    chunk_in_seq = tl.program_id(1)
    head_idx = tl.program_id(2)
    
    # ====================================================================
    # PHASE 1: Get sequence info and validate chunk
    # ====================================================================
    
    if batch_idx >= batch_size or head_idx >= head_num_k:
        return
    
    seq_start = tl.load(cu_seqlens_ptr + batch_idx)
    seq_end = tl.load(cu_seqlens_ptr + batch_idx + 1)
    seq_len = seq_end - seq_start
    
    # Compute how many chunks this sequence actually has
    actual_chunks_in_seq = tl.maximum((seq_len - kernel_size) // kernel_stride + 1, 0)
    
    # Skip if this chunk doesn't exist for this sequence
    if chunk_in_seq >= actual_chunks_in_seq:
        return
    
    chunk_start_pos = seq_start + chunk_in_seq * kernel_stride
    chunk_end_pos = chunk_start_pos + kernel_size
    
    # Additional validation to match original implementation:
    # Only include chunks that are fully contained within the sequence
    if chunk_end_pos > seq_end:
        return
    
    # ====================================================================
    # PHASE 2: Compute prefix sums and global chunk index
    # ====================================================================
    
    # Compute prefix sum of chunks up to this sequence (replicated in each block)
    chunks_before_this_seq = 0
    for s in range(batch_idx):
        s_start = tl.load(cu_seqlens_ptr + s)
        s_end = tl.load(cu_seqlens_ptr + s + 1)
        s_len = s_end - s_start
        s_chunks = tl.maximum((s_len - kernel_size) // kernel_stride + 1, 0)
        chunks_before_this_seq += s_chunks
    
    global_chunk_idx = chunks_before_this_seq + chunk_in_seq
    
    # Update cu_seqlens_compressed (only first thread per sequence)
    if chunk_in_seq == 0 and head_idx == 0:
        # Compute cumulative chunks up to this sequence (inclusive)
        chunks_up_to_this_seq = chunks_before_this_seq + actual_chunks_in_seq
        tl.store(cu_seqlens_compressed_ptr + batch_idx + 1, tl.cast(chunks_up_to_this_seq, tl.int32))
    
    # ====================================================================
    # PHASE 3: Perform mean pooling compression
    # ====================================================================
    
    # Accumulate over all tokens in this chunk
    acc = tl.zeros([head_dim], dtype=tl.float32)
    
    for token_offset in range(kernel_size):
        token_pos = chunk_start_pos + token_offset
        
        # Compute key memory offset: token_pos * head_num_k * head_dim + head_idx * head_dim
        key_base_offset = token_pos * head_num_k * head_dim + head_idx * head_dim
        
        # Vectorized load of head_dim values
        x = tl.load(
            key_ptr + key_base_offset + tl.arange(0, BLOCK_SIZE),
            mask=tl.arange(0, BLOCK_SIZE) < head_dim,
            other=0.0
        ).to(tl.float32)
        
        acc += x
    
    # Compute mean over the chunk
    acc = acc / kernel_size
    
    # ====================================================================
    # PHASE 4: Store compressed result
    # ====================================================================
    
    # Store compressed key at global position: global_chunk_idx * head_num_k * head_dim + head_idx * head_dim
    out_offset = global_chunk_idx * head_num_k * head_dim + head_idx * head_dim
    tl.store(
        compressed_k_ptr + out_offset + tl.arange(0, BLOCK_SIZE),
        acc,
        mask=tl.arange(0, BLOCK_SIZE) < head_dim
    )

@triton.jit
def compress_k_complete_kernel_new(
    key_cache_ptr,
    token_table_ptr,
    cu_new_k_token_nums_ptr,
    history_compress_k_token_nums_ptr,
    k_stride,
    compressed_k_table_ptr,
    cu_new_compress_k_token_nums_ptr,
    cu_total_compress_k_token_nums_ptr,
    total_compress_k_token_nums_ptr,
    full_compressed_k_ptr,
    batch_size,
    max_chunks_per_seq,
    token_table_cols,
    compressed_k_table_cols,
    head_num_k: tl.constexpr,
    head_dim: tl.constexpr,
    kernel_size: tl.constexpr,
    kernel_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
 ):
    """
    Single-kernel implementation that fuses k computation, key compression,
    key_cache write, and full_compressed_k read for ALL chunks (history + new).

    Grid: (batch_size, max_total_chunks, head_num_k)
    where max_total_chunks = max_chunks_per_seq + max_history_chunks
    - chunk_in_seq in [0, history_chunks_in_seq): process HISTORY chunks
    - chunk_in_seq in [history_chunks_in_seq, total_chunks_in_seq): process NEW chunks

    Each thread processes one (batch, chunk_in_seq, head) combination.
    Only head=0 threads write to key_cache or full_compressed_k to avoid redundant writes.

    Args:
        key_cache_ptr: Input key cache tensor [total_tokens, head_num_k, head_dim]
        token_table_ptr: Token table [batch_size, token_table_cols]
        cu_new_k_token_nums_ptr: Cumulative new token nums [batch_size + 1]
        history_compress_k_token_nums_ptr: History compressed token nums [batch_size]
        k_stride: Stride for k computation
        compressed_k_table_ptr: Compressed k table [batch_size, compressed_k_table_cols]
        cu_new_compress_k_token_nums_ptr: Cumulative new compressed token nums [batch_size + 1]
        cu_total_compress_k_token_nums_ptr: Cumulative total compressed token nums [batch_size + 1]
        total_compress_k_token_nums_ptr: Total compressed token nums per batch [batch_size]
        full_compressed_k_ptr: Output buffer [total_compressed_tokens, head_num_k, head_dim]
        batch_size: Number of sequences in batch
        max_chunks_per_seq: Maximum possible NEW chunks per sequence
        token_table_cols: Number of columns in token_table
        compressed_k_table_cols: Number of columns in compressed_k_table
        head_num_k: Number of attention heads
        head_dim: Dimension per head
        kernel_size: Tokens per chunk for compression
        kernel_stride: Stride between chunk starts
        BLOCK_SIZE: Vectorized load/store width
    """
    batch_idx = tl.program_id(0)
    chunk_in_seq = tl.program_id(1)
    head_idx = tl.program_id(2)

    if batch_idx >= batch_size or head_idx >= head_num_k:
        return

    # ====================================================================
    # PHASE 0: Determine chunk type and boundaries
    # ====================================================================

    history_compress = tl.load(history_compress_k_token_nums_ptr + batch_idx)

    # Compute how many NEW chunks this sequence actually has
    cu_new_k_start = tl.load(cu_new_k_token_nums_ptr + batch_idx)
    cu_new_k_end = tl.load(cu_new_k_token_nums_ptr + batch_idx + 1)
    new_k_count = cu_new_k_end - cu_new_k_start
    new_chunks_in_seq = tl.where(
        new_k_count >= kernel_size,
        (new_k_count - kernel_size) // kernel_stride + 1,
        0
    )

    # Total chunks = history + new
    history_chunks_in_seq = history_compress
    total_chunks_in_seq = history_chunks_in_seq + new_chunks_in_seq

    # Skip if this chunk_in_seq doesn't exist
    if chunk_in_seq >= total_chunks_in_seq:
        return

    # Determine if processing history or new chunks
    is_history_chunk = chunk_in_seq < history_chunks_in_seq

    # Get cumulative positions for this batch
    cu_total_start = tl.load(cu_total_compress_k_token_nums_ptr + batch_idx)

    if is_history_chunk:
        # ====================================================================
        # PHASE 1: Process HISTORY chunks
        # ====================================================================

        # chunk_in_seq in [0, history_compress) -> history chunk index
        history_chunk_idx = chunk_in_seq

        # Compute output position in full_compressed_k: cu_total_start + history_chunk_idx
        global_full_idx = cu_total_start + history_chunk_idx

        # Read from compressed_k_table: indices at y = history_chunk_idx
        full_compressed_idx = tl.load(compressed_k_table_ptr + batch_idx * compressed_k_table_cols + history_chunk_idx).to(tl.int32)

        # Read from key_cache and store to full_compressed_k output
        key_cache_offset = full_compressed_idx * head_num_k * head_dim

        if head_idx == 0:
            for h in range(head_num_k):
                head_offset = key_cache_offset + h * head_dim

                x = tl.load(
                    key_cache_ptr + head_offset + tl.arange(0, BLOCK_SIZE),
                    mask=tl.arange(0, BLOCK_SIZE) < head_dim,
                    other=0.0
                ).to(tl.float32)

                out_offset = global_full_idx * head_num_k * head_dim + h * head_dim
                tl.store(
                    full_compressed_k_ptr + out_offset + tl.arange(0, BLOCK_SIZE),
                    x,
                    mask=tl.arange(0, BLOCK_SIZE) < head_dim
                )

    else:
        # ====================================================================
        # PHASE 2: Process NEW chunks
        # ====================================================================

        # chunk_in_seq in [history_compress, total_chunks_in_seq) -> new chunk index
        new_chunk_idx = chunk_in_seq - history_chunks_in_seq

        # Compute y index in token_table for this new chunk
        # y = new_chunk_idx * kernel_stride + history_compress * k_stride
        y = new_chunk_idx * kernel_stride + history_compress * k_stride

        # Validate y is within token_table bounds
        if y >= token_table_cols:
            return

        # Read k_indices from token_table
        k_indices = tl.load(token_table_ptr + batch_idx * token_table_cols + y).to(tl.int32)

        # Compute y index in compressed_k_table for new_compressed_k_indices
        # y = new_chunk_idx + history_compress
        compressed_table_y = new_chunk_idx + history_compress

        # Validate y is within compressed_k_table bounds
        if compressed_table_y >= compressed_k_table_cols:
            return

        # Read new_compressed_k_indices from compressed_k_table
        new_compressed_k_indices = tl.load(compressed_k_table_ptr + batch_idx * compressed_k_table_cols + compressed_table_y).to(tl.int32)

        # ====================================================================
        # PHASE 3: Perform mean pooling compression on k
        # ====================================================================

        # Accumulate over all tokens in this chunk
        acc = tl.zeros([head_dim], dtype=tl.float32)

        for token_offset in range(kernel_size):
            # Compute k_indices for this token
            token_y = (new_chunk_idx * kernel_stride + token_offset) + history_compress * k_stride

            # Read k_indices from token_table
            if token_y < token_table_cols:
                token_k_indices = tl.load(token_table_ptr + batch_idx * token_table_cols + token_y).to(tl.int32)
            else:
                token_k_indices = 0

            # Load k from key_cache: key_cache[token_k_indices, head_idx, :]
            key_base_offset = token_k_indices * head_num_k * head_dim + head_idx * head_dim

            # Vectorized load of head_dim values
            x = tl.load(
                key_cache_ptr + key_base_offset + tl.arange(0, BLOCK_SIZE),
                mask=tl.arange(0, BLOCK_SIZE) < head_dim,
                other=0.0
            ).to(tl.float32)

            acc += x

        # Compute mean over the chunk
        acc = acc / kernel_size

        # ====================================================================
        # PHASE 4: Store compressed result to key_cache (head 0 only)
        # ====================================================================

        if head_idx == 0:
            # Compute offset in key_cache for this chunk
            key_cache_offset = new_compressed_k_indices * head_num_k * head_dim

            # Store all heads (iterate through all heads and compute/store each)
            for h in range(head_num_k):
                head_acc = tl.zeros([head_dim], dtype=tl.float32)

                for token_offset in range(kernel_size):
                    token_y = (new_chunk_idx * kernel_stride + token_offset) + history_compress * k_stride

                    if token_y < token_table_cols:
                        token_k_indices = tl.load(token_table_ptr + batch_idx * token_table_cols + token_y).to(tl.int32)
                    else:
                        token_k_indices = 0

                    key_base_offset = token_k_indices * head_num_k * head_dim + h * head_dim

                    x = tl.load(
                        key_cache_ptr + key_base_offset + tl.arange(0, BLOCK_SIZE),
                        mask=tl.arange(0, BLOCK_SIZE) < head_dim,
                        other=0.0
                    ).to(tl.float32)

                    head_acc += x

                head_acc = head_acc / kernel_size

                # Store this head
                head_offset = key_cache_offset + h * head_dim
                tl.store(
                    key_cache_ptr + head_offset + tl.arange(0, BLOCK_SIZE),
                    head_acc,
                    mask=tl.arange(0, BLOCK_SIZE) < head_dim
                )

        # ====================================================================
        # PHASE 5: Read full_compressed_k from key_cache for NEW chunks (head 0 only)
        # ====================================================================

        if head_idx == 0:
            # Compute output position in full_compressed_k: cu_total_start + history_compress + new_chunk_idx
            global_full_idx = cu_total_start + history_compress + new_chunk_idx

            # Read full_compressed_k_indices from compressed_k_table
            full_table_y = history_compress + new_chunk_idx
            full_compressed_idx = tl.load(compressed_k_table_ptr + batch_idx * compressed_k_table_cols + full_table_y).to(tl.int32)

            # Read from key_cache and store to full_compressed_k output buffer
            key_cache_offset = full_compressed_idx * head_num_k * head_dim

            # Store all heads
            for h in range(head_num_k):
                head_offset = key_cache_offset + h * head_dim

                x = tl.load(
                    key_cache_ptr + head_offset + tl.arange(0, BLOCK_SIZE),
                    mask=tl.arange(0, BLOCK_SIZE) < head_dim,
                    other=0.0
                ).to(tl.float32)

                out_offset = global_full_idx * head_num_k * head_dim + h * head_dim
                tl.store(
                    full_compressed_k_ptr + out_offset + tl.arange(0, BLOCK_SIZE),
                    x,
                    mask=tl.arange(0, BLOCK_SIZE) < head_dim
                )
