#include <cuda_runtime.h>
#include <float.h>

#include <cuda_runtime.h>
#include <float.h>

__global__ void argmax_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    __shared__ float s_vals[256];
    __shared__ int s_idxs[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // 1. Load elements into shared memory (pad out-of-bounds with -FLT_MAX)
    if (idx < N) {
        s_vals[tid] = input[idx];
        s_idxs[tid] = idx;
    } else {
        s_vals[tid] = -FLT_MAX;
        s_idxs[tid] = INT_MAX;
    }
    __syncthreads();

    // 2. Tree reduction within the block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_val = s_vals[tid + stride];
            int other_idx = s_idxs[tid + stride];

            // Update if strictly greater, OR equal with a smaller index
            if (other_val > s_vals[tid] || (other_val == s_vals[tid] && other_idx < s_idxs[tid])) {
                s_vals[tid] = other_val;
                s_idxs[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    // 3. Thread 0 writes the block's winner to global memory
    if (tid == 0) {
        block_vals[blockIdx.x] = s_vals[0];
        block_idxs[blockIdx.x] = s_idxs[0];
    }
}

__global__ void argmax_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    __shared__ float s_vals[256];
    __shared__ int s_idxs[256];

    int tid = threadIdx.x;

    // 1. Each thread reduces across multiple blocks if num_blocks > 256
    float best_val = -FLT_MAX;
    int best_idx = INT_MAX;

    for (int i = tid; i < num_blocks; i += blockDim.x) {
        float val = block_vals[i];
        int idx = block_idxs[i];
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }

    s_vals[tid] = best_val;
    s_idxs[tid] = best_idx;
    __syncthreads();

    // 2. Final tree reduction across the 256 threads
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_val = s_vals[tid + stride];
            int other_idx = s_idxs[tid + stride];

            if (other_val > s_vals[tid] || (other_val == s_vals[tid] && other_idx < s_idxs[tid])) {
                s_vals[tid] = other_val;
                s_idxs[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    // 3. Write final global argmax index
    if (tid == 0) {
        result[0] = s_idxs[0];
    }
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
