#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void cross_entropy_row_kernel(
    const float* logits,
    const int* target,
    float* loss,
    int B,
    int C
) {
    int b = blockIdx.x;
    if (b >= B) return;

    const float* row = logits + b * C;
    int tid = threadIdx.x;

    // 1. Find row maximum
    float local_max = -FLT_MAX;
    for (int c = tid; c < C; c += blockDim.x) {
        local_max = fmaxf(local_max, row[c]);
    }

    __shared__ float sdata[256];
    sdata[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = sdata[0];

    // 2. Sum shifted exponentials
    float local_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        local_sum += expf(row[c] - row_max);
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // 3. Thread 0 computes stable row loss and accumulates
    if (tid == 0) {
        int t = target[b];
        if (t >= 0 && t < C) {
            float row_loss = (row_max - row[t]) + logf(sdata[0]);
            atomicAdd(loss, row_loss);
        }
    }
}

__global__ void cross_entropy_finalize_kernel(float* loss, int B) {
    if (B > 0) {
        *loss /= static_cast<float>(B);
    }
}

extern "C" void solve(
    const float* logits,
    const int* target,
    float* loss,
    int B,
    int C
) {
    cudaMemset(loss, 0, sizeof(float));
    int threads = 256;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cross_entropy_finalize_kernel<<<1, 1>>>(loss, B);
    cudaDeviceSynchronize();
}