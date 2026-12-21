#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float dot = 0.0f;
    const float* q_row = Q + (size_t)row * D;
    const float* k_row = K + (size_t)col * D;
    for (int d = 0; d < D; ++d) {
        dot += q_row[d] * k_row[d];
    }
    float inv_sqrt_d = rsqrtf((float)D);
    scores[(size_t)row * N + col] = dot * inv_sqrt_d;
}

__global__ void softmax_rows_kernel(float* scores, int N) {
    int row = blockIdx.x;
    if (row >= N) return;

    float* s_row = scores + (size_t)row * N;

    // Pass 1: row max for numerical stability
    float max_val = -FLT_MAX;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = s_row[j];
        if (v > max_val) max_val = v;
    }

    __shared__ float shared_max[256];
    shared_max[threadIdx.x] = max_val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && shared_max[threadIdx.x + stride] > shared_max[threadIdx.x]) {
            shared_max[threadIdx.x] = shared_max[threadIdx.x + stride];
        }
        __syncthreads();
    }
    max_val = shared_max[0];

    // Pass 2: exponentiate and sum
    float sum_exp = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = expf(s_row[j] - max_val);
        s_row[j] = e;
        sum_exp += e;
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum_exp;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float inv_sum = 1.0f / fmaxf(shared_sum[0], 1e-12f);

    // Pass 3: normalize
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        s_row[j] *= inv_sum;
    }
}

__global__ void av_kernel(const float* attn, const float* V, float* output, int N, int D) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= D) return;

    float acc = 0.0f;
    const float* a_row = attn + (size_t)row * N;
    for (int k = 0; k < N; ++k) {
        acc += a_row[k] * V[(size_t)k * D + col];
    }
    output[(size_t)row * D + col] = acc;
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N, int D) {
    float* scores = nullptr;
    cudaMalloc(&scores, (size_t)N * N * sizeof(float));

    dim3 sThreads(16, 16);
    dim3 sBlocks((N + 15) / 16, (N + 15) / 16);
    scores_kernel<<<sBlocks, sThreads>>>(Q, K, scores, N, D);

    softmax_rows_kernel<<<N, 256>>>(scores, N);

    dim3 avThreads(16, 16);
    dim3 avBlocks((D + 15) / 16, (N + 15) / 16);
    av_kernel<<<avBlocks, avThreads>>>(scores, V, output, N, D);

    cudaDeviceSynchronize();
    cudaFree(scores);
}