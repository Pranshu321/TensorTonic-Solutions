#include <cuda_runtime.h>
#include <math.h>

__global__ void l1_reduce_kernel(const float* input, float* d_sum, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (int i = idx; i < N; i += stride) {
        sum += fabsf(input[i]);
    }

    __shared__ float sdata[256];
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Accumulate each block's partial sum into global memory
    if (tid == 0) {
        atomicAdd(d_sum, sdata[0]);
    }
}

__global__ void l1_divide_kernel(const float* input, float* output, const float* d_sum, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float inv_sum=1.0/(*d_sum);
    for(int i=idx;i<N;i+=stride){
        output[i]=inv_sum*input[i];
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* d_sum = nullptr;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));

    l1_reduce_kernel<<<blocks, threads>>>(input, d_sum, N);
    l1_divide_kernel<<<blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}