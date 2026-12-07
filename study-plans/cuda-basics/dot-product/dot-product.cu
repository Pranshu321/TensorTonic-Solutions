#include <cuda_runtime.h>

__global__ void dot_kernel(const float* A, const float* B, float* C, int N) {
    // Write code here
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i=idx;i<N;i+=stride){
        atomicAdd(&C[0], A[i]*B[i]);
    }
    
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
