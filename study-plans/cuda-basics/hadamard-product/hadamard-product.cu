#include <cuda_runtime.h>

__global__ void hadamard_kernel(const float* A, const float* B, float* C, int M, int N) {
    // Write code here
    int i=blockIdx.y * blockDim.y + threadIdx.y;
    int j=blockIdx.x * blockDim.x + threadIdx.x;

    if(i<M and j<N){
        int idx = i*N+j;
        C[idx]=A[idx]*B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    hadamard_kernel<<<blocks, threads>>>(A, B, C, M, N);
    cudaDeviceSynchronize();
}
