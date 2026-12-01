#include <cuda_runtime.h>

__global__ void outer_product_kernel(const float* a, const float* b, float* C, int M, int N) {
    // Write code here
    int i = blockIdx.y * blockDim.y + threadIdx.y; // row idx
    int j = blockIdx.x * blockDim.x + threadIdx.x; // col idx

    if(i<M and j<N){
        int idx = i*N + j;
        C[idx] = a[i]*b[j];
    }
}

extern "C" void solve(const float* a, const float* b, float* C, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    outer_product_kernel<<<blocks, threads>>>(a, b, C, M, N);
    cudaDeviceSynchronize();
}
