#include <cuda_runtime.h>

__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    // Write code here
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    float sum=0.0f;
    for(int i=0;i<N;i++){
        sum+=x[i]*A[row*N+i];
    }
    y[row]=sum;
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int N) {
    dim3 threads(256);
    dim3 blocks((M + 255) / 256);
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
    cudaDeviceSynchronize();
}
