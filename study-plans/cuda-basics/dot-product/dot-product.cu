#include <cuda_runtime.h>

__global__ void dot_kernel(const float* A, const float* B, float* C, int N) {
    // Write code here
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int tid=threadIdx.x;
    float sum=0.0f;
    __shared__ float sdata[256];
    for(int i=idx;i<N;i+=stride){
        sum+=A[i]*B[i];
    }
    sdata[tid]=sum;
    __syncthreads();

    for(int i=blockDim.x/2;i>0;i=i/2){
        if(tid<i)
        sdata[tid]+=sdata[tid+i];
        __syncthreads();
    }

    if(tid==0){
        atomicAdd(C , sdata[0]);
    }
    
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
