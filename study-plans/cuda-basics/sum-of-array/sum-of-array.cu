#include <cuda_runtime.h>

__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int idx=blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    float sum=0.0f;
    int stride = blockDim.x * gridDim.x;
    for(int i=idx;i<N;i+=stride){
        sum+=input[i];
    }
    __shared__ float sdata[256];
    sdata[tid]=sum;
    __syncthreads();
    for(int i=blockDim.x/2;i>0;i=i/2){
        if(tid<i)
        sdata[tid]+=sdata[tid+i];
        __syncthreads();
    }

    if(tid==0){
        atomicAdd(result , sdata[0]);
    }
    
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
