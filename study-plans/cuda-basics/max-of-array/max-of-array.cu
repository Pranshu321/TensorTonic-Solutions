#include <cuda_runtime.h>
#include <float.h>

__global__ void max_kernel(const float* input, float* result, int N) {
    // Write code here
    __shared__ float sdata[256];
    float currmax=-FLT_MAX;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i=idx;i<N;i+=stride){
        currmax=fmaxf(currmax , input[i]);
    }
    sdata[tid]=currmax;
    __syncthreads();

    for(int i=blockDim.x/2;i>0;i=i/2){
        if(tid<i)
        sdata[tid]=fmaxf(sdata[tid+i],sdata[tid]);
        __syncthreads();
    }

   if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float neg_inf = -FLT_MAX;
    cudaMemcpy(result, &neg_inf, sizeof(float), cudaMemcpyHostToDevice);
    max_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
