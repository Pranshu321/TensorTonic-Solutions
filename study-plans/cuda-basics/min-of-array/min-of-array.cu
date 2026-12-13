#include <cuda_runtime.h>
#include <float.h>

__global__ void init_result(float* result) {
    result[0] = FLT_MAX;
}

__device__ void atomicMinFloat(float* address, float val) {
    int*address_as_int = (int*)address;
    int old=*address_as_int , assumed;

    while(val < __int_as_float(old)){
        assumed=old;
        old=atomicCAS(address_as_int , assumed , __float_as_int(val));
    }
}

__global__ void min_kernel(const float* input, float* result, int N) {
    // Write code here
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float mini = FLT_MAX;
    for(int i=idx;i<N;i+=stride){
        mini=fminf(mini, input[i]);
    }
    __shared__ float sdata[256];
    sdata[tid]=mini;
    __syncthreads();

    for(int i=blockDim.x/2;i>0;i/=2){
        if(tid<i)
        sdata[tid]=fminf(sdata[tid] , sdata[tid+i]);
        __syncthreads();
    }

    if(tid==0){
        atomicMinFloat(result, sdata[0]);
    }
    
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    init_result<<<1, 1>>>(result);
    min_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
