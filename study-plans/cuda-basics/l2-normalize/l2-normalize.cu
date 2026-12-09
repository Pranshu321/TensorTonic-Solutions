#include <cuda_runtime.h>
#include <math.h>

__global__ void reduce_sq_sum(const float* input, float* sumv, int N) {
    // Write code here
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float sum=0.0f;
    for(int i=idx;i<N;i+=stride){
        sum+=input[i]*input[i];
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
        atomicAdd(sumv, sdata[0]);
    }
    
}

__global__ void divide_by_sqrt(const float* input, float* output, const float* sumv, int N) {
    // Write code here
    float rsq = rsqrtf(*sumv);
    int idx=blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i=idx;i<N;i+=stride){
        output[i]=rsq*input[i];
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    float* d_sum;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));

    reduce_sq_sum<<<1, 256>>>(input, d_sum, N);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    divide_by_sqrt<<<blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}
