#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    // Write code here
    int row=blockIdx.x;
    if(row>=M) return;
    const float* row_in=input+row*N;
    float* row_out=output+row*N;
    int tid=threadIdx.x;
    float suare_sum=0.0f;
    for(int i=tid;i<N;i+=blockDim.x){
        float val = row_in[i];
        suare_sum+=val*val;
    }
    __shared__ float sq_sum[256];
    sq_sum[tid]=suare_sum;
    __syncthreads();
    
    for(int stride=blockDim.x/2;stride>0;stride=stride/2){
        if(tid<stride)
        sq_sum[tid]+=sq_sum[tid+stride];
        __syncthreads();
    }
    float mean=sq_sum[0]/N;
    float rms = rsqrtf(mean+eps);
    for(int i=tid;i<N;i+=blockDim.x){
        row_out[i] = row_in[i] * rms * gamma[i];
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}