#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    // Write code here
    int row=blockIdx.x;
    if(row>=M) return;

    int tid = threadIdx.x;
    const float* row_in = input+row*N; // so here row is the kind of the index or the row staring which we will get everytime
    float* row_out = output+row*N;

    float local_sum=0.0f;
    float local_square_sum=0.0f;
    for(int j=tid; j<N; j+=blockDim.x){
        float val = row_in[j];
        local_sum += val;
        local_square_sum += val * val;
    }

    __shared__ float s_sum[256];
    __shared__ float sq_sum[256];
    s_sum[tid]=local_sum;
    sq_sum[tid]=local_square_sum;
    __syncthreads();

    for(int stride=blockDim.x/2; stride>0 ; stride=stride/2){
        if(tid<stride){
            s_sum[tid]+=s_sum[tid + stride];
            sq_sum[tid]+=sq_sum[tid + stride];
        }
        __syncthreads();
    }

    float mean = s_sum[0]/N;
    float var = (sq_sum[0]/N) - (mean*mean);
    float inv_std = rsqrtf(fmaxf(var,0.0f)+eps);

    for(int j=tid; j<N; j+=blockDim.x){
        row_out[j] = (row_in[j] - mean) * inv_std * gamma[j] + beta[j];
    }
    
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
