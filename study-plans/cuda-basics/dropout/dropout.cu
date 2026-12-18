#include <cuda_runtime.h>

__global__ void dropout_kernel(const float* input, const float* mask, float* output, float p, int N) {
    // Write code here
    int idx=blockIdx.x*blockDim.x+threadIdx.x;

    if(idx<N){
        float inv_p = 1.0/(1.0-p);
        output[idx] = input[idx]*mask[idx]*inv_p;
    }
}

extern "C" void solve(const float* input, const float* mask, float* output, float p, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    dropout_kernel<<<blocks, threads>>>(input, mask, output, p, N);
    cudaDeviceSynchronize();
}