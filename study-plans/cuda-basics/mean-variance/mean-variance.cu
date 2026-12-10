#include <cuda_runtime.h>

__global__ void mean_variance_kernel(const float* input, float* sum_out, float* sq_sum_out, int N) {
    // Write code here
    // extern __shared__ float smem[];
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    float local_sq  = 0.0f;

    for (int i = idx; i < N; i += stride) {
        float val = input[i];
        local_sum += val;
        local_sq  += val * val;
    }

    s_sum[tid] = local_sum;
    s_sq[tid]  = local_sq;
    __syncthreads();

    // Tree reduction in shared memory
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
            s_sq[tid]  += s_sq[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sum_out, s_sum[0]);
        atomicAdd(sq_sum_out, s_sq[0]);
    }
}

__global__ void finalize_mean_variance(float* mean_out , float* var_out, int N){
    float inv_n = 1.0f/static_cast<float>(N);
    float mean = (*mean_out)*inv_n;
    float sq_mean = (*var_out)*inv_n;
    float var = (sq_mean)-(mean*mean);

    *mean_out=mean;
    *var_out=var>0.0f?var:0.0f;
}

extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(mean_out, 0, sizeof(float));
    cudaMemset(var_out, 0, sizeof(float));
    mean_variance_kernel<<<blocks, threads>>>(input, mean_out, var_out, N);
    finalize_mean_variance<<<1, 1>>>(mean_out, var_out, N);
    cudaDeviceSynchronize();
}
