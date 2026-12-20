#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, double* scratch, int N) {
    // Write code here
    int tid=threadIdx.x;
    int idx=blockDim.x*blockIdx.x+tid;
    int stride=blockDim.x*gridDim.x;
    double dot_sum=0.0f,square_sum_A=0.0f,sq_sum_B=0.0f;
    for(int i=idx;i<N;i+=stride){
        double a=A[i] , b=B[i];
        dot_sum+=a*b;
        square_sum_A+=a*a;
        sq_sum_B+=b*b;
    }
    __shared__ double s_dot[256];
__shared__ double s_a[256];
__shared__ double s_b[256];
    s_dot[tid] = dot_sum;
s_a[tid]   = square_sum_A;
s_b[tid]   = sq_sum_B;
__syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
        s_dot[tid] += s_dot[tid + s];
        s_a[tid]   += s_a[tid + s];
        s_b[tid]   += s_b[tid + s];
    }
    __syncthreads();
}
    if(tid==0){
        scratch[blockIdx.x*3+0] = s_dot[0];
        scratch[blockIdx.x*3+1] = s_a[0];
        scratch[blockIdx.x*3+2] = s_b[0];
    }
}

__global__ void cosine_finalize_kernel(const double* scratch, float* result, int blocks) {
    // Write code here
    double dot_tot=0.0f;
    double a_tot=0.0f;
    double b_tot=0.0f;

    for(int i=0;i<blocks;i++){
        dot_tot+=scratch[i*3+0];
        a_tot+=scratch[i*3+1];
        b_tot+=scratch[i*3+2];
    }

    *result=(float)(dot_tot/(sqrt(a_tot)*sqrt(b_tot)));
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    double* scratch;
    cudaMalloc(&scratch, 3 * blocks * sizeof(double));
    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result, blocks);
    cudaDeviceSynchronize();
    cudaFree(scratch);
}
