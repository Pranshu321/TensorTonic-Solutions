#include <cuda_runtime.h>
#include <float.h>

__global__ void max_pool_2d_kernel(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    // Write code here
    int rowIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int colIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int outH=(H-kH)/sH+1;
    int outW=(W-kW)/sW+1;

    if(rowIdx<outH and colIdx<outW){
        float sum=-FLT_MAX;
        for(int i=0;i<kH;i++){
            for(int j=0;j<kW;j++){
                int inIdx = (rowIdx*sH+i)*W+(colIdx*sW+j);
                sum=fmaxf(sum , input[inIdx]);
            }
            output[(rowIdx)*outW+colIdx]=sum;
        }
    }
}

extern "C" void solve(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    int outH = (H - kH) / sH + 1;
    int outW = (W - kW) / sW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    max_pool_2d_kernel<<<blocks, threads>>>(input, output, H, W, kH, kW, sH, sW);
    cudaDeviceSynchronize();
}
