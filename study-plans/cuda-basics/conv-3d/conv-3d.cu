#include <cuda_runtime.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    // Write code here
    int rowIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int colIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int daiIdx = blockIdx.z * blockDim.z + threadIdx.z;
    int outH = H-kH+1;
    int outW = W-kW+1;
    int outD = D-kD+1;

    if(rowIdx<outH and colIdx<outW and (daiIdx<outD)){
         float sum=0.0f;
        for(int i=0;i<kH;i++){
            for(int j=0;j<kW;j+=1){
                for(int k=0;k<kD;k++){
                    int Inidx=(daiIdx+k)*(H*W)+(rowIdx+i)*W+(colIdx+j);
                    int kIdx = k*(kH*kW)+i*kW+j;
                    sum+=input[Inidx]*kernel[kIdx];
                }
            }
        }
        output[daiIdx*(outH*outW)+rowIdx*outW+colIdx]=sum;
    }
    
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}
