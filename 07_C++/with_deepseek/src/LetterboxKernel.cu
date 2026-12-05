#include <cuda_runtime.h>

__global__ void letterboxKernel(
    const unsigned char* src, int srcW, int srcH, 
    unsigned char* dst, int dstW, int dstH, 
    float scale, int padW, int padH
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) return;

    int srcX = (x - padW) / scale;
    int srcY = (y - padH) / scale;

    int dstIdx = (y * dstW + x) * 3;

    if (srcX >= 0 && srcX < srcW && srcY >= 0 && srcY < srcH) {
        int srcIdx = (srcY * srcW + srcX) * 3;
        dst[dstIdx] = src[srcIdx + 2];
        dst[dstIdx + 1] = src[srcIdx + 1];
        dst[dstIdx + 2] = src[srcIdx];
    } else {
        dst[dstIdx] = 114;
        dst[dstIdx + 1] = 114;
        dst[dstIdx + 2] = 114;
    }
}