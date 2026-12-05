#include "GpuPreprocessor.h"
#include <cuda_runtime.h>
#include <iostream>
#include <opencv2/opencv.hpp>

__global__ void letterboxKernel(
    const unsigned char* src, int srcW, int srcH, 
    unsigned char* dst, int dstW, int dstH, 
    float scale, int padW, int padH
);

PreprocessResult GpuPreprocessorTry1::process(const cv::Mat& src, int targetW, int targetH) {
    PreprocessResult result;
    if (src.empty()) return result;

    float scale = std::min(static_cast<float>(targetW) / src.cols, static_cast<float>(targetH) / src.rows);
    int newW = static_cast<int>(src.cols * scale);
    int newH = static_cast<int>(src.rows * scale);
    int padW = (targetW - newW) / 2;
    int padH = (targetH - newH) / 2;

    unsigned char* d_src = nullptr;
    unsigned char* d_dst = nullptr;
    cudaMalloc(&d_src, src.total() * src.channels());
    cudaMalloc(&d_dst, targetW * targetH * 3);

    // CPU -> GPU 복사
    cudaMemcpy(d_src, src.data, src.total() * src.channels(), cudaMemcpyHostToDevice);

    // CUDA 커널 실행 (2D 그리드)
    dim3 block(16, 16);
    dim3 grid((targetW + block.x - 1) / block.x, (targetH + block.y - 1) / block.y);

    letterboxKernel<<<grid, block>>>(d_src, src.cols, src.rows, d_dst, targetW, targetH, scale, padW, padH);

    // GPU -> CPU 복사 (결과)
    cv::Mat padded(targetH, targetW, CV_8UC3);
    cudaMemcpy(padded.data, d_dst, targetW * targetH * 3, cudaMemcpyDeviceToHost);

    cudaFree(d_src);
    cudaFree(d_dst);

    result.image = padded;
    result.scale = scale;
    result.padW = padW;
    result.padH = padH;
    return result;
}

__global__ void letterboxKernel(
    const unsigned char* src, int srcW, int srcH, 
    unsigned char* dst, int dstW, int dstH, 
    float scale, int padW, int padH
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; // 출력 X 좌표
    int y = blockIdx.y * blockDim.y + threadIdx.y; // 출력 Y 좌표

    if (x >= dstW || y >= dstH) return;

    int srcX = (x - padW) / scale;
    int srcY = (y - padH) / scale;

    int dstIdx = (y * dstW + x) * 3;

    if (srcX >= 0 && srcX < srcW && srcY >= 0 && srcY < srcH) {
        int srcIdx = (srcY * srcW + srcX) * 3;
        // BGR -> RGB 변환 (CUDA 커널에서 바로)
        dst[dstIdx] = src[srcIdx + 2]; // R
        dst[dstIdx + 1] = src[srcIdx + 1]; // G
        dst[dstIdx + 2] = src[srcIdx]; // B
    } else {
        // 여백은 회색으로 채움
        dst[dstIdx] = 114;
        dst[dstIdx + 1] = 114;
        dst[dstIdx + 2] = 114;
    }
}