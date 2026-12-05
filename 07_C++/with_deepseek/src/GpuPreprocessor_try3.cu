#include "GpuPreprocessor.h"
#include <cuda_runtime.h>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cstring> // memcpy용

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
        dst[dstIdx] = src[srcIdx + 2]; // R
        dst[dstIdx + 1] = src[srcIdx + 1]; // G
        dst[dstIdx + 2] = src[srcIdx]; // B
    } else {
        dst[dstIdx] = 114;
        dst[dstIdx + 1] = 114;
        dst[dstIdx + 2] = 114;
    }
}

GpuPreprocessorTry3::GpuPreprocessorTry3() {
    cudaMalloc(&d_src_, 1920 * 1080 * 3);
    cudaMalloc(&d_dst_, 640 * 640 * 3);
    cudaStreamCreate(&stream_);

    pinned_src_ = std::make_unique<PinnedBuffer>(1920 * 1080 * 3);
}

GpuPreprocessorTry3::~GpuPreprocessorTry3() {
    if (d_src_) cudaFree(d_src_);
    if (d_dst_) cudaFree(d_dst_);
    if (stream_) cudaStreamDestroy(stream_);
}

PreprocessResult GpuPreprocessorTry3::process(const cv::Mat& src, int targetW, int targetH) {
    PreprocessResult result;
    if (src.empty()) return result;

    // 1. 크기/패딩 계산 (CPU)
    float scale = std::min(static_cast<float>(targetW) / src.cols, static_cast<float>(targetH) / src.rows);
    int newW = static_cast<int>(src.cols * scale);
    int newH = static_cast<int>(src.rows * scale);
    int padW = (targetW - newW) / 2;
    int padH = (targetH - newH) / 2;
    
    size_t dataSize = src.total() * src.channels();

    // CPU Mat -> Pinned Memory 복사 
    std::memcpy(pinned_src_->get(), src.data, dataSize);

    // Pinned Memory -> GPU 메모리 복사
    cudaMemcpyAsync(d_src_, pinned_src_->get(), dataSize, cudaMemcpyHostToDevice, stream_);

    // CUDA 커널 실행
    dim3 block(16, 16);
    dim3 grid((targetW + block.x - 1) / block.x, (targetH + block.y - 1) / block.y);
    letterboxKernel<<<grid, block, 0, stream_>>>(unified_src_, src.cols, src.rows, d_dst_, targetW, targetH, scale, padW, padH);

    // GPU -> CPU
    cv::Mat padded(targetH, targetW, CV_8UC3);
    cudaMemcpyAsync(padded.data, d_dst_, targetW * targetH * 3, cudaMemcpyDeviceToHost, stream_);

    cudaStreamSynchronize(stream_);

    result.image = padded;
    result.scale = scale;
    result.padW = padW;
    result.padH = padH;
    return result;
}