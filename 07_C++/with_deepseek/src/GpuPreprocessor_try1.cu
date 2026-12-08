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

std::vector<PreprocessResult> GpuPreprocessorTry1::processBatch(const std::vector<cv::Mat>& srcBatch, int targetW, int targetH) {
    std::cerr << "[Warning] GpuPreprocessorTry1은 배치 처리를 지원하지 않습니다.\n";
    return {}; // 빈 결과 반환
}