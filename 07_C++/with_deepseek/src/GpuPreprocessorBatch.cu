#include "GpuPreprocessor.h"
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

// 배치 커널 (batchIdx: 몇번째 이미지인지)
__global__ void batchLetterboxKernel(
    const unsigned char* srcBatch, int srcW, int srcH, 
    float* dstBatch, int dstW, int dstH, 
    float scale, int padW, int padH, int batchSize
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int batchIdx = blockIdx.z;

    if (x >= dstW || y >= dstH || batchIdx >= batchSize) return;

    int srcX = (x - padW) / scale;
    int srcY = (y - padH) / scale;

    int srcOffset = batchIdx * srcW * srcH * 3;
    int dstOffset = batchIdx * 3 * dstW * dstH; // 배치당 전체 크기
    int channelSize = dstW * dstH;
    int pixelIdx = y * dstW + x;

    if (srcX >= 0 && srcX < srcW && srcY >= 0 && srcY < srcH) {
        int srcIdx = srcOffset + (srcY * srcW + srcX) * 3;
        dstBatch[dstOffset + 0 * channelSize + pixelIdx] = static_cast<float>(srcBatch[srcIdx + 2]) / 255.0f; // R
        dstBatch[dstOffset + 1 * channelSize + pixelIdx] = static_cast<float>(srcBatch[srcIdx + 1]) / 255.0f; // G
        dstBatch[dstOffset + 2 * channelSize + pixelIdx] = static_cast<float>(srcBatch[srcIdx]) / 255.0f;     // B
    } else {
        dstBatch[dstOffset + 0 * channelSize + pixelIdx] = 114.0f / 255.0f;
        dstBatch[dstOffset + 1 * channelSize + pixelIdx] = 114.0f / 255.0f;
        dstBatch[dstOffset + 2 * channelSize + pixelIdx] = 114.0f / 255.0f;
    }
}

GpuPreprocessorBatch::GpuPreprocessorBatch() {
    cudaMalloc(&d_src_, maxBatchSize_ * maxSrcW_ * maxSrcH_ * 3);
    // ★ d_dst_는 float 크기로 할당 ★
    cudaMalloc(&d_dst_, maxBatchSize_ * 640 * 640 * 3 * sizeof(float));
    cudaStreamCreate(&stream_);
}

GpuPreprocessorBatch::~GpuPreprocessorBatch() {
    if (d_src_) cudaFree(d_src_);
    if (d_dst_) cudaFree(d_dst_);
    if (stream_) cudaStreamDestroy(stream_);
}

std::vector<PreprocessResult> GpuPreprocessorBatch::processBatch(const std::vector<cv::Mat>& srcBatch, int targetW, int targetH) {
    std::vector<PreprocessResult> results;
    results.reserve(srcBatch.size());
    if (srcBatch.empty()) return results;
    int srcW = srcBatch[0].cols;
    int srcH = srcBatch[0].rows;
    int batchSize = srcBatch.size();

    for (int i = 0; i < batchSize; ++i) {
        cudaMemcpyAsync(d_src_ + i * srcW * srcH * 3, srcBatch[i].data, srcW * srcH * 3, cudaMemcpyHostToDevice, stream_);
    }

    float scale = std::min(static_cast<float>(targetW) / srcW, static_cast<float>(targetH) / srcH);
    int newW = static_cast<int>(srcW * scale);
    int newH = static_cast<int>(srcH * scale);
    int padW = (targetW - newW) / 2;
    int padH = (targetH - newH) / 2;

    dim3 block(16, 16);
    dim3 grid((targetW + block.x - 1) / block.x, (targetH + block.y - 1) / block.y, batchSize);
    batchLetterboxKernel<<<grid, block, 0, stream_>>>(
        d_src_, srcW, srcH, 
        d_dst_, targetW, targetH, 
        scale, padW, padH, batchSize
    );

    // ★ Mat 타입을 CV_32FC3 (float)로 변경 ★
    cv::Mat padded(targetH * batchSize, targetW, CV_32FC3); 
    
    // ★ 복사 크기에 sizeof(float) 곱하기 ★
    cudaMemcpyAsync(
        padded.data, 
        d_dst_, 
        batchSize * targetW * targetH * 3 * sizeof(float), 
        cudaMemcpyDeviceToHost, 
        stream_
    );
    cudaStreamSynchronize(stream_);

    for (int i = 0; i < batchSize; ++i) {
        PreprocessResult res;
        res.image = padded(cv::Rect(0, i * targetH, targetW, targetH)).clone();
        res.scale = scale;
        res.padW = padW;
        res.padH = padH;
        results.push_back(res);
    }

    return results;
}

PreprocessResult GpuPreprocessorBatch::process(const cv::Mat& src, int targetW, int targetH) {
    return processBatch({src}, targetW, targetH)[0];
}