#include "Preprocessor.h"
#include <cuda_runtime.h>
#include <iostream>

static float* h_pinnedInput = nullptr;

cv::Mat Preprocessor::letterbox(const cv::Mat& src, int targetW, int targetH, float& scale, int& padW, int& padH) {
    int srcW = src.cols; // 1280
    int srcH = src.rows; // 640

    scale = std::min(static_cast<float>(targetW) / srcW, static_cast<float>(targetH) / srcH); // 0.5
    int newW = static_cast<int>(srcW * scale); // 640
    int newH = static_cast<int>(srcH * scale); // 320

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH));

    padW = (targetW - newW) / 2; // 0
    padH = (targetH - newH) / 2; // 160

    cv::Mat padded;
    int top = padH; // 160
    int bottom = targetH - newH - padH; // 160
    int left = padW; // 0
    int right = targetW - newW - padW; // 0
    cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    return padded;
}

// CPU Mat을 GPU로 비동기 복사
void Preprocessor::copyToGpu(const cv::Mat& cpuMat, GpuBuffer& gpuBuf, cudaStream_t stream) {
    cv::Mat rgbMat;
    cv::cvtColor(cpuMat, rgbMat, cv::COLOR_BGR2RGB);

    // HWC -> CHW
    // blobFromImage는 OpenCV에 내장된 함수. 데이터 정규화(0~255를 0~1의 실수) 뿐만 아니라 HWC를 CHW로 바꿔줌.
    cv::Mat chwMat;
    cv::dnn::blobFromImage(rgbMat, chwMat, 1.0 / 255.0, cv::Size(), cv::Scalar(), false, false);

    // Pinned Memory 할당 (최초 1회)
    if (h_pinnedInput == nullptr) cudaHostAlloc(&h_pinnedInput, gpuBuf.getSizeInBytes(), cudaHostAllocDefault);

    // CPU Mat 데이터를 Pinned 메모리로 복사 (memcpy)
    std::memcpy(h_pinnedInput, chwMat.ptr<float>(), gpuBuf.getSizeInBytes());

    cudaMemcpyAsync(gpuBuf.getData(), h_pinnedInput, gpuBuf.getSizeInBytes(), cudaMemcpyHostToDevice, stream);
}