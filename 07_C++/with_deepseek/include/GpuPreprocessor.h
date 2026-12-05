#pragma once
#include "IPreprocessor.h"
#include <cuda_runtime.h>
#include "PinnedBuffer.h"
#include <memory>

// try 4
class GpuPreprocessorTry4 : public IPreprocessor {
private:
    unsigned char* unified_src_ = nullptr;
    unsigned char* d_dst_ = nullptr;
    cudaStream_t stream_; // 비동기 스트림
public:
    GpuPreprocessorTry4();
    ~GpuPreprocessorTry4();

    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override;
};

// try 1
class GpuPreprocessorTry1 : public IPreprocessor {
public:
    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override;
};

// try 2
class GpuPreprocessorTry2 : public IPreprocessor {
private:
    unsigned char* d_src_ = nullptr; // 입력용 GPU 메모리
    unsigned char* d_dst_ = nullptr; // 출력용 GPU 메모리
    cudaStream_t stream_; // 비동기 스트림
public:
    GpuPreprocessorTry2();
    ~GpuPreprocessorTry2();

    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override;
};

// try 3
class GpuPreprocessorTry3 : public IPreprocessor {
private:
    unsigned char* d_src_ = nullptr; // 입력용 GPU 메모리
    unsigned char* d_dst_ = nullptr; // 출력용 GPU 메모리
    cudaStream_t stream_; // 비동기 스트림

    std::unique_ptr<PinnedBuffer> pinned_src_;
public:
    GpuPreprocessorTry3();
    ~GpuPreprocessorTry3();

    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override;
};