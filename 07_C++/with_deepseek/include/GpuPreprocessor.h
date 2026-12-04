#pragma once
#include "IPreprocessor.h"
#include <cuda_runtime.h>

class GpuPreprocessor : public IPreprocessor {
private:
    unsigned char* d_src_ = nullptr; // 입력용 GPU 메모리
    unsigned char* d_dst_ = nullptr; // 출력용 GPU 메모리
    cudaStream_t stream_; // 비동기 스트림
public:
    GpuPreprocessor();
    ~GpuPreprocessor();

    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override;
};