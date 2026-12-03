#pragma once
#include "IPreprocessor.h"

class GpuPreprocessor : public IPreprocessor {
public:
    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override {
        // CUDA 커널을 이용한 GPU 레터박스
        PreprocessResult dummy;
        return dummy;
    }
};