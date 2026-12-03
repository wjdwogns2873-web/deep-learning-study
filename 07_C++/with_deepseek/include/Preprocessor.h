#pragma once
#include <opencv2/opencv.hpp>
#include "TensorRTBuffer.h"

class Preprocessor {
public:
    // 레터박스 전처리 (비율 유지 + 여백 채우기)
    static cv::Mat letterbox(const cv::Mat& src, int targetW, int targetH, float& scale, int& padW, int& padH);    

    // CPU 이미지를 GPU 버퍼로 비동기 복사 (HWC -> CHW 변환 포함)
    static void copyToGpu(const cv::Mat& cpuMat, GpuBuffer& gpuBuf, cudaStream_t stream);
};