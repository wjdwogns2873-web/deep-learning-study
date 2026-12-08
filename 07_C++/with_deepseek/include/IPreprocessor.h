#pragma once
#include "PreprocessResult.h"

// 순수 가상 함수
class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;

    // 이 함수를 상속받는 놈들은 무조건 이걸 구현해야 함.
    virtual PreprocessResult process(const cv::Mat& src, int targetW, int targetH) = 0;

    // 배치 이미지 처리
    virtual std::vector<PreprocessResult> processBatch(cosnt std::vector<cv::Mat>& srcBatch, int targetW, int targetH) = 0;
};