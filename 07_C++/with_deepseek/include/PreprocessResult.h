#pragma once
#include <opencv2/opencv.hpp>

struct PreprocessResult {
    cv::Mat image; // 레터박스 처리된 이미지
    float scale;
    int padW;
    int padH;
};