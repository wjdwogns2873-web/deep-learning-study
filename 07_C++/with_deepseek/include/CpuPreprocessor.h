#pragma once
#include "IPreprocessor.h"

class CpuPreprocessor : public IPreprocessor {
public:
    PreprocessResult process(const cv::Mat& src, int targetW, int targetH) override {
        PreprocessResult result;
        int srcW = src.cols; // 1280
        int srcH = src.rows; // 640

        float scale = std::min(static_cast<float>(targetW) / srcW, static_cast<float>(targetH) / srcH); // 0.5
        int newW = static_cast<int>(srcW * scale); // 640
        int newH = static_cast<int>(srcH * scale); // 320

        cv::Mat resized;
        cv::resize(src, resized, cv::Size(newW, newH));

        int padW = (targetW - newW) / 2; // 0
        int padH = (targetH - newH) / 2; // 160

        cv::Mat padded;
        int top = padH; // 160
        int bottom = targetH - newH - padH; // 160
        int left = padW; // 0
        int right = targetW - newW - padW; // 0
        cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

        result.image = padded;
        result.scale = scale;
        result.padW = padW;
        result.padH = padH;
        return result;
    }

    std::vector<PreprocessResult> processBatch(const std::vector<cv::Mat>& srcBatch, int targetW, int targetH) override {
        std::vector<PreprocessResult> results;
        results.reserve(srcBatch.size());
        for (const auto& src : srcBatch) {
            results.push_back(process(src, targetW, targetH));
        }
        return results;
    }
};