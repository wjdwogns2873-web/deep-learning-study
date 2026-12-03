#include "Postprocessor.h"
#include <algorithm>
#include <iostream>

std::vector<Detection> Postprocessor::process(
    const float* output, 
    int numClasses, 
    float confThreshold, 
    float iouThreshold, 
    float scale, 
    int padW, 
    int padH, 
    int origW, 
    int origH
) {
    std::vector<Detection> detections;
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<float> classIds;

    const int numAnchors = 8400;
    const int numAttrs = 4 + numClasses;

    for (int i = 0; i < numAnchors; ++i) {
        float maxConf = 0.0f;
        int maxClassId = -1;

        for (int c = 0; c < numClasses; ++c) {
            float conf = output[(4 + c) * numAnchors + i];
            if (conf > maxConf) {
                maxConf = conf;
                maxClassId = c;
            }
        }

        if (maxConf < confThreshold) continue;

        float cx = output[0 * numAnchors + i];
        float cy = output[1 * numAnchors + i];
        float w  = output[2 * numAnchors + i];
        float h  = output[3 * numAnchors + i];

        float x = (cx - w / 2.0f - padW) / scale;
        float y = (cy - h / 2.0f - padH) / scale;
        float ww = w / scale;
        float hh = h / scale;

        cv::Rect box(x, y, ww, hh); // 탐지된 네모박스
        cv::Rect bounds(0, 0, origW, origH); // 원본 이미지
        box &= bounds; // 교집합을 구하면 클리핑 가능

        boxes.push_back(box);
        confidences.push_back(maxConf);
        classIds.push_back(maxClassId);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, iouThreshold, indices);

    for (int idx : indices) {
        Detection det;
        det.box = boxes[idx];
        det.conf = confidences[idx];
        det.classId = classIds[idx];
        detections.push_back(det);
    }

    return detections;
}