#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

struct Detection {
    cv::Rect box;
    float conf;
    int classId;
};

class Postprocessor {
public:
    static std::vector<Detection> process(
        const float* output, 
        int numClasses, 
        float confThreshold, 
        float iouThreshold, 
        float scale, 
        int padW, 
        int padH, 
        int origW, 
        int origH
    );
};