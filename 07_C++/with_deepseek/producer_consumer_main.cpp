#include "TensorRTBuffer.h"
#include "Preprocessor.h"
#include "Postprocessor.h"
#include "YoloTRT.h"
#include "ThreadSafeQueue.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <queue>

std::atomic<int> g_totalFrames(0);
ThreadSafeQueue<cv::Mat> g_frameQueue(10);

void consumer(YoloTRT& trt, BufferPool& inputPool, BufferPool& outputPool) {
    auto context = trt.createContext();
    cudaStream_t stream = trt.createStream();

    cv::Mat src;
    while (g_frameQueue.pop(src)) {
        float scale; int padW, padH;
        cv::Mat letterboxed = Preprocessor::letterbox(src, 640, 640, scale, padW, padH);

        auto inputBuf = inputPool.acquire();
        auto outputBuf = outputPool.acquire();

        Preprocessor::copyToGpu(letterboxed, *inputBuf, stream);

        trt.infer(*context, *inputBuf, *outputBuf, stream); // outputBuf의 data에 각인되는듯

        // GPU -> CPU 복사
        std::vector<float> cpuOutput((4 + 80) * 8400);
        cudaMemcpyAsync(cpuOutput.data(), outputBuf->getData(), cpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        auto detections = Postprocessor::process(
            cpuOutput.data(), 80, 0.25f, 0.45f, 
            scale, padW, padH, src.cols, src.rows
        );

        g_totalFrames.fetch_add(1);
    }

    trt.destroyStream(stream);
}

int main() {
    int w = 640, h = 640;
    int numClasses = 80;

    YoloTRT trt("yolov8n.trtexec.engine", w, h);

    size_t inputSize = w * h * 3 * sizeof(float);
    size_t outputSize = (4 + numClasses) * 8400 * sizeof(float);

    BufferPool inputPool(6, inputSize);
    BufferPool outputPool(6, outputSize);

    std::vector<std::thread> consumers;
    for (int i = 0; i < 3; ++i) {
        consumers.emplace_back(consumer, std::ref(trt), std::ref(inputPool), std::ref(outputPool));
    }

    cv::VideoCapture cap("sample.mp4");
    if (!cap.isOpened()) {
        std::cerr << "동영상을 열 수 없습니다.\n";
        return -1;
    }

    auto start = std::chrono::high_resolution_clock::now();
    cv::Mat frame;
    int frameCount = 0;
    int maxFrames = 300;

    while (cap.read(frame) && frameCount < maxFrames) {
        g_frameQueue.push(frame.clone());
        frameCount++;
    }

    g_frameQueue.setFinished();

    for (auto& t : consumers) {
        t.join();
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "총 처리 프레임: " << g_totalFrames.load() << ", 총 소요 시간: " << ms << "ms, 평균 FPS: "
              << (g_totalFrames.load() / (ms / 1000.0)) << "FPS\n";

    return 0;
}
