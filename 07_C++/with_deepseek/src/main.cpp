#include "TensorRTBuffer.h"
#include "Preprocessor.h"
#include "Postprocessor.h"
#include "YoloTRT.h"
#include "ThreadSafeQueue.h"
#include "LockFreeRingBuffer.h"
#include "CpuPreprocessor.h"
#include "GpuPreprocessor.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <queue>

LockFreeRingBuffer<cv::Mat, 10> g_frameQueue; // 10개짜리 링 버퍼
std::atomic<bool> g_isFinished(false);
std::atomic<int> g_totalFrames(0);


void consumer(YoloTRT& trt, BufferPool& inputPool, BufferPool& outputPool) {
    std::cout << "consumer 시작\n"; 
    auto context = trt.createContext();
    cudaStream_t stream = trt.createStream();
    // std::cout << "Context/Stream 생성 완료\n"; 

    // IPreprocessor* preprocessor = new CpuPreprocessor();
    // IPreprocessor* preprocessor = new GpuPreprocessor();
    GpuPreprocessor preprocessor;
    // std::cout << "GpuPreprocessor 생성 완료\n";


    cv::Mat src;
    while (true) {
        if (g_frameQueue.pop(src)) {
            // std::cout << "Pop 성공: " << g_totalFrames.load() << "\n";
            PreprocessResult pre = preprocessor.process(src, 640, 640);
            // std::cout << "전처리 완료\n";

            // float scale; int padW, padH;
            // cv::Mat letterboxed = Preprocessor::letterbox(src, 640, 640, scale, padW, padH);

            auto inputBuf = inputPool.acquire();
            auto outputBuf = outputPool.acquire();

            // std::cout << "버퍼 대여 완료\n";

            Preprocessor::copyToGpu(pre.image, *inputBuf, stream);
            trt.infer(*context, *inputBuf, *outputBuf, stream);

            // std::cout << "추론 완료\n";

            // std::vector<float> cpuOutput((4 + 80) * 8400);
            std::vector<float> cpuOutput(300 * 6);
            cudaMemcpyAsync(cpuOutput.data(), outputBuf->getData(), cpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            // std::cout << "결과 복사 완료\n";

            // NMS가 이미 끝났으므로, 바로 파싱
            for (int i = 0; i < 300; ++i) {
                float x1 = cpuOutput[i * 6 + 0];
                float y1 = cpuOutput[i * 6 + 1];
                float x2 = cpuOutput[i * 6 + 2];
                float y2 = cpuOutput[i * 6 + 3];
                float score = cpuOutput[i * 6 + 4];
                float classId = static_cast<int>(cpuOutput[i * 6 + 5]);

                if (score < 0.25f) continue;

                int origX1 = static_cast<int>( (x1 - pre.padW) / pre.scale );
                int origY1 = static_cast<int>( (y1 - pre.padH) / pre.scale );
                int origX2 = static_cast<int>( (x2 - pre.padW) / pre.scale );
                int origY2 = static_cast<int>( (y2 - pre.padH) / pre.scale );

                cv::rectangle(src, cv::Rect(origX1, origY1, origX2 - origX1, origY2 - origY1), cv::Scalar(0, 255, 0), 2);
            }

            // auto detections = Postprocessor::process(
            //     cpuOutput.data(), 80, 0.25f, 0.45f, 
            //     pre.scale, pre.padW, pre.padH, src.cols, src.rows
            // );


            if (g_totalFrames.load() % 50 == 0) {
                std::string filename = "result_" + std::to_string(g_totalFrames.load()) + ".jpg";
                cv::imwrite(filename, src);
                std::cout << "[" << g_totalFrames.load() << "] 저장 완료: " << filename << "\n";
            }

            
            g_totalFrames.fetch_add(1);
        } else {
            if (g_isFinished.load() && g_totalFrames.load() >= 300) break;
            std::this_thread::yield(); // lock-free는 기다릴 때 yield 필수
        }

        std::cout << g_totalFrames.load() << "\n";
    }
    trt.destroyStream(stream);
}

int main() {
    int w = 640, h = 640;
    int numClasses = 80;

    // YoloTRT trt("/content/drive/MyDrive/tools/yolov8n.trtexec.engine", w, h);
    YoloTRT trt("/content/drive/MyDrive/tools/yolov8n_rebuilt.engine", w, h);

    size_t inputSize = w * h * 3 * sizeof(float);
    // size_t outputSize = (4 + numClasses) * 8400 * sizeof(float);
    size_t outputSize = 300 * 6 * sizeof(float);

    BufferPool inputPool(6, inputSize);
    BufferPool outputPool(6, outputSize);

    std::thread consumerThread(consumer, std::ref(trt), std::ref(inputPool), std::ref(outputPool));

    // producer
    cv::VideoCapture cap("/content/drive/MyDrive/tools/sample.mp4");
    cv::Mat frame;
    int frameCount = 0;
    int maxFrames = 300;

    auto start = std::chrono::high_resolution_clock::now();
    while (cap.read(frame) && frameCount < maxFrames) {
        while (!g_frameQueue.push(frame.clone())) {
            std::this_thread::yield(); // 꽉 찼으면 양보
        }
        frameCount++;
        // std::cout << "frameCount: " << frameCount << "\n";
    }

    std::cout << "while문 빠져나옴\n";
    g_isFinished = true;
    consumerThread.join();
    std::cout << "consumerThread join\n";
    
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "총 처리 프레임: " << g_totalFrames.load() << ", 총 소요 시간: " << ms << "ms, 평균 FPS: "
              << (g_totalFrames.load() / (ms / 1000.0)) << "FPS\n";

    return 0;
}