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

void consumerBatch(YoloTRT& trt, 
    BufferPool& inputPool, 
    BufferPool& outputPool, 
    std::unique_ptr<IPreprocessor> preprocessor) 
{
    auto context = trt.createContext();
    cudaStream_t stream = trt.createStream();

    std::vector<cv::Mat> batch;
    batch.reserve(32);

    cv::Mat src;
    double totalProcessTime = 0.0;
    int processedFrames = 0;

    while (g_frameQueue.pop(src) || !g_isFinished.load()) {
        if (!src.empty()) {
            batch.push_back(src);
            src = cv::Mat();
        }

        if (batch.size() == 32 || (g_isFinished.load() && !batch.empty())) {
            auto t1 = std::chrono::high_resolution_clock::now();

            auto results = preprocessor->processBatch(batch, 640, 640);

            for (size_t i = 0; i < results.size(); ++i) {
                PreprocessResult pre = results[i];
                auto inputBuf = inputPool.acquire();
                auto outputBuf = outputPool.acquire();
                Preprocessor::copyToGpu(results[i].image, *inputBuf, stream);
                trt.infer(*context, *inputBuf, *outputBuf, stream);

                std::vector<float> cpuOutput(300 * 6);
                cudaMemcpyAsync(cpuOutput.data(), outputBuf->getData(), cpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                for (int j = 0; j < 300; ++j) {
                    float x1 = cpuOutput[j * 6 + 0];
                    float y1 = cpuOutput[j * 6 + 1];
                    float x2 = cpuOutput[j * 6 + 2];
                    float y2 = cpuOutput[j * 6 + 3];
                    float score = cpuOutput[j * 6 + 4];
                    float classId = static_cast<int>(cpuOutput[j * 6 + 5]);

                    if (score < 0.25f) continue;

                    int origX1 = static_cast<int>((x1 - pre.padW) / pre.scale);
                    int origY1 = static_cast<int>((y1 - pre.padH) / pre.scale);
                    int origX2 = static_cast<int>((x2 - pre.padW) / pre.scale);
                    int origY2 = static_cast<int>((y2 - pre.padH) / pre.scale);

                    cv::rectangle(src, cv::Rect(origX1, origY1, origX2 - origX1, origY2 - origY1), cv::Scalar(0, 255, 0), 2);
                }
            }
            auto t2 = std::chrono::high_resolution_clock::now();
            totalProcessTime += std::chrono::duration<double, std::milli>(t2 - t1).count();
            processedFrames += batch.size();
            batch.clear();
        }
    }

    double avgMs = totalProcessTime / processedFrames;
    std::cout << "# 배치 순수 처리 시간: " << avgMs << "ms, FPS: " << (1000.0 / avgMs) << "\n";

    trt.destroyStream(stream);
}

void consumer(YoloTRT& trt, 
    BufferPool& inputPool, 
    BufferPool& outputPool, 
    std::unique_ptr<IPreprocessor> preprocessor) 
{
    auto context = trt.createContext();
    cudaStream_t stream = trt.createStream();

    // IPreprocessor* preprocessor = new CpuPreprocessor();
    // IPreprocessor* preprocessor = new GpuPreprocessor();
    // GpuPreprocessor preprocessor;
    // auto preprocessor = std::make_unique<GpuPreprocessor>();

    double totalProcessTime = 0.0;
    int processedFrames = 0;

    cv::Mat src;
    while (g_frameQueue.pop(src) || !g_isFinished.load()) {
        if (src.empty()) { std::this_thread::yield(); continue; }

        auto t1 = std::chrono::high_resolution_clock::now();

        // 전처리 (CPU or GPU)
        PreprocessResult pre = preprocessor->process(src, 640, 640);

        auto inputBuf = inputPool.acquire();
        auto outputBuf = outputPool.acquire();

        // GPU 복사 및 추론
        Preprocessor::copyToGpu(pre.image, *inputBuf, stream);
        trt.infer(*context, *inputBuf, *outputBuf, stream);

        // 결과 복사
        std::vector<float> cpuOutput(300 * 6);
        cudaMemcpyAsync(cpuOutput.data(), outputBuf->getData(), cpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (int i = 0; i < 300; ++i) {
            float x1 = cpuOutput[i * 6 + 0];
            float y1 = cpuOutput[i * 6 + 1];
            float x2 = cpuOutput[i * 6 + 2];
            float y2 = cpuOutput[i * 6 + 3];
            float score = cpuOutput[i * 6 + 4];
            float classId = static_cast<int>(cpuOutput[i * 6 + 5]);

            if (score < 0.25f) continue;

            int origX1 = static_cast<int>((x1 - pre.padW) / pre.scale);
            int origY1 = static_cast<int>((y1 - pre.padH) / pre.scale);
            int origX2 = static_cast<int>((x2 - pre.padW) / pre.scale);
            int origY2 = static_cast<int>((y2 - pre.padH) / pre.scale);

            cv::rectangle(src, cv::Rect(origX1, origY1, origX2 - origX1, origY2 - origY1), cv::Scalar(0, 255, 0), 2);
        }

        if (g_totalFrames.load() % 50 == 0) {
            std::string filename = "result_" + std::to_string(g_totalFrames.load()) + ".jpg";
            cv::imwrite(filename, src);
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        totalProcessTime += std::chrono::duration<double, std::milli>(t2 - t1).count();
        processedFrames++;

        g_totalFrames.fetch_add(1);
        src = cv::Mat(); // 다음 루프를 위해 초기화
    }

    double avgMs = totalProcessTime / processedFrames;
    std::cout << "# 순수 처리 시간: " << cv::format("%.1f", avgMs) << "ms, FPS: " << (1000 / avgMs) << "\n";

    trt.destroyStream(stream);
}

int main(int argc, char* argv[]) {
    int mode = 1;
    if (argc > 1) mode = std::stoi(argv[1]);

    // ★ 웜업용과 워커용을 따로 생성! (소유권 문제 해결) ★
    auto warmupPreprocessor = createPreprocessor(mode);
    auto workerPreprocessor = createPreprocessor(mode);

    int w = 640, h = 640;
    std::string enginePath = "/content/drive/MyDrive/tools/yolov8n_rebuilt.engine";
    YoloTRT trt(enginePath, w, h);

    size_t inputSize = w * h * 3 * sizeof(float);
    size_t outputSize = 300 * 6 * sizeof(float);
    BufferPool inputPool(6, inputSize);
    BufferPool outputPool(6, outputSize);

    // 1. 프레임 미리 로드
    std::vector<cv::Mat> frames;
    frames.reserve(300);
    cv::VideoCapture cap("/content/drive/MyDrive/tools/sample.mp4");
    cv::Mat frame;
    while (cap.read(frame) && frames.size() < 300) {
        frames.push_back(frame.clone());
    }
    cap.release();
    std::cout << "프레임 로드 완료: " << frames.size() << "개\n";

    // 2. 웜업 (warmupPreprocessor 사용)
    std::cout << "Warming up...\n";
    auto context = trt.createContext();
    cudaStream_t stream = trt.createStream();
    for (int i = 0; i < 10; ++i) {
        PreprocessResult pre = warmupPreprocessor->process(frames[0], 640, 640);
        auto inputBuf = inputPool.acquire();
        auto outputBuf = outputPool.acquire();
        Preprocessor::copyToGpu(pre.image, *inputBuf, stream);
        trt.infer(*context, *inputBuf, *outputBuf, stream);
        cudaStreamSynchronize(stream);
    }

    // 3. 워커 스레드 시작 (workerPreprocessor 사용)
    std::thread workerThread;
    if (mode == 6) {
        workerThread = std::thread(consumerBatch, std::ref(trt), std::ref(inputPool), std::ref(outputPool), std::move(workerPreprocessor));
    } else {
        workerThread = std::thread(consumer, std::ref(trt), std::ref(inputPool), std::ref(outputPool), std::move(workerPreprocessor));
    }

    // 4. ★ 생산자: 프레임을 큐에 넣기 ★
    auto t1 = std::chrono::high_resolution_clock::now();
    for (auto& src : frames) {
        while (!g_frameQueue.push(src)) {
            std::this_thread::yield();
        }
    }

    g_isFinished = true;
    workerThread.join();

    auto t2 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "총 처리 시간: " << ms << "ms, 평균 FPS: " << (frames.size() / (ms / 1000.0)) << "\n";

    return 0;
}

// int main(int argc, char* argv[]) {
//     int mode = 1;
//     if (argc > 1) mode = std::stoi(argv[1]);

//     std::unique_ptr<IPreprocessor> preprocessor;
//     switch (mode)
//     {
//         case 1: preprocessor = std::make_unique<CpuPreprocessor>(); break;
//         case 2: preprocessor = std::make_unique<GpuPreprocessorTry1>(); break;
//         case 3: preprocessor = std::make_unique<GpuPreprocessorTry2>(); break;
//         case 4: preprocessor = std::make_unique<GpuPreprocessorTry3>(); break;
//         case 5: preprocessor = std::make_unique<GpuPreprocessorTry4>(); break;
//         case 6: preprocessor = std::make_unique<GpuPreprocessorBatch>(); break;
//         default: return -1;
//     }

//     std::cout << "=== 실행 모드: " << mode << " ===\n";

//     int w = 640, h = 640;

//     std::string enginePath = "/content/drive/MyDrive/tools/yolov8n_rebuilt.engine";
//     YoloTRT trt(enginePath, w, h);

//     size_t inputSize = w * h * 3 * sizeof(float);
//     // size_t outputSize = (4 + numClasses) * 8400 * sizeof(float);
//     size_t outputSize = 300 * 6 * sizeof(float);

//     BufferPool inputPool(6, inputSize);
//     BufferPool outputPool(6, outputSize);

//     // 1. ★ 프레임 미리 로드 ★
//     std::vector<cv::Mat> frames;
//     frames.reserve(300); // 메모리 미리 확보
//     cv::VideoCapture cap("/content/drive/MyDrive/tools/sample.mp4");
//     cv::Mat frame;
//     while (cap.read(frame) && frames.size() < 300) {
//         frames.push_back(frame.clone()); // clone으로 복사 (원본 덮어쓰기 방지)
//     }
//     cap.release();
//     std::cout << "프레임 로드 완료: " << frames.size() << "개\n";




//     // 2. ★ 웜업 (Warm-up) ★
//     std::cout << "Warming up...\n";
//     auto context = trt.createContext();
//     cudaStream_t stream = trt.createStream();
//     for (int i = 0; i < 10; ++i) {
//         PreprocessResult pre = preprocessor->process(frames[0], 640, 640);
//         auto inputBuf = inputPool.acquire();
//         auto outputBuf = outputPool.acquire();
//         Preprocessor::copyToGpu(pre.image, *inputBuf, stream);
//         trt.infer(*context, *inputBuf, *outputBuf, stream);
//         cudaStreamSynchronize(stream);
//     }


//     std::thread workerThread;
//     if (mode == 6) {
//         workerThread = std::thread(consumerBatch, std::ref(trt), std::ref(inputPool), std::ref(outputPool), std::move(preprocessor));
//     } else {
//         workerThread = std::thread(consumer, std::ref(trt), std::ref(inputPool), std::ref(outputPool), std::move(preprocessor));
//     }

//     g_isFinished = true;
//     workerThread.join();
//     return 0;



    // 3. ★ 진짜 측정 시작 ★
    // auto t1 = std::chrono::high_resolution_clock::now();
    // int processedFrames = 0;
    
    // for (auto& src : frames) {
    //     PreprocessResult pre = preprocessor->process(src, 640, 640);
    //     auto inputBuf = inputPool.acquire();
    //     auto outputBuf = outputPool.acquire();
    //     Preprocessor::copyToGpu(pre.image, *inputBuf, stream);
    //     trt.infer(*context, *inputBuf, *outputBuf, stream);
        
    //     std::vector<float> cpuOutput(300 * 6);
    //     cudaMemcpyAsync(cpuOutput.data(), outputBuf->getData(), cpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    //     cudaStreamSynchronize(stream);

    //     for (int i = 0; i < 300; ++i) {
    //         float x1 = cpuOutput[i * 6 + 0];
    //         float y1 = cpuOutput[i * 6 + 1];
    //         float x2 = cpuOutput[i * 6 + 2];
    //         float y2 = cpuOutput[i * 6 + 3];
    //         float score = cpuOutput[i * 6 + 4];
    //         float classId = static_cast<int>(cpuOutput[i * 6 + 5]);

    //         if (score < 0.25f) continue;

    //         int origX1 = static_cast<int>((x1 - pre.padW) / pre.scale);
    //         int origY1 = static_cast<int>((y1 - pre.padH) / pre.scale);
    //         int origX2 = static_cast<int>((x2 - pre.padW) / pre.scale);
    //         int origY2 = static_cast<int>((y2 - pre.padH) / pre.scale);

    //         cv::rectangle(src, cv::Rect(origX1, origY1, origX2 - origX1, origY2 - origY1), cv::Scalar(0, 255, 0), 2);
    //     }
        
    //     processedFrames++;
    // }

    // auto t2 = std::chrono::high_resolution_clock::now();
    // double ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    // std::cout << "총 처리 시간: " << ms << "ms, 평균 FPS: " << (processedFrames / (ms / 1000.0)) << "\n";

    // return 0;
// }


// int main(int argc, char* argv[]) {
//     int mode = 1;
//     if (argc > 1) mode = std::stoi(argv[1]);

//     std::unique_ptr<IPreprocessor> preprocessor;
//     switch (mode)
//     {
//         case 1: preprocessor = std::make_unique<CpuPreprocessor>(); break;
//         case 2: preprocessor = std::make_unique<GpuPreprocessorTry1>(); break;
//         case 3: preprocessor = std::make_unique<GpuPreprocessorTry2>(); break;
//         case 4: preprocessor = std::make_unique<GpuPreprocessorTry3>(); break;
//         case 5: preprocessor = std::make_unique<GpuPreprocessorTry4>(); break;
//         default: return -1;
//     }

//     std::cout << "=== 실행 모드: " << mode << " ===\n";

//     int w = 640, h = 640;
//     int numClasses = 80;
//     std::string modelPath = "/content/drive/MyDrive/tools/yolov8n_rebuilt.engine";
//     YoloTRT trt(modelPath, w, h);

//     size_t inputSize = w * h * 3 * sizeof(float);
//     // size_t outputSize = (4 + numClasses) * 8400 * sizeof(float);
//     size_t outputSize = 300 * 6 * sizeof(float);

//     BufferPool inputPool(6, inputSize);
//     BufferPool outputPool(6, outputSize);

//     std::cout << "Warming Up\n";
//     {
//         auto context = trt.createContext();
//         cudaStream_t stream = trt.createStream();

//         for (int i = 0; i < 20; ++i) {
//             cv::Mat dummy = cv::Mat::zeros(640, 640, CV_8UC3);
//             auto inputBuf = inputPool.acquire();
//             auto outputBuf = outputPool.acquire();
//             Preprocessor::copyToGpu(dummy, *inputBuf, stream);
//             trt.infer(*context, *inputBuf, *outputBuf, stream);
//         }
//         std::cout << "Warming Up End\n";
//     }

//     // auto start = std::chrono::high_resolution_clock::now();

//     std::thread consumerThread(consumer, std::ref(trt), std::ref(inputPool), std::ref(outputPool), std::move(preprocessor));

//     // producer
//     cv::VideoCapture cap("/content/drive/MyDrive/tools/sample.mp4");
//     cv::Mat frame;
//     int frameCount = 0;
//     int maxFrames = 300;

//     while (cap.read(frame) && frameCount < maxFrames) {
//         while (!g_frameQueue.push(frame.clone())) {
//             std::this_thread::yield(); // 꽉 찼으면 양보
//         }
//         frameCount++;
//     }

//     g_isFinished = true;
//     consumerThread.join();
    
//     // auto end = std::chrono::high_resolution_clock::now();
//     // double ms = std::chrono::duration<double, std::milli>(end - start).count();
//     // std::cout << "# 총 처리 프레임: " << g_totalFrames.load() << ", 총 소요 시간: " << ms << "ms, 평균 FPS: "
//     //           << (g_totalFrames.load() / (ms / 1000.0)) << "FPS\n";

//     return 0;
// }