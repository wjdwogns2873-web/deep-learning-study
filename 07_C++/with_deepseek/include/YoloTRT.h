#pragma once
#include <NvInfer.h>
#include "TensorRTBuffer.h"
#include <memory>
#include <string>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override;
};

class YoloTRT {
private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    // context_는 스레드별로 만들 거라서 여기서 제외.
    // std::unique_ptr<nvinfer1::IExecutionContext> context_;
    // cudaStream_t stream_;
    Logger logger_;

    int inputW_, inputH_;
public:
    // 생성자에서 앤진 로드 및 컨텍스트 생성
    YoloTRT(const std::string& enginePath, int w, int h);
    ~YoloTRT();

    // 스레드별로 Context를 생성해서 반환하는 함수
    std::unique_ptr<nvinfer1::IExecutionContext> createContext();
    
    // 추론 실행 (입력 버퍼를 받아서 추론 후 결과를 반환)
    void infer(nvinfer1::IExecutionContext& context, GpuBuffer& inputBuf, GpuBuffer& outputBuf, cudaStream_t stream);

    void inferBatch(
        nvinfer1::IExecutionContext& context, 
        GpuBuffer& inputBatchBuf, 
        GpuBuffer& outputBatchBuf, 
        cudaStream_t stream, 
        int batchSize
    );

    // 스레드별로 Stream을 생성
    cudaStream_t createStream();
    void destroyStream(cudaStream_t stream);

    const char* getInputName() const { return "images"; }
    const char* getOutputName() const { return "output0"; }

    // cudaStream_t getStream() const { return stream_; }
};