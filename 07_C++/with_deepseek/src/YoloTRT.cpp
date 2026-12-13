#include "YoloTRT.h"
#include <fstream>
#include <iostream>
#include <vector>

void Logger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << "\n";
}

YoloTRT::YoloTRT(const std::string& enginePath, int w, int h)
    : inputW_(w), inputH_(h)
{
    std::ifstream file(enginePath, std::ios::binary);
    if (!file.good()) throw std::runtime_error("엔진 파일을 열 수 없습니다: " + enginePath);

    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    std::vector<char> engineData(size);
    file.read(engineData.data(), size);
    file.close();

    // Runtime 생성 및 역직렬화
    // createInferRuntime: TRT 런타임을 만들어 달라는 뜻이다. 이게 있어야 엔진을 메모리에 올릴 수 있다.
    // deserializeCudaEngine: 파일에서 읽은 바이너리 데이터를 TRT 엔진 객체로 변환해 달라는 뜻이다.
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(engineData.data(), size));
    if (!engine_) throw std::runtime_error("엔진 로드 실패");

    // Context 생성
    // context_.reset(engine_->createExecutionContext());
    // if (!context_) {
    //     throw std::runtime_error("ExecutionContext 생성 실패");
    // }

    // CUDA Stream 생성
    // cudaStreamCreate(&stream_);

    std::cout << "TensorRT 엔진 로드 성공: " << enginePath << "\n";
}

YoloTRT::~YoloTRT() {}

std::unique_ptr<nvinfer1::IExecutionContext> YoloTRT::createContext() {
    return std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());
}

cudaStream_t YoloTRT::createStream() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    return stream;
}

void YoloTRT::destroyStream(cudaStream_t stream) {
    cudaStreamDestroy(stream);
}

void YoloTRT::infer(nvinfer1::IExecutionContext& context, GpuBuffer& inputBuf, GpuBuffer& outputBuf, cudaStream_t stream) {
    // TensorRT 엔진에 입력/출력 텐서 주소 연결
    context.setTensorAddress(getInputName(), inputBuf.getData());
    context.setTensorAddress(getOutputName(), outputBuf.getData());

    // 비동기 추론 실행
    bool success = context.enqueueV3(stream);
    if (!success) std::cerr << "추론 실패\n";

    // 스트림 동기화 (추론이 끝날 때까지 대기)
    cudaStreamSynchronize(stream);
}

void YoloTRT::inferBatch(
    nvinfer1::IExecutionContext& context, 
    GpuBuffer& inputBatchBuf, 
    GpuBuffer& outputBatchBuf, 
    cudaStream_t stream, 
    int batchSize
) {
    // context.setOptimizationProfileAsync(0, stream);

    // // 배치 크기를 Context에 설정
    // context.setInputShape(getInputName(), nvinfer1::Dims4{batchSize, 3, 640, 640});

    context.setTensorAddress(getInputName(), inputBatchBuf.getData());
    context.setTensorAddress(getOutputName(), outputBatchBuf.getData());

    bool success = context.enqueueV3(stream);
    if (!success) {
        std::cerr << "배치 추론 실패\n";
        std::cerr << "Error: " << cudaGetErrorString(cudaGetLastError()) << "\n";
    }
    cudaStreamSynchronize(stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error" << cudaGetErrorString(err) << "\n";
    }
}