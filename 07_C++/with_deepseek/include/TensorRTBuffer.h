#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <queue>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <iostream>
#include "SpinLock.h"

struct GpuBuffer {
private:
    void* data;
    size_t sizeInBytes;
public:
    GpuBuffer(size_t size) : sizeInBytes(size) {
        cudaError_t err = cudaMalloc(&data, size);
        if (err != cudaSuccess) std::cerr << "cudaMalloc failed: " << cudaGetErrorString(err) << "\n";
    }

    ~GpuBuffer() { if (data) cudaFree(data); }

    void* getData() const { return data; }
    size_t getSizeInBytes() const { return sizeInBytes; }

    // 복사 금지
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
};

class BufferPool {
private:
    std::vector<std::unique_ptr<GpuBuffer>> storage_;
    std::queue<GpuBuffer*> available_;

    std::mutex mtx_;
    std::condition_variable cv_;
    // SpinLock spinLock_;

    size_t bufferSize_;
public:
    explicit BufferPool(size_t poolSize, size_t bufferSize);

    std::shared_ptr<GpuBuffer> acquire();
};