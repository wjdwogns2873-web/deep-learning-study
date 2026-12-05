#pragma once
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>

class PinnedBuffer {
private:
    void* data_;
    size_t size_;
public:
    PinnedBuffer(size_t size) : size_(size) {
        cudaError_t err = cudaHostAlloc(&data_, size, cudaHostAllocDefault);
        if (err != cudaSuccess) throw std::runtime_error("Pinned 메모리 할당 실패");
    }

    ~PinnedBuffer() {
        if (data_) cudaFreeHost(data_);
    }

    void* get() const { return data_; }
    size_t size() const { return size_; }

    // 복사 금지
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};