#include "TensorRTBuffer.h"
#include <thread>

BufferPool::BufferPool(size_t poolSize, size_t bufferSize)
    : bufferSize_(bufferSize) 
{
    storage_.reserve(poolSize);
    for (int i = 0; i < poolSize; ++i) {
        auto ptr = std::make_unique<GpuBuffer>(bufferSize_);
        available_.push(ptr.get());
        storage_.push_back(std::move(ptr));
    }
}

std::shared_ptr<GpuBuffer> BufferPool::acquire() {
    GpuBuffer* rawPtr = nullptr;
    // Mutex
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !available_.empty(); });
        rawPtr = available_.front();
        available_.pop();
    }

    return std::shared_ptr<GpuBuffer>(rawPtr, [this](GpuBuffer* ptr) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            available_.push(ptr);
        }
        cv_.notify_one();
    });

    // SpinLock
    // while (true) {
    //     spinLock_.lock();
    //     if (!available_.empty()) {
    //         rawPtr = available_.front();
    //         available_.pop();
    //         spinLock_.unlock();
    //         break; // 버퍼를 찾았으면 루프 탈출
    //     }
    //     spinLock_.unlock();

    //     // 버퍼가 없으면 CPU를 다른 스레드에게 양보
    //     std::this_thread::yield();
    // }

    // return std::shared_ptr<GpuBuffer>(rawPtr, [this](GpuBuffer* ptr) {
    //     spinLock_.lock();
    //     available_.push(ptr);
    //     spinLock_.unlock();
    // });
}