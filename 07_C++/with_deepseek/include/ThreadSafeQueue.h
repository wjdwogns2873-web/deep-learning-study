#pragma once
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

template <typename T>
class ThreadSafeQueue {
private:
    std::queue<T> queue_;
    std::mutex mtx_;
    std::condition_variable cv_;
    size_t maxSize_;
    bool isFinished_ = false;
public:
    explicit ThreadSafeQueue(size_t maxSize) : maxSize_(maxSize) {}

    // 생산자(producer): 큐에 넣기 (꽉 차있으면 대기)
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return queue_.size() < maxSize_ || isFinished_; });
        if (isFinished_) return false;

        queue_.push(std::move(item));
        cv_.notify_one(); // 소비자 한 명 깨우기
        return true;
    }

    // 소비자(consumer): 꺼내기 (비어있으면 대기)
    bool pop(T& item) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !queue_.empty() || isFinished_; });

        if (queue_.empty() && isFinished_) return false;

        item = std::move(queue_.front());
        queue_.pop();
        cv_.notify_one(); // 생산자 한 명 깨우기
        return true;
    }

    void setFinished() {
        std::lock_guard<std::mutex> lock(mtx_);
        isFinished_ = true;
        cv_.notify_all();
    }
};