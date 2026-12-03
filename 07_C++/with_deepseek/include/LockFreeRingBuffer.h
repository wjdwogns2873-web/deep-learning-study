#pragma once
#include <atomic>
#include <vector>
#include <cstddef>

template <typename T, size_t Capacity>
class LockFreeRingBuffer {
private:
    std::vector<T> buffer_;
    std::atomic<size_t> head_; // 생상자가 쓰는 위치 (쓰기 인덱스)
    std::atomic<size_t> tail_; // 소비자가 읽는 위치 (읽기 인덱스)
public:
    LockFreeRingBuffer() : buffer_(Capacity), head_(0), tail_(0) {}

    bool push(const T& item) {
        size_t h = head_.load(std::memory_order_relaxed);
        size_t next_h = (h + 1) % Capacity;

        if (next_h == tail_.load(std::memory_order_acquire)) return false;

        buffer_[h] = item;

        head_.store(next_h, std::memory_order_release);
        return true;
    }

    bool pop(T& item) {
        size_t t = tail_.load(std::memory_order_relaxed);

        if (t == head_.load(std::memory_order_acquire)) return false; // 비어 있음

        item = buffer_[t];
        size_t next_t = (t + 1) % Capacity;
        tail_.store(next_t, std::memory_order_release);
        return true;
    }
};