#include <iostream>
#include <vector>
#include <queue>
#include <memory>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>

std::atomic<size_t> g_allocCount = 0; // new가 호출된 총 횟수
std::atomic<size_t> g_currentBytes = 0; // 현재 사용 중인 힙 메모리 크기
std::atomic<size_t> g_peakBytes = 0; // 실행 중 찍었던 최대 힙 메모리

// size_t g_allocCount = 0;
// size_t g_currentBytes = 0;
// size_t g_peakBytes = 0;

void* operator new(size_t size) {
    g_allocCount++;
    g_currentBytes += size;

    size_t current = g_currentBytes.load();
    size_t peak = g_peakBytes.load();

    // size_t current = g_currentBytes;
    // size_t peak = g_peakBytes;

    if (current > peak) {
        // g_peakBytes = g_currentBytes;
        g_peakBytes.store(g_currentBytes.load());
    }
    void* ptr = std::malloc(size);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void* operator new[](size_t size) {
    g_allocCount++;
    g_currentBytes += size;

    size_t current = g_currentBytes.load();
    size_t peak = g_peakBytes.load();

    // size_t current = g_currentBytes;
    // size_t peak = g_peakBytes;

    if (current > peak) {
        // g_peakBytes = g_currentBytes;
        g_peakBytes.store(g_currentBytes.load());
    }
    void* ptr = std::malloc(size);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, size_t size) noexcept {
    g_currentBytes -= size;
    std::free(ptr);
}

void operator delete[](void* ptr, size_t size) noexcept {
    g_currentBytes -= size;
    std::free(ptr);
}

void resetMemoryStats() {
    g_allocCount = 0;
    g_currentBytes = 0;
    g_peakBytes = 0;
}

// 데이터 모델: 1장당 약 4.91MB(3 * 640 * 640 * 4 bytes) 크기의 가짜 이미지 패킷
struct ImageBuffer {
    static constexpr size_t kElements = 3 * 640 * 640;
    float* data; // 실제 거대 배열 포인터

    ImageBuffer() {
        data = new float[kElements]; // 생성될 때마다 4.91mb 힙 할당 발생
    }

    ~ImageBuffer() {
        delete[] data;
    }

    // 거대한 4.91mb 메모리가 실수로 복사되는 것을 방지
    ImageBuffer(const ImageBuffer&) = delete;
    ImageBuffer& operator=(const ImageBuffer&) = delete;
};

class SimpleObjectPool {
private:
    std::vector<std::unique_ptr<ImageBuffer>> storage_; // 실제 객체들의 소유권 보관소
    std::queue<ImageBuffer*> available_; // 현재 빌려줄 수 있는 객체 목록
    std::mutex mtx_;
    std::mutex log_mtx_;
    std::condition_variable cv_;
public:
    // 생성자: 프로그램 시작시 poolSize만큼 미리 한 번만 할당해 둡니다.
    explicit SimpleObjectPool(size_t poolSize) {
        storage_.reserve(poolSize);
        for (size_t i = 0; i < poolSize; ++i) {
            auto buf = std::make_unique<ImageBuffer>();
            available_.push(buf.get()); // raw 포인터만 큐에 등록
            storage_.push_back(std::move(buf)); // 소유권은 storage_로 이동
        }
    }

    // 객체를 빌려주는 함수
    std::shared_ptr<ImageBuffer> acquire() {
        ImageBuffer* rawPtr;
        {
            std::unique_lock<std::mutex> lock(mtx_);
            // std::scoped_lock lock(mtx_, log_mtx_);

            // if (available_.empty()) {
            //     std::cout << "nullptr\n";
            //     return nullptr;
            // }
            cv_.wait(lock, [this] { return !available_.empty(); });


            rawPtr = available_.front();
            available_.pop();
        } // shared_ptr 생성은 락 없이.

        // 로그를 찍을 때만 log_mtx_를 잡음
        {
            std::lock_guard<std::mutex> logLock(log_mtx_);
            // std::cout << "[Acquire] obj: " << rawPtr << "\n";
        }

        // 이 shared_ptr을 쓰는 곳이 모두 사라져 참조 카운트가 0이 되면, 
        // delete를 호출하는 대신 이 람다 함수가 실행되어 다시 available_ 큐에 반납됩니다.
        auto sp = std::shared_ptr<ImageBuffer>(rawPtr, [this](ImageBuffer* returnedPtr) {
            {
                // 반납할 때도 락을 걸어야 한다. 다른 스레드가 동시에 push할 수 있으니까.
                std::lock_guard<std::mutex> returnLock(mtx_);
                available_.push(returnedPtr);
            }
            cv_.notify_one();

            // 반납 로그
            {
                std::lock_guard<std::mutex> logLock(log_mtx_);
                // std::cout << "[Return] obj: " << returnedPtr << "\n";
            }
        });

        return sp; // 이때 temp가 소멸되면서 커스텀 삭제자 호출 -> mtx_를 또 잡으려다 데드락 발생
    }
};

template <typename T>
void doNotOptimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

void acquire_and_1000_test(SimpleObjectPool& pool) {
    // resetMemoryStats();
    for (int i = 0; i < 10000; ++i) {
        auto frame = pool.acquire();

        if (frame) {
            std::memset(frame->data, 0, ImageBuffer::kElements * sizeof(float));
            // std::memset(frame->data, 0, 4);
        }
    }
}

int main() {
    resetMemoryStats();
    SimpleObjectPool pool(4);

    auto start = std::chrono::high_resolution_clock::now();
    std::thread threadA(acquire_and_1000_test, std::ref(pool));
    // auto endA = std::chrono::high_resolution_clock::now();
    // double msA = std::chrono::duration<double, std::milli>(endA - startA).count();

    // std::cout << "실험 A 할당 횟수: " << g_allocCount << "회\n";
    // std::cout << "실험 A Peak memory: " << g_peakBytes / (1024.0 * 1024.0) << "MB\n";
    // std::cout << "총 소요 시간: " << msA << "ms\n";

    // auto startB = std::chrono::high_resolution_clock::now();
    std::thread threadB(acquire_and_1000_test, std::ref(pool));
    std::thread threadC(acquire_and_1000_test, std::ref(pool));
    std::thread threadD(acquire_and_1000_test, std::ref(pool));
    std::thread threadE(acquire_and_1000_test, std::ref(pool));
    // auto endB = std::chrono::high_resolution_clock::now();
    // double msB = std::chrono::duration<double, std::milli>(endB - startB).count();

    // std::cout << "실험 B 할당 횟수: " << g_allocCount << "회\n";
    // std::cout << "실험 B Peak memory: " << g_peakBytes / (1024.0 * 1024.0) << "MB\n";
    // std::cout << "총 소요 시간: " << msB << "ms\n";

    threadA.join();
    threadB.join();
    threadC.join();
    threadD.join();
    threadE.join();


    std::cout << "실험 끝 할당 횟수: " << g_allocCount << "회\n";

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "총 소요 시간: " << ms << "ms\n";

    return 0;
}