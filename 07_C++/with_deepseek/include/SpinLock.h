#pragma once
#include <atomic>

class SpinLock {
private:
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
public:
    void lock() {
        // test_and_set은 flag를 true로 바꾸고, 이전 값을 반환한다.
        // 만약 이전 값이 true(이미 누군가 잡고 있음)라면, false가 될 때까지 무한 루프
        while (flag.test_and_set(std::memory_order_acquire)) {
            // CPU를 양보하지 않고 계속 시도
        }
    }

    void unlock() {
        // 락을 해제하고, 다른 스레드에게 "이제 들어와도 돼"라고 알림
        flag.clear(std::memory_order_release);
    }
};