#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <chrono>

std::queue<int> q;
std::mutex mtx;
std::condition_variable cv;

void producer() {
    for (int i = 0; i < 5; ++i) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            q.push(i);
            std::cout << "생산: " << i << "\n";
        }
        cv.notify_one(); // 소비자에게 데이터가 들어왔다는 신호 보냄
        // std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void consumer() {
    for (int i = 0; i < 5; ++i) {
        // wait를 위해 unique_lock 사용.
        // wait 함수는 내부적으로 락을 풀었다가 다시 잡아야 해서 lock_guard 대신 unique_lock 사용
        std::unique_lock<std::mutex> lock(mtx);

        // 큐가 비어있으면 false -> 락 풀고 대기
        // 생산자가 notify_one()을 호출하면, 다시 락을 잡고 q.empty() 검사
        // 큐에 데이터가 있으면 true -> 아래 코드로 진행
        cv.wait(lock, [] { return !q.empty(); });

        int val = q.front();
        q.pop();
        std::cout << "소비: " << val << "\n";
    }
}

int main() {
    std::thread t1(producer);
    std::thread t2(consumer);

    t1.join();
    t2.join();

    return 0;
}