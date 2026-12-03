#include <iostream>
#include <memory>
#include <vector>
#include <queue>

struct Bullet {
    int damage;
    Bullet() : damage(10) { std::cout << "총알 생성\n"; }
    ~Bullet() { std::cout << "총알 진짜 파괴됨 (delete)\n"; }
};

class BulletPool {
private:
    std::vector<std::unique_ptr<Bullet>> storage; 
    std::queue<Bullet*> available;
public:
    BulletPool(int size) {
        for (int i = 0; i < size; ++i) {
            auto bullet = std::make_unique<Bullet>();
            available.push(bullet.get()); // 큐에는 주소만 등록
            storage.push_back(std::move(bullet)); // 소유권은 storage로 넘김
        }
    }

    // 총알을 빌려주는 함수
    std::shared_ptr<Bullet> acquire() {
        Bullet* raw = available.front();
        available.pop();

        return std::shared_ptr<Bullet>(raw, [this](Bullet* b) {
            std::cout << "Pool에 총알 반납\n";
            available.push(b);
        });
    }
};

int main() {
    std::cout << "--- Pool 생성 (총알 2개) ---\n";
    BulletPool pool(2);

    std::cout << "\n--- 1번째 acquire ---\n";
    {
        auto b1 = pool.acquire();
        b1->damage = 100;
    } // b1 소멸 -> 커스텀 삭제자 호출 -> Pool에 반납

    std::cout << "\n--- 2번째 acquire ---\n";
    {
        auto b2 = pool.acquire(); // 반납된 총알을 재사용!
        std::cout << "b2 damage: " << b2->damage << "\n"; // 100이 나올까?
    }

    std::cout << "\n--- 2번째 acquire ---\n";
    {
        auto b3 = pool.acquire();
        std::cout << "b3 damage: " << b3->damage << "\n";
    }

    std::cout << "\n--- main 끝 ---\n";
    return 0;
}