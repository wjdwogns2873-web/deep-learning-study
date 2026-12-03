#include <iostream>
#include <memory>

struct Box {
    int value;
    Box() { std::cout << "Box 생성됨\n"; }
    ~Box() { std::cout << "Box 소멸됨\n"; }
};

int main() {
    std::cout << "--- main 시작 ---\n";
    {
        auto sp1 = std::make_shared<Box>();
        sp1->value = 42;

        std::cout << "현재 참조 횟수(sp1): " << sp1.use_count() << "\n";

        auto sp2 = sp1; // unique_ptr과 다르게 복사 가능

        std::cout << "현재 참조 횟수(sp1, sp2): " << sp1.use_count() << "\n";


        // sp2를 소멸시켜 보자 (스코프로)
        {
            auto sp3 = sp2;
            std::cout << "현재 참조 횟수(sp1, sp2, sp3): " << sp1.use_count() << "\n";
        } // sp3 소멸

        std::cout << "sp3 소멸 후 참조 횟수: " << sp1.use_count() << "\n";
    } // sp1, sp2 소멸
    std::cout << "--- main 끝 ---\n";
    return 0;
}