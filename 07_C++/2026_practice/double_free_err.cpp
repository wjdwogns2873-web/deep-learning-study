#include <iostream>
#include <memory>

struct Box {
    ~Box() { std::cout << "Box 소멸\n"; }
};

int main() {
    std::cout << "---이중 소유권 실험---\n";
    {
        auto A = std::make_unique<Box>();
        Box* raw = A.get();

        auto B = std::shared_ptr<Box>(raw);
    }

    std::cout << "---끝---\n";
    return 0;
}