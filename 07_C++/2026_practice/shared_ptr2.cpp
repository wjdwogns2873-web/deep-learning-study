#include <iostream>
#include <memory>

struct B;

struct A {
    std::shared_ptr<B> b_ptr;
    ~A() { std::cout << "A 소멸\n"; }
};

struct B {
    std::weak_ptr<A> a_ptr;
    ~B() { std::cout << "B 소멸\n"; }
};

int main() {
    {
        auto a = std::make_shared<A>();
        auto b = std::make_shared<B>();

        a->b_ptr = b;
        b->a_ptr = a;

        std::cout << "a count: " << a.use_count() << "\n";
        std::cout << "b count: " << b.use_count() << "\n";
    }
    std::cout << "--- main 끝 ---\n";
    return 0;
}