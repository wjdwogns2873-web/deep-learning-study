#include <iostream>
#include <random>

class NumberGenerator {
private:
    int target;
public:
    NumberGenerator() {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dist(1, 100);
        target = dist(gen);
    }

    int getTarget() const { return target; }
};

class Player {
private:
    int tries;
public:
    Player() : tries(0) {}

    int inputGuess() {
        int guess;
        std::cout << "입력: ";
        std::cin >> guess;
        tries++;
        return guess;
    }

    int getTries() const { return tries; }
};

class Game {
private:
    NumberGenerator gen;
    Player player;
public:
    void run() {
        std::cout << "1~100 사이의 숫자를 맞혀보세요!\n";
        int target = gen.getTarget();

        while (true) {
            int guess = player.inputGuess();

            if (guess == target) {
                std::cout << "정답! 시도 횟수: " << player.getTries() << "\n";
                break;
            } else if (guess < target) {
                std::cout << "Up!\n";
            } else {
                std::cout << "Down!\n";
            }
        }
    }
};

int main() {
    Game game;
    game.run();
}


// int main2() {
//     std::random_device rd;
//     std::mt19937 gen(rd());
//     std::uniform_int_distribution<> dist(1, 100);
//     int target = dist(gen);

//     int guess;
//     int tries = 0;

//      std::cout << "1~100 사이의 숫자를 맞혀보세요!\n";

//      while (true) {
//         std::cout << "입력: ";
//         std::cin >> guess;
//         tries++;

//         if (guess == target) {
//             std::cout << "정답. 시도 횟수: " << tries << "\n";
//             break;
//         } else if (guess < target) {
//             std::cout << "Up!\n";
//         } else {
//             std::cout << "Down!\n";
//         }
//      }

//      return 0;
// }