#include <iostream>
#include "mini_llama/version.hpp"

int main() {
    std::cout << "mini_llama version: " << mini_llama::version() << std::endl;
    return 0;
}
