#include <iostream>

int main() {
    std::cout << "--- Compiler Check ---" << std::endl;

    #if defined(__clang__)
        std::cout << "Compiler: Clang" << std::endl;
        std::cout << "Version: " << __clang_major__ << "." << __clang_minor__ << std::endl;
    #elif defined(__GNUC__) || defined(__GNUG__)
        std::cout << "Compiler: GCC" << std::endl;
        std::cout << "Version: " << __GNUC__ << "." << __GNUC_MINOR__ << std::endl;
    #elif defined(_MSC_VER)
        std::cout << "Compiler: MSVC" << std::endl;
        std::cout << "Version: " << _MSC_VER << std::endl;
    #else
        std::cout << "Compiler: Unknown" << std::endl;
        return 1;
    #endif

    std::cout << "----------------------" << std::endl;
    return 0;
}