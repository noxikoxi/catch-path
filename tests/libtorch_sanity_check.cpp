#include <torch/torch.h>
#include <iostream>

int main() {
    std::cout << "--- LibTorch Sanity Check ---" << std::endl;

    torch::Tensor tensor = torch::ones({3, 3});
    std::cout << "CPU Tensor:\n" << tensor << std::endl;

    if (torch::cuda::is_available()) {
        std::cout << "CUDA is available! Found GPU: " 
                  << torch::cuda::device_count() << " device(s)." << std::endl;

        torch::Tensor cuda_tensor = tensor.to(torch::kCUDA);
        std::cout << "GPU Tensor created successfully on: " 
                  << cuda_tensor.device() << std::endl;
    } else {
        std::cout << "CUDA is NOT available. Check your drivers/LibTorch version." << std::endl;
    }

    std::cout << "-----------------------------" << std::endl;
    return 0;
}