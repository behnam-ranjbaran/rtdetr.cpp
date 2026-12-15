# rtdetr.cpp

FP32 CPU inference for RT-DETRv2 in C++. The implementation loads FP32 weights in GGUF format and uses a custom Winograd convolution path with optional OpenBLAS acceleration.

## Repository guide

| Path | Purpose |
| --- | --- |
| [`src/rtdetr.cpp`](src/rtdetr.cpp) | Model loading and CPU inference |
| [`src/ggml_extend.hpp`](src/ggml_extend.hpp) | FP32 Winograd convolution |
| [`convert_rtdetrv2_to_gguf.py`](convert_rtdetrv2_to_gguf.py) | Exports PyTorch checkpoint tensors as FP32 GGUF |
| [`CMakeLists.txt`](CMakeLists.txt) | Builds the inference executable and smoke driver |

CMake expects a compatible GGML source checkout in `ggml/`. Provide that dependency separately before building. Model weights are obtained and converted separately.
