cmake_minimum_required(VERSION 3.14)
project(rtdetr_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # for VS Code IntelliSense

# Debug symbols by default so VS Code can step through.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Build the bundled ggml. Disable extras we don't need for the debug driver.
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)

# Shape-only smoke test with dummy weights.
add_executable(rtdetr_smoke src/main.cpp)
target_include_directories(rtdetr_smoke PRIVATE ${CMAKE_SOURCE_DIR}/ggml/include)
target_link_libraries(rtdetr_smoke PRIVATE ggml)

# Real detector: loads a GGUF, runs an image, writes an annotated image.
add_executable(rtdetr src/rtdetr.cpp)
target_include_directories(rtdetr PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/examples) # stb_image.h / stb_image_write.h
target_link_libraries(rtdetr PRIVATE ggml)

# OpenBLAS for the Winograd contraction (cblas_sgemm in ggml_extend.hpp).
find_package(PkgConfig)
if(PkgConfig_FOUND)
    pkg_check_modules(OPENBLAS openblas)
    if(OPENBLAS_FOUND)
        target_include_directories(rtdetr PRIVATE ${OPENBLAS_INCLUDE_DIRS})
        target_link_libraries(rtdetr PRIVATE ${OPENBLAS_LINK_LIBRARIES})
        target_compile_definitions(rtdetr PRIVATE WINO_HAVE_CBLAS=1)
    endif()
endif()
