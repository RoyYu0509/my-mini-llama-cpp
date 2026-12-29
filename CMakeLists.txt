cmake_minimum_required(VERSION 3.24)

project(my-mini-llama LANGUAGES CXX)

# ==== Compiler 基础设置: C++版本, 标准要求, 是否开启扩展 ====
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ==== Compiler OPTIONAL 设置: 是否开启 Warning, ASan 和 UBSan ====
option(MINI_LLAMA_ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
add_library(mini_llama_build_options INTERFACE) # mini_llama_build_options 是 INTERFACE Lib, 不会真的生成一个 lib.a, 而是用来传 compile options 的 (看下面有不同的 compile opt 组合)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # 开启所有 warning 的 option
    target_compile_options(mini_llama_build_options INTERFACE
        -Wall -Wextra -Wpedantic  
    )
    
    # 开启 Sanitizers 的 option
    if(MINI_LLAMA_ENABLE_SANITIZERS)  
        target_compile_options(mini_llama_build_options INTERFACE
            -fsanitize=address,undefined -fno-omit-frame-pointer  
        )
        target_link_options(mini_llama_build_options INTERFACE
            -fsanitize=address,undefined
        )
    endif()
endif()

include(FetchContent)

# ==== 第三方依赖 (nlohmann/json, 仅 PRIVATE 链接到 mini_llama_core) ====
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# ==== Gtest 相关的内容 ====
option(MINI_LLAMA_BUILD_TESTS "Build unit tests" ON)
if(MINI_LLAMA_BUILD_TESTS)
    enable_testing()
    # 1. 如果没配置自动配置
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
    # 2. 生成 GTest 的 testing executable
    add_executable(mini_llama_tests
        tests/test_smoke.cpp
        tests/test_tensor.cpp
        tests/test_ops.cpp
        tests/test_kv_cache.cpp
        tests/test_model_loader.cpp
    )
    target_link_libraries(mini_llama_tests PRIVATE mini_llama_core GTest::gtest_main)
    target_link_libraries(mini_llama_tests PRIVATE mini_llama_build_options) # (OPTIONAL 的) -Warning, -ASan 和 -UBSan 的 options
    # 3. 把生成的 GTest Instance 注册进 CTest 中
    include(GoogleTest)
    gtest_discover_tests(mini_llama_tests DISCOVERY_MODE PRE_TEST)
endif()

# ==== 打包核心业务代码 ====
add_library(mini_llama_core STATIC
    src/version.cpp
    src/buffer.cpp
    src/tensor.cpp
    src/ops.cpp
    src/kv_cache.cpp
    src/mlma_format.cpp
    src/model.cpp
) # mini_llama_core 是一个 STATIC Lib
target_include_directories(mini_llama_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include) # 告诉 preprocessor Header 在哪里
target_link_libraries(mini_llama_core PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(mini_llama_core PRIVATE mini_llama_build_options) # (OPTIONAL 的) -Warning, -ASan 和 -UBSan 的 options

# === 生成 llama.cpp 的可执行文件 ===
add_executable(my-mini-llama src/main.cpp)
target_link_libraries(my-mini-llama PRIVATE mini_llama_core) # link my-mini-llama 时, 连一个 mini_llama_core 就搞定了
target_link_libraries(my-mini-llama PRIVATE mini_llama_build_options) # (OPTIONAL 的) -Warning, -ASan 和 -UBSan 的 options

