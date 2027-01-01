cmake_minimum_required(VERSION 3.20)
project(luxtts_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ORT C++ 库（third_party/onnxruntime-linux-x64-<ver>，官方 release tarball）
set(ORT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime-linux-x64-1.32.0)
# piper-phonemize（k2-fsa，espeak-ng 音素化——与 Python 黄金输出同源代码库）
set(PIPER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/piper-phonemize)

# 核心库：流水线 + 前端（中文/英文）
add_library(luxtts_core STATIC pipeline.cpp frontend.cpp english.cpp)
target_include_directories(luxtts_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(luxtts_core PRIVATE ${ORT_DIR}/include)

# CLI：联调/试听
add_executable(luxtts-cli main.cpp)
target_link_libraries(luxtts-cli PRIVATE luxtts_core onnxruntime piper_phonemize_core)
target_link_directories(luxtts-cli PRIVATE ${ORT_DIR}/lib ${PIPER_DIR}/lib)
set_target_properties(luxtts-cli PROPERTIES
    BUILD_RPATH "${ORT_DIR}/lib;${PIPER_DIR}/lib"
    INSTALL_RPATH "${ORT_DIR}/lib;${PIPER_DIR}/lib")

# HTTP 服务：协议对齐 luxtts_server.py（极简 HTTP/1.1，无外部依赖）
add_executable(luxtts-server server.cpp)
target_link_libraries(luxtts-server PRIVATE luxtts_core onnxruntime piper_phonemize_core pthread)
target_link_directories(luxtts-server PRIVATE ${ORT_DIR}/lib ${PIPER_DIR}/lib)
# 自包含部署：$ORIGIN/../lib 优先（bin/ 与 lib/ 同级布局）；构建树本地测试用 LD_LIBRARY_PATH
set_target_properties(luxtts-server PROPERTIES
    INSTALL_RPATH "$ORIGIN/../lib"
    BUILD_WITH_INSTALL_RPATH ON)