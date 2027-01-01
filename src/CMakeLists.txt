cmake_minimum_required(VERSION 3.20)
project(luxtts_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Third-party build dependencies — populate with scripts/fetch_third_party.sh,
# or point ORT_DIR / PIPER_DIR elsewhere via -D.
#   ORT:   official ONNX Runtime C++ release (onnxruntime-linux-x64-<ver>)
#   piper: piper-phonemize C API build (lib/ include/ espeak-ng-data/)
set(ORT_VERSION "1.32.0" CACHE STRING "ONNX Runtime release version")
set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime-linux-x64-${ORT_VERSION}"
    CACHE PATH "ONNX Runtime C++ directory (unpacked official release)")
set(PIPER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/piper-phonemize"
    CACHE PATH "piper-phonemize directory (lib/ include/ espeak-ng-data/)")
if(NOT EXISTS "${ORT_DIR}/lib/libonnxruntime.so")
    message(FATAL_ERROR
        "ONNX Runtime not found at ${ORT_DIR}.\n"
        "Run scripts/fetch_third_party.sh first, or configure -DORT_DIR=<path>.")
endif()
if(NOT EXISTS "${PIPER_DIR}/lib/libpiper_phonemize_core.so")
    message(FATAL_ERROR
        "piper-phonemize not found at ${PIPER_DIR}.\n"
        "Run scripts/fetch_third_party.sh first, or configure -DPIPER_DIR=<path>.")
endif()

# Core library: pipeline + frontend (Chinese/English)
add_library(luxtts_core STATIC pipeline.cpp frontend.cpp english.cpp)
target_include_directories(luxtts_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(luxtts_core PRIVATE ${ORT_DIR}/include)

# CLI: synthesis + frontend parity/debug modes
add_executable(luxtts-cli main.cpp)
target_link_libraries(luxtts-cli PRIVATE luxtts_core onnxruntime piper_phonemize_core)
target_link_directories(luxtts-cli PRIVATE ${ORT_DIR}/lib ${PIPER_DIR}/lib)
# In-tree runs resolve libs from third_party/; installed binaries use bin/../lib.
set_target_properties(luxtts-cli PROPERTIES
    BUILD_RPATH "${ORT_DIR}/lib;${PIPER_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib")

# HTTP server: protocol-compatible with the reference LuxTTS Python service
add_executable(luxtts-server server.cpp)
target_link_libraries(luxtts-server PRIVATE luxtts_core onnxruntime piper_phonemize_core pthread)
target_link_directories(luxtts-server PRIVATE ${ORT_DIR}/lib ${PIPER_DIR}/lib)
# Self-contained deployment: $ORIGIN/../lib takes precedence (bin/ and lib/ side
# by side); in-tree runs additionally resolve from third_party/.
set_target_properties(luxtts-server PROPERTIES
    BUILD_RPATH "${ORT_DIR}/lib;${PIPER_DIR}/lib;$ORIGIN/../lib"
    INSTALL_RPATH "$ORIGIN/../lib")

# Install layout: <prefix>/bin/{luxtts-cli,luxtts-server} + <prefix>/lib/*.so
# (runtime prefix vars are escaped so `cmake --install --prefix` overrides work)
install(TARGETS luxtts-cli luxtts-server RUNTIME DESTINATION bin)
install(CODE "
    set(_libdir \$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib)
    file(INSTALL ${ORT_DIR}/lib/libonnxruntime.so.${ORT_VERSION} DESTINATION \${_libdir})
    if(NOT EXISTS \${_libdir}/libonnxruntime.so.1)
        file(CREATE_LINK libonnxruntime.so.${ORT_VERSION}
             \${_libdir}/libonnxruntime.so.1 SYMBOLIC)
    endif()
    if(NOT EXISTS \${_libdir}/libonnxruntime.so)
        file(CREATE_LINK libonnxruntime.so.1
             \${_libdir}/libonnxruntime.so SYMBOLIC)
    endif()
    file(INSTALL ${PIPER_DIR}/lib/libpiper_phonemize_core.so DESTINATION \${_libdir})
")