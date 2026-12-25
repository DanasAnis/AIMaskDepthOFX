cmake_minimum_required(VERSION 3.16)
project(AIMaskDepthOFX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_TESTS "Build standalone ONNX/OFX test executable" ON)

# Only link core/imgproc OpenCV modules (never videoio/highgui, avoiding FFmpeg/Qt ABI clashes with Lightworks).
# libEGL.so.1, libGL.so.1, and libonnxruntime.so are loaded dynamically via dlopen() -> zero extra DT_NEEDED!
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(Threads REQUIRED)

set(OFX_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openfx/include")

add_library(AIMaskDepth MODULE
    src/OrtEngine.cpp
    src/MatteProcessor.cpp
    src/AimaskGL.cpp
    src/AIMaskDepthOFX.cpp
)

target_include_directories(AIMaskDepth PRIVATE
    "${OFX_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(AIMaskDepth PRIVATE
    ${OpenCV_LIBS}
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(AIMaskDepth PRIVATE
    -O3
    -fvisibility=hidden
    -Wall
    -Wextra
    -Wno-unused-parameter
)

set_target_properties(AIMaskDepth PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(OFX_ARCH_DIR "Linux-x86-64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(OFX_ARCH_DIR "Linux-arm-64")
else()
    set(OFX_ARCH_DIR "Linux-${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(OFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/AIMaskDepth.ofx.bundle")

set_target_properties(AIMaskDepth PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_ARCH_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_ARCH_DIR}"
)

if(BUILD_TESTS)
    add_executable(test_ai_mask_depth
        src/OrtEngine.cpp
        src/MatteProcessor.cpp
        src/AimaskGL.cpp
        tests/test_ai_mask_depth.cpp
    )
    target_include_directories(test_ai_mask_depth PRIVATE
        "${OFX_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(test_ai_mask_depth PRIVATE
        ${OpenCV_LIBS}
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_ai_mask_depth PRIVATE
        -O2
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
endif()
