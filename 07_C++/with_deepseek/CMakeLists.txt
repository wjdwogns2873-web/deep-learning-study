# CMake 최소 버전 및 프로젝트 이름 설정
cmake_minimum_required(VERSION 3.10)
project(MyCVProject LANGUAGES CXX CUDA)

# C++ 표준 설정 (C++17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# include 폴더를 절대 경로로 잡아줌
include_directories(${CMAKE_SOURCE_DIR}/include)

# 필수 라이브러리 찾기
find_package(OpenCV REQUIRED)

# 소스 파일 목록 (실행 파일에 포함할 파일들)

if(APPLE)
    message(STATUS "macOS detected. Skipping TensorRT and CUDA.")

    set(SOURCES
        src/main.cpp
        src/TensorRTBuffer.cpp
        src/Preprocessor.cpp
        # src/YoloTRT.cpp
        src/Postprocessor.cpp
    )

    add_executable(my_app ${SOURCES})
    target_link_libraries(my_app ${OpenCV_LIBS})
else()
    message(STATUS "Linux detected. Including TensorRT and CUDA.")

    enable_language(CUDA) # CUDA 언어 활성화

    find_package(CUDA REQUIRED)
    # find_package(TensorRT REQUIRED)

    # TensorRT 헤더와 라이브러리 경로 수동 지정 (코랩 기준)
    include_directories(/usr/include/x86_64-linux-gnu)
    link_directories(/usr/lib/x86_64-linux-gnu)

    # 헤더 파일 경로
    include_directories(${CUDA_INCLUDE_DIRS})

    set(SOURCES
        src/main.cpp
        src/TensorRTBuffer.cpp
        src/Preprocessor.cpp
        src/YoloTRT.cpp
        src/Postprocessor.cpp
        src/GpuPreprocessor_try1.cu
        src/GpuPreprocessor_try2.cu
        src/GpuPreprocessor_try3.cu
        src/GpuPreprocessor_try4.cu
        src/LetterboxKernel.cu
        src/GpuPreprocessorBatch.cu
    )

    add_executable(my_app ${SOURCES})

    # 라이브러리 링크 (컴파일할 때 -l 옵션 대신)
    target_link_libraries(my_app
        ${OpenCV_LIBS}
        ${CUDA_LIBRARIES}
        nvinfer # TensorRT 라이브러리
        pthread
    )
endif()