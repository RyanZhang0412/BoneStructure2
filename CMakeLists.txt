cmake_minimum_required(VERSION 3.15)
project(BoneStructure2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
    add_compile_options(/W3 /utf-8 /EHsc)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS -DNOMINMAX)
endif()

# ----------------------------------------------------------------------------
# Dependencies: OpenCV, ONNX Runtime, OpenNI2 (Astra+)
# ----------------------------------------------------------------------------

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio imgcodecs)

set(ONNXRUNTIME_DIR "${ONNXRUNTIME_DIR}" CACHE PATH "Path to ONNXRuntime root")
if(NOT ONNXRUNTIME_DIR)
    set(ONNXRUNTIME_DIR "F:/third_party/onnxruntime-win-x64-1.19.2"
        CACHE PATH "Path to ONNXRuntime root" FORCE)
endif()
set(ORT_INCLUDE_DIR "${ONNXRUNTIME_DIR}/include")
set(ORT_LIB_DIR     "${ONNXRUNTIME_DIR}/lib")
set(ORT_IMPORT_LIB onnxruntime)

set(BS2_OPENNI2_DIR "${BS2_OPENNI2_DIR}" CACHE PATH "Path to Orbbec OpenNI2 sdk (Win64-Release/sdk)")
if(NOT BS2_OPENNI2_DIR OR NOT EXISTS "${BS2_OPENNI2_DIR}/Include/OpenNI.h")
    set(_oni_guess
        "F:/Orbbec/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk"
        "F:/Orbbec/OpenNI2/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk")
    foreach(_g IN LISTS _oni_guess)
        if(EXISTS "${_g}/Include/OpenNI.h")
            set(BS2_OPENNI2_DIR "${_g}" CACHE PATH "Path to Orbbec OpenNI2 sdk" FORCE)
            break()
        endif()
    endforeach()
endif()

if(NOT BS2_OPENNI2_DIR OR NOT EXISTS "${BS2_OPENNI2_DIR}/Include/OpenNI.h"
   OR NOT EXISTS "${BS2_OPENNI2_DIR}/libs/OpenNI2.lib")
    message(FATAL_ERROR
        "OpenNI2 SDK required for Astra+. Set -DBS2_OPENNI2_DIR=.../Win64-Release/sdk")
endif()
message(STATUS "OpenNI2: ${BS2_OPENNI2_DIR}")

add_executable(BoneStructure2
    src/main.cpp
    src/DepthCameraFactory.cpp
    src/DepthCameraAstra.cpp
    src/PoseEstimator.cpp
    src/BoneMeasurement.cpp
    src/PoseRecorder.cpp
)

target_include_directories(BoneStructure2 PRIVATE
    src
    ${ORT_INCLUDE_DIR}
    "${BS2_OPENNI2_DIR}/Include"
)

target_compile_definitions(BoneStructure2 PRIVATE BS2_HAS_OPENNI2=1)

target_link_libraries(BoneStructure2 PRIVATE
    ${OpenCV_LIBS}
    ${ORT_LIB_DIR}/${ORT_IMPORT_LIB}.lib
    "${BS2_OPENNI2_DIR}/libs/OpenNI2.lib"
)

# Runtime DLLs next to the executable.
set(RUNTIME_DLLS "${ORT_LIB_DIR}/onnxruntime.dll")
if(OpenCV_SHARED_LIB_DIRS)
    file(GLOB OPENCV_DLLS "${OpenCV_SHARED_LIB_DIRS}/opencv_world*.dll")
endif()
if(NOT OPENCV_DLLS AND EXISTS "${OpenCV_DIR}/x64/vc16/bin")
    file(GLOB OPENCV_DLLS "${OpenCV_DIR}/x64/vc16/bin/opencv_world*.dll")
endif()
list(FILTER OPENCV_DLLS EXCLUDE REGEX "opencv_world.*d\\.dll$")
list(APPEND RUNTIME_DLLS ${OPENCV_DLLS})

add_custom_command(TARGET BoneStructure2 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${RUNTIME_DLLS}
        $<TARGET_FILE_DIR:BoneStructure2>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${BS2_OPENNI2_DIR}/libs/OpenNI2.dll"
        "${BS2_OPENNI2_DIR}/libs/OpenNI.ini"
        $<TARGET_FILE_DIR:BoneStructure2>
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${BS2_OPENNI2_DIR}/libs/OpenNI2"
        "$<TARGET_FILE_DIR:BoneStructure2>/OpenNI2"
)
