cmake_minimum_required(VERSION 3.18)
project(quant_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PYBIND11_FINDPYTHON ON)

set(EXTERN_PYBIND11 "${CMAKE_CURRENT_SOURCE_DIR}/../extern/pybind11")
if(EXISTS "${EXTERN_PYBIND11}/CMakeLists.txt")
    add_subdirectory("${EXTERN_PYBIND11}" "${CMAKE_CURRENT_BINARY_DIR}/pybind11_build")
else()
    find_package(pybind11 CONFIG REQUIRED)
endif()

pybind11_add_module(_quant_core MODULE
    C2Py/bindings.cpp
    PathSignatures/p_metric.cpp
    Filtering/KalmanFilter/kalman_core.cpp
    DataAnalysis/stats_core.cpp
)

target_include_directories(_quant_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

set_target_properties(_quant_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/C2Py"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/C2Py"
)

if(MINGW)
    set_target_properties(_quant_core PROPERTIES PREFIX "")
    target_compile_options(_quant_core PRIVATE -O3)
    target_link_options(_quant_core PRIVATE -static -static-libgcc -static-libstdc++)
elseif(MSVC)
    target_compile_options(_quant_core PRIVATE /O2)
else()
    target_compile_options(_quant_core PRIVATE -O3)
endif()
