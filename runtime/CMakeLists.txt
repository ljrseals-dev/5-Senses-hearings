cmake_minimum_required(VERSION 3.20)
project(senses_hearing_minicpm_o LANGUAGES C CXX)

if(NOT DEFINED LLAMA_OMNI_SOURCE_DIR OR NOT EXISTS "${LLAMA_OMNI_SOURCE_DIR}/tools/omni/omni.h")
    message(FATAL_ERROR "LLAMA_OMNI_SOURCE_DIR must point to the pinned llama.cpp-omni checkout")
endif()

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(ENABLE_COREML OFF CACHE BOOL "" FORCE)
set(ENABLE_TRT_VOCODER OFF CACHE BOOL "" FORCE)
set(ENABLE_TRT_VISION OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_OMNI_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/upstream")

# The pinned upstream revision contains a redundant explicit instantiation in
# src/llama-model-loader.cpp. GCC diagnoses it as an error and explicitly
# suggests -fpermissive. Scope the compatibility flag to that one translation
# unit; do not relax warnings/errors for the rest of the runtime or wrapper.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_source_files_properties(
        "${LLAMA_OMNI_SOURCE_DIR}/src/llama-model-loader.cpp"
        PROPERTIES COMPILE_OPTIONS "-fpermissive"
    )
endif()

find_package(Threads REQUIRED)
add_executable(senses-hearing-omni-cli omni_text_cli.cpp)
target_include_directories(senses-hearing-omni-cli PRIVATE
    "${LLAMA_OMNI_SOURCE_DIR}/tools/omni"
    "${LLAMA_OMNI_SOURCE_DIR}/common"
    "${LLAMA_OMNI_SOURCE_DIR}/include"
    "${LLAMA_OMNI_SOURCE_DIR}/ggml/include"
    "${LLAMA_OMNI_SOURCE_DIR}/vendor"
)
target_link_libraries(senses-hearing-omni-cli PRIVATE omni llama-common Threads::Threads)
target_compile_features(senses-hearing-omni-cli PRIVATE cxx_std_17)
set_target_properties(senses-hearing-omni-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
