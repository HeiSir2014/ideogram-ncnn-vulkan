cmake_policy(SET CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

cmake_minimum_required(VERSION 3.10)
project(ideogram-ncnn-vulkan)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE release CACHE STRING "Choose the type of build" FORCE)
endif()

set(IDEOGRAM_CORE_SOURCES
    ideogram_pipeline.cpp
    ideogram_ops.cpp
    ideogram_rope.cpp
    ideogram_scheduler.cpp
    flux2_vae.cpp
    bpe_tokenizer.cpp
    image_io.cpp
    quant_gemm.cpp
)

add_executable(ideogram-ncnn-vulkan main.cpp ${IDEOGRAM_CORE_SOURCES})
add_library(ideogram_c SHARED c_api.cpp ${IDEOGRAM_CORE_SOURCES})
target_compile_definitions(ideogram_c PRIVATE IDEOGRAM_C_API_EXPORTS)

include(${CMAKE_CURRENT_SOURCE_DIR}/deps_ncnn.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/deps_codec.cmake)

set(IDEOGRAM_LINK_LIBRARIES ncnn ${DEPS_CODEC_LIBRARIES})

target_link_libraries(ideogram-ncnn-vulkan ${IDEOGRAM_LINK_LIBRARIES})
target_include_directories(ideogram_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_INCLUDEDIR}")
target_link_directories(ideogram_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_LIBDIR}")
foreach(_dep deps-libjpeg-turbo deps-zlib-ng deps-libpng deps-libwebp)
    if(TARGET ${_dep})
        add_dependencies(ideogram_c ${_dep})
    endif()
endforeach()
target_link_libraries(ideogram_c ${IDEOGRAM_LINK_LIBRARIES})

include(GNUInstallDirs)
install(TARGETS ideogram-ncnn-vulkan ideogram_c RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
