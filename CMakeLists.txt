cmake_minimum_required(VERSION 3.16)
project(dedup-bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Executables are placed in the workspace directory build/ alongside the
# datasets, configs, and scripts, so the established workflow
# (cd build && ./dedup.exe script ...) keeps working. The CMake build tree
# itself lives in cmake-build/ at the repository root.
set(DEDUP_WORKSPACE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build)

# Place an executable directly in the workspace directory (build/) for every
# configuration. Multi-config generators (Visual Studio) append the config name
# to RUNTIME_OUTPUT_DIRECTORY, so each standard config is set explicitly; this
# keeps MSVC and Ninja builds landing in the same place.
function(dedup_workspace_output target)
    set_target_properties(${target} PROPERTIES
        OUTPUT_NAME ${target}
        SUFFIX .exe
        RUNTIME_OUTPUT_DIRECTORY ${DEDUP_WORKSPACE_DIR})
    foreach(config IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(${target} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_${config} ${DEDUP_WORKSPACE_DIR})
    endforeach()
endfunction()

# MSVC has no equivalents of GCC's -mavx2/-mavx512* flags, so pick /arch from
# CPU support at configure time (x86-64 only; ARM/IBM vector ISAs are handled
# by install.sh's native flags). Override with -DDEDUP_MSVC_ARCH=none|avx2|
# avx512; "auto" probes the CPU via CPUID.
set(DEDUP_MSVC_ARCH "auto" CACHE STRING "MSVC /arch level: auto, none, avx2, avx512")
set(DEDUP_MSVC_ARCH_FLAG "")
if(MSVC)
    if(DEDUP_MSVC_ARCH STREQUAL "avx2")
        set(DEDUP_MSVC_ARCH_FLAG "/arch:AVX2")
    elseif(DEDUP_MSVC_ARCH STREQUAL "avx512")
        set(DEDUP_MSVC_ARCH_FLAG "/arch:AVX512")
    elseif(DEDUP_MSVC_ARCH STREQUAL "auto"
           AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        include(CheckCXXSourceRuns)
        # CPUID.7.0:EBX (info[1]) bit 16 = AVX512F, bit 31 = AVX512BW,
        # bit 17 = AVX512VL
        check_cxx_source_runs("
#include <intrin.h>
int main() {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 1;
    __cpuidex(info, 7, 0);
    const int ebx = info[1];
    return (((ebx >> 16) & 1) && ((ebx >> 31) & 1) && ((ebx >> 17) & 1)) ? 0 : 1;
}" DEDUP_HAS_AVX512)
        # CPUID.7.0:EBX bit 5 = AVX2
        check_cxx_source_runs("
#include <intrin.h>
int main() {
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 1;
    __cpuidex(info, 7, 0);
    return ((info[1] >> 5) & 1) ? 0 : 1;
}" DEDUP_HAS_AVX2)
        if(DEDUP_HAS_AVX512)
            set(DEDUP_MSVC_ARCH_FLAG "/arch:AVX512")
        elseif(DEDUP_HAS_AVX2)
            set(DEDUP_MSVC_ARCH_FLAG "/arch:AVX2")
        endif()
        message(STATUS "MSVC /arch: ${DEDUP_MSVC_ARCH_FLAG} (auto-detected)")
    endif()
endif()

add_subdirectory(dedup)
add_subdirectory(measure-low-entropy)
# measure-variance was never part of the default `make all`; keep it out of
# the default build and build it on demand with
# `cmake --build cmake-build --target measure-variance`.
add_subdirectory(measure-variance EXCLUDE_FROM_ALL)