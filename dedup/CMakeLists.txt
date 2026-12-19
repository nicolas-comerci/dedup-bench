# Main dedup benchmark executable.

file(GLOB DEDUP_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/chunking/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hashing/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/config/*.cpp)

add_executable(dedup ${DEDUP_SOURCES})

target_include_directories(dedup PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/chunking
    ${CMAKE_CURRENT_SOURCE_DIR}/include/hashing
    ${CMAKE_CURRENT_SOURCE_DIR}/include/config)

# OpenSSL provides the MD5/SHA hashing backends.
find_package(OpenSSL REQUIRED)
target_link_libraries(dedup PRIVATE OpenSSL::Crypto)

# xxHash (XXHASH128 hashing). There is no CMake find module for it, so locate
# the header and library manually (works on Ubuntu and MSYS2 UCRT64).
find_path(XXHASH_INCLUDE_DIR xxhash.h REQUIRED)
find_library(XXHASH_LIBRARY NAMES xxhash REQUIRED)
target_include_directories(dedup PRIVATE ${XXHASH_INCLUDE_DIR})
target_link_libraries(dedup PRIVATE ${XXHASH_LIBRARY})

# liblzma for in-memory .xz dataset decompression. No CMake find module;
# locate manually like xxhash above.
find_path(LZMA_INCLUDE_DIR lzma.h REQUIRED)
find_library(LZMA_LIBRARY NAMES lzma liblzma REQUIRED)
target_include_directories(dedup PRIVATE ${LZMA_INCLUDE_DIR})
target_link_libraries(dedup PRIVATE ${LZMA_LIBRARY})

# Flags mirror the old Makefile: -std=c++17 (set globally), warnings,
# optimization, NDEBUG, debug info, and native tuning. MSVC gets its own
# equivalents (/W3 /Zi + /O2 and NDEBUG outside Debug); GCC-only flags would
# be silently ignored by cl.exe, leaving an unoptimized binary.
if(MSVC)
    target_compile_options(dedup PRIVATE /W3 ${DEDUP_MSVC_ARCH_FLAG})
    target_compile_options(dedup PRIVATE $<$<NOT:$<CONFIG:Debug>>:/O2>)
    target_compile_options(dedup PRIVATE $<$<CONFIG:Debug>:/Zi>)
    target_compile_definitions(dedup PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
else()
    target_compile_options(dedup PRIVATE
        -Wall -Wextra -Wno-format -Wno-implicit-fallthrough
        -O3 -DNDEBUG -g)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(dedup PRIVATE -mtune=native)
    endif()
endif()

# Keep the historical ".exe" name on every platform; the scripts and docs
# invoke ./dedup.exe.
dedup_workspace_output(dedup)

# Copy the reusable supporting tools into the workspace on every build (the
# old top-level Makefile did this with cp).
add_custom_command(TARGET dedup POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/../supporting_tools/gen_config_files.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/../supporting_tools/wrapper.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/../supporting_tools/archive_extract.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/../supporting_tools/archive_ctl_path.cfg
        ${DEDUP_WORKSPACE_DIR})