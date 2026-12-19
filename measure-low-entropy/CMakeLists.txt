# Standalone low-entropy analysis tool.

file(GLOB MEASURE_LOW_ENTROPY_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

add_executable(measure-low-entropy ${MEASURE_LOW_ENTROPY_SOURCES})

# Flags mirror the old Makefile (note: no -O3, as before). MSVC gets its
# own equivalents; GCC-only flags would be silently ignored by cl.exe.
if(MSVC)
    target_compile_options(measure-low-entropy PRIVATE /W3 /Zi)
else()
    target_compile_options(measure-low-entropy PRIVATE
        -Wall -Wextra -Wno-format -g)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(measure-low-entropy PRIVATE -mtune=native)
    endif()
endif()

dedup_workspace_output(measure-low-entropy)