#!/usr/bin/env bash

set -e

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$repo_dir"

is_windows=false
case "$(uname -s)" in
    MINGW*|MSYS*) is_windows=true ;;
esac

echo
echo "Installing dependencies...."
echo

if $is_windows; then
    if [[ ${MSYSTEM:-} != UCRT64 ]]; then
        echo "Error: Windows builds must be run from the MSYS2 UCRT64 terminal." >&2
        echo "Do not use Git Bash or the plain MSYS terminal; launch 'MSYS2 UCRT64' and rerun ./install.sh." >&2
        exit 1
    fi

    if ! command -v pacman >/dev/null 2>&1; then
        echo "Error: pacman was not found. Install MSYS2 and run this script from its UCRT64 terminal." >&2
        exit 1
    fi

    pacman -S --needed \
        make \
        mingw-w64-ucrt-x86_64-cmake \
        mingw-w64-ucrt-x86_64-gcc \
        mingw-w64-ucrt-x86_64-openssl \
        mingw-w64-ucrt-x86_64-xxhash \
        mingw-w64-ucrt-x86_64-xz \
        mingw-w64-ucrt-x86_64-python \
        mingw-w64-ucrt-x86_64-python-matplotlib \
        mingw-w64-ucrt-x86_64-python-seaborn || {
        echo >&2
        echo "Dependency installation failed. Fully update MSYS2 with 'pacman -Suy'," >&2
        echo "restart the UCRT64 terminal if requested, and run ./install.sh again." >&2
        exit 1
    }

    compiler_target=$(g++ -dumpmachine)
    if [[ $compiler_target != *mingw32* ]]; then
        echo "Error: g++ targets '$compiler_target', not native MinGW-w64." >&2
        echo "Run this script from the MSYS2 UCRT64 terminal." >&2
        exit 1
    fi
else
    if ! command -v apt >/dev/null 2>&1; then
        echo "Error: automatic dependency installation currently supports Debian/Ubuntu and MSYS2 UCRT64." >&2
        exit 1
    fi
    sudo apt update
    sudo apt -y install build-essential cmake libssl-dev libxxhash-dev liblzma-dev python3 python3-pip python3-matplotlib python3-seaborn
fi

# Maps each build choice to the SIMD compiler flags the old Makefile targets
# passed as EXTRA_COMPILER_FLAGS. Empty means a portable, unaccelerated build.

# Emit the SIMD flags this CPU supports (build option 0): empty when nothing
# usable is detected.
detect_cpu_simd_flags() {
    case "$(uname -m)" in
        x86_64|AMD64|amd64)
            local flags
            flags=$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null)
            if [[ -z $flags || $flags != *avx2* ]]; then
                return 0
            fi
            local simd="-msse -msse2 -msse3 -msse4.1 -mavx -mavx2 -mbmi -mbmi2"
            [[ $flags == *avx512f* ]] && simd+=" -mavx512f"
            [[ $flags == *avx512vl* ]] && simd+=" -mavx512vl"
            [[ $flags == *avx512bw* ]] && simd+=" -mavx512bw"
            echo "$simd"
            ;;
        aarch64|arm64|armv7*|arm*)
            echo "-mfpu=neon"
            ;;
        ppc64*|powerpc*)
            echo "-maltivec=le -mpowerpc64le"
            ;;
    esac
}

choice=0
while [[ $choice -eq 0 ]]; do
    echo
    echo "Choose a DedupBench build:"
    echo $'\t0. All ISAs supported on this CPU'
    echo $'\t1. Unaccelerated (No SIMD)'
    echo $'\t2. SIMD-256 (SSE-128 and AVX-256)'
    echo $'\t3. SIMD-512 (Above and AVX-512)'
    if ! $is_windows; then
        echo $'\t4. ARM NEON-128'
        echo $'\t5. IBM Power VSX-128'
    fi
    build_choice=""
    rc=0
    read -r -t 10 -p "Choice? [default: 0, 10s] " build_choice || rc=$?
    if [[ $rc -ne 0 || -z $build_choice ]]; then
        build_choice="0"
    fi

    simd_flags=""
    valid=true
    case "$build_choice" in
        0)
            simd_flags=$(detect_cpu_simd_flags)
            if [[ -z $simd_flags ]]; then
                echo "No SIMD support detected on this CPU; building unaccelerated."
            fi
            ;;
        1) ;;
        2) simd_flags="-msse -msse2 -msse3 -msse4.1 -mavx -mavx2 -mbmi -mbmi2" ;;
        3) simd_flags="-msse -msse2 -msse3 -msse4.1 -mavx -mavx2 -mbmi -mbmi2 -mavx512f -mavx512vl -mavx512bw" ;;
        4) $is_windows && valid=false || simd_flags="-mfpu=neon" ;;
        5) $is_windows && valid=false || simd_flags="-maltivec=le -mpowerpc64le" ;;
        *) valid=false ;;
    esac

    if $valid; then
        # Always rebuild from scratch (like the old "make clean && make"):
        # avoids incremental no-ops and stale binaries left by other builds
        # (e.g. an MSVC build writing the same build/dedup.exe).
        rm -rf "$repo_dir/cmake-build"
        cmake -S "$repo_dir" -B "$repo_dir/cmake-build" -DCMAKE_CXX_FLAGS="$simd_flags"
        cmake --build "$repo_dir/cmake-build"
        if $is_windows && objdump -p build/dedup.exe | grep -Eiq 'DLL Name: (msys-2\.0|cygwin1)\.dll'; then
            echo "Error: dedup.exe unexpectedly depends on a POSIX emulation runtime." >&2
            echo "Ensure the build is using /ucrt64/bin/g++ from the UCRT64 terminal." >&2
            exit 1
        fi
        choice=1
    else
        echo "Choose one of the available build options."
    fi
done

while true; do
    yn_choice=""
    rc=0
    read -r -t 10 -p "Build completed. Do you want to (re)create the random dataset? [default: N, 10s] " yn_choice || rc=$?
    if [[ $rc -ne 0 || -z $yn_choice ]]; then
        yn_choice="N"
    fi
    case "$yn_choice" in
        [yY]|[yY][eE][sS]) break ;;
        [nN]|[nN][oO]) exit 0 ;;
        *) echo "Please choose Y for yes or N for no." ;;
    esac
done

echo
echo "Creating random dataset..."

rm -rf "$repo_dir/build/random_dataset"
mkdir -p "$repo_dir/build/random_dataset"
for file_number in 1 2 3; do
    base64 /dev/urandom | head -c 1000000000 > "$repo_dir/build/random_dataset/random_${file_number}.txt"
done

echo
echo "Installation and random dataset creation completed in build/."