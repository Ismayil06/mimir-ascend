# syntax=docker/dockerfile:1.7

# Builds MimIR with this plugin and runs its lit suite; see "Docker" in README.md.
# The stages are ordered by how rarely they change, so editing the plugin only rebuilds the last one.

ARG UBUNTU_VERSION=26.04

FROM ubuntu:${UBUNTU_VERSION} AS toolchain
ARG LLVM_VERSION=22
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

# clang/llvm-link build MimIR's ll runtime and FileCheck drives lit; MLIR itself is built from source below.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates ccache clang-${LLVM_VERSION} cmake g++ git llvm-${LLVM_VERSION} llvm-${LLVM_VERSION}-tools \
        ninja-build python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*

ENV CC=clang-${LLVM_VERSION} \
    CXX=clang++-${LLVM_VERSION} \
    LLVM_VERSION=${LLVM_VERSION} \
    CCACHE_DIR=/root/.cache/ccache \
    PATH=/work/mimir/build/bin:/opt/venv/bin:/usr/lib/llvm-${LLVM_VERSION}/bin:${PATH}

RUN python3 -m venv /opt/venv && pip install --no-cache-dir "lit<24" psutil


FROM toolchain AS bishengir
# Must equal the plugin's third_party/AscendNPU-IR submodule commit; the plugin stage checks it.
ARG ASCENDNPU_IR_REF=bb840a614c8bf46a08e0cf54e9dab793e43b3c46
ARG ASCENDNPU_IR_REPOSITORY=https://gitcode.com/Ascend/AscendNPU-IR.git
ARG JOBS

# The MLIR build tree records absolute paths, so it is built exactly where the plugin stage expects it.
WORKDIR /work/mimir/extra/mimir-ascend

COPY --chmod=0755 scripts/fetch-deps.sh /usr/local/bin/fetch-deps
RUN fetch-deps third_party/AscendNPU-IR "${ASCENDNPU_IR_REPOSITORY}" "${ASCENDNPU_IR_REF}"

# LLVM 19 headers use int64_t without <cstdint>, which GCC 15's libstdc++ no longer includes transitively.
RUN --mount=type=cache,target=/root/.cache/ccache \
    cmake -G Ninja \
        -S third_party/AscendNPU-IR/third-party/llvm-project/llvm \
        -B build-llvm \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="-include cstdint" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DLLVM_ENABLE_PROJECTS=mlir \
        -DLLVM_EXTERNAL_PROJECTS=bishengir \
        -DLLVM_EXTERNAL_BISHENGIR_SOURCE_DIR="$PWD/third_party/AscendNPU-IR" \
        -DBISHENGIR_BUILD_STANDALONE_IR_ONLY=ON \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_TARGETS_TO_BUILD=Native \
        -DLLVM_BSPUB_DAVINCI_BISHENGIR=ON \
        -DBSPUB_DAVINCI_BISHENGIR=ON \
        -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5=ON \
        -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5_NPUIR=ON \
 && ninja -C build-llvm ${JOBS:+-j "${JOBS}"} \
        BiShengIRHIVMDialect BiShengIRHACCDialect MLIRTensorUtils MLIRLLVMCommonConversion \
 && find build-llvm -name '*.o' -delete


FROM toolchain AS mimir
ARG MIMIR_REF=298bf2f643930f609491100cb31f895de6cca83c
ARG MIMIR_REPOSITORY=https://github.com/mimir/mimir.git
ARG JOBS
WORKDIR /work/mimir

RUN git init -q . \
 && git remote add origin "${MIMIR_REPOSITORY}" \
 && git fetch -q --depth 1 origin "${MIMIR_REF}" \
 && git checkout -q FETCH_HEAD \
 && git submodule update -q --init --recursive --depth 1

# MLIR's build-tree CMake package points back into these source directories, so they come along with build-llvm.
ARG ASCEND=/work/mimir/extra/mimir-ascend
COPY --from=bishengir ${ASCEND}/build-llvm ${ASCEND}/build-llvm
COPY --from=bishengir ${ASCEND}/third_party/AscendNPU-IR/bishengir/include ${ASCEND}/third_party/AscendNPU-IR/bishengir/include
COPY --from=bishengir ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/llvm/include ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/llvm/include
COPY --from=bishengir ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/llvm/cmake ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/llvm/cmake
COPY --from=bishengir ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/mlir/include ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/mlir/include
COPY --from=bishengir ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/mlir/cmake ${ASCEND}/third_party/AscendNPU-IR/third-party/llvm-project/mlir/cmake

# MimIR is built before the plugin source arrives, so a plugin edit does not rebuild it.
# The MLIR and BiShengIR paths are unused until then, but they stay in the CMake cache for the reconfigure.
RUN --mount=type=cache,target=/root/.cache/ccache \
    cmake --preset debug -G Ninja \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DMIM_BUILD_EXAMPLES=OFF \
        -DMIM_BUILD_PYTHON=OFF \
        -DMIM_FILECHECK="/usr/bin/FileCheck-${LLVM_VERSION}" \
        -DMLIR_DIR="${ASCEND}/build-llvm/lib/cmake/mlir" \
        -DBISHENGIR_DIR="${ASCEND}/build-llvm/tools/bishengir" \
 && cmake --build build ${JOBS:+--parallel "${JOBS}"} --target mim mim_all_plugins


FROM mimir AS plugin
ARG ASCENDNPU_IR_REF=bb840a614c8bf46a08e0cf54e9dab793e43b3c46
ARG JOBS

COPY . extra/mimir-ascend/

RUN if pin=$(git -c safe.directory='*' -C extra/mimir-ascend ls-tree HEAD third_party/AscendNPU-IR 2>/dev/null | awk '{print $3}') \
       && [ -n "${pin}" ]; then \
        if [ "${pin}" != "${ASCENDNPU_IR_REF}" ]; then \
            echo "error: the plugin pins AscendNPU-IR ${pin}, but the image was built against ${ASCENDNPU_IR_REF}." >&2; \
            echo "error: rebuild with --build-arg ASCENDNPU_IR_REF=${pin}" >&2; \
            exit 1; \
        fi; \
    else \
        echo "warning: no git metadata in the build context; cannot check the AscendNPU-IR pin." >&2; \
    fi

# The plugin's CMakeLists only prints a status line when a dependency is missing, so look for it.
RUN --mount=type=cache,target=/root/.cache/ccache \
    cmake -S . -B build | tee configure.log \
 && if grep -q 'MimIR ascend:' configure.log; then \
        echo "error: the ascend plugin was skipped at configure time (see 'MimIR ascend:' above)." >&2; \
        exit 1; \
    fi \
 && cmake --build build ${JOBS:+--parallel "${JOBS}"} --target mim_ascend mim_lit_tests

CMD ["lit/lit", "build/lit", "-sv", "--filter", "extra/mimir-ascend"]
