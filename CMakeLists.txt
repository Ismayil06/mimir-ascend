# The plugin builds every module with the MLIR C++ API, so without MLIR there is nothing to build.
# MLIR 22 dropped linalg.elemwise_binary, which is what the HFusion path emits and what bishengir parses.
set(MIM_ASCEND_MLIR_MIN 19)
set(MIM_ASCEND_MLIR_MAX 21)

if(NOT MLIR_DIR)
    foreach(ver RANGE ${MIM_ASCEND_MLIR_MIN} ${MIM_ASCEND_MLIR_MAX})
        if(EXISTS "/usr/lib/llvm-${ver}/lib/cmake/mlir/MLIRConfig.cmake")
            set(MLIR_DIR "/usr/lib/llvm-${ver}/lib/cmake/mlir")
            break()
        endif()
    endforeach()
endif()

find_package(MLIR CONFIG)
if(NOT MLIR_FOUND)
    message(STATUS "MimIR ascend: MLIR not found; skipping the plugin. Set MLIR_DIR to build it.")
    return()
elseif(MLIR_VERSION_MAJOR LESS MIM_ASCEND_MLIR_MIN OR MLIR_VERSION_MAJOR GREATER MIM_ASCEND_MLIR_MAX)
    message(STATUS
        "MimIR ascend: skipping the plugin; MLIR ${MLIR_VERSION} was found but "
        "${MIM_ASCEND_MLIR_MIN} to ${MIM_ASCEND_MLIR_MAX} is required. Set MLIR_DIR to one of those."
    )
    return()
endif()

# HIVM/HACC come from a BiShengIR build of third_party/AscendNPU-IR against the same LLVM/MLIR.
# BISHENGIR_DIR is the BiShengIR build directory (LLVM's tools/bishengir) or an install prefix.
set(MIM_ASCEND_BISHENGIR_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/AscendNPU-IR")
set(MIM_ASCEND_BISHENGIR_SRC_INCLUDE "${MIM_ASCEND_BISHENGIR_SOURCE}/bishengir/include")

if(NOT EXISTS "${MIM_ASCEND_BISHENGIR_SRC_INCLUDE}/bishengir/Dialect/HIVM/IR/HIVM.h")
    message(STATUS
        "MimIR ascend: AscendNPU-IR submodule missing under third_party/AscendNPU-IR; "
        "run `git submodule update --init --recursive`. Skipping the plugin."
    )
    return()
endif()

if(NOT BISHENGIR_DIR)
    message(STATUS
        "MimIR ascend: BISHENGIR_DIR not set; skipping the plugin. "
        "Build AscendNPU-IR as an LLVM external project with -DBISHENGIR_BUILD_STANDALONE_IR_ONLY=ON "
        "and point BISHENGIR_DIR at that BiShengIR build (or install) directory."
    )
    return()
endif()

set(MIM_ASCEND_BISHENGIR_GEN_INCLUDE "")
foreach(candidate
        "${BISHENGIR_DIR}/bishengir/include"
        "${BISHENGIR_DIR}/include")
    if(EXISTS "${candidate}/bishengir/Dialect/HIVM/IR/HIVMDialect.h.inc")
        set(MIM_ASCEND_BISHENGIR_GEN_INCLUDE "${candidate}")
        break()
    endif()
endforeach()
if(NOT MIM_ASCEND_BISHENGIR_GEN_INCLUDE)
    message(STATUS
        "MimIR ascend: no generated BiShengIR headers under BISHENGIR_DIR=${BISHENGIR_DIR}; "
        "skipping the plugin."
    )
    return()
endif()

set(MIM_ASCEND_BISHENGIR_LIB_HINTS
    "${BISHENGIR_DIR}/lib"
    "${BISHENGIR_DIR}/../lib"
    ${LLVM_LIBRARY_DIRS}
)

# Closure of BiShengIRHIVMDialect / BiShengIRHACCDialect when built STANDALONE_IR_ONLY.
set(MIM_ASCEND_BISHENGIR_LIBS
    BiShengIRHIVMDialect
    BiShengIRHACCDialect
    BiShengIRHACCUtils
    BiShengIRHACCTransforms
    BiShengIRAnnotationDialect
    BiShengIRScopeDialect
    BiShengIRSymbolDialect
    BiShengIRMathExtDialect
    BiShengIRMemRefExtDialect
    BiShengIRDialectUtils
    BiShengIRHFusionDialect
    BiShengIRMemRefDialect
    BiShengIRTensorDialect
)

set(MIM_ASCEND_BISHENGIR_FOUND_LIBS "")
set(MIM_ASCEND_BISHENGIR_MISSING "")
foreach(lib IN LISTS MIM_ASCEND_BISHENGIR_LIBS)
    find_library(MIM_ASCEND_${lib}_PATH
        NAMES "${lib}"
        HINTS ${MIM_ASCEND_BISHENGIR_LIB_HINTS}
        NO_DEFAULT_PATH
    )
    if(NOT MIM_ASCEND_${lib}_PATH)
        find_library(MIM_ASCEND_${lib}_PATH NAMES "${lib}" HINTS ${MIM_ASCEND_BISHENGIR_LIB_HINTS})
    endif()
    if(MIM_ASCEND_${lib}_PATH)
        list(APPEND MIM_ASCEND_BISHENGIR_FOUND_LIBS "${MIM_ASCEND_${lib}_PATH}")
    else()
        list(APPEND MIM_ASCEND_BISHENGIR_MISSING "${lib}")
    endif()
endforeach()

if(MIM_ASCEND_BISHENGIR_MISSING)
    message(STATUS
        "MimIR ascend: BiShengIR libraries not found (${MIM_ASCEND_BISHENGIR_MISSING}); "
        "skipping the plugin. Set BISHENGIR_DIR to a build that produced them."
    )
    return()
endif()

add_mim_plugin(ascend
    SOURCES
        src/mim/plug/ascend/ascend.cpp
        src/mim/plug/ascend/emit.cpp
        src/mim/plug/ascend/hfusion.cpp
        src/mim/plug/ascend/hivm.cpp
        src/mim/plug/ascend/kernel.cpp
)

# Apple clang searches /usr/local/include before every -isystem directory, so SYSTEM here would let an unrelated LLVM installed there shadow these headers.
target_include_directories(mim_ascend BEFORE PRIVATE
    "${MIM_ASCEND_BISHENGIR_SRC_INCLUDE}"
    "${MIM_ASCEND_BISHENGIR_GEN_INCLUDE}"
    ${MLIR_INCLUDE_DIRS}
    # A build tree keeps the LLVM headers apart from the MLIR ones, so without this llvm/ADT/ArrayRef.h resolves against whatever LLVM sits in a default include directory.
    ${LLVM_INCLUDE_DIRS}
)
separate_arguments(ASCEND_LLVM_DEFS NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(mim_ascend PRIVATE ${ASCEND_LLVM_DEFS})

# These two fire thousands of times in MLIR's own headers, which -Wall -Wextra now sees because they are not included as SYSTEM.
if(NOT MSVC)
    target_compile_options(mim_ascend PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations)
endif()

# The BiShengIR archives carry no dependency information, so a single-pass linker such as GNU ld would drop symbols one of them needs from another listed earlier.
if(CMAKE_CXX_LINK_GROUP_USING_RESCAN_SUPPORTED OR CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
    list(JOIN MIM_ASCEND_BISHENGIR_FOUND_LIBS "," MIM_ASCEND_BISHENGIR_GROUP)
    set(MIM_ASCEND_BISHENGIR_LINK "$<LINK_GROUP:RESCAN,${MIM_ASCEND_BISHENGIR_GROUP}>")
else()
    set(MIM_ASCEND_BISHENGIR_LINK ${MIM_ASCEND_BISHENGIR_FOUND_LIBS})
endif()

target_link_libraries(mim_ascend PRIVATE
    ${MIM_ASCEND_BISHENGIR_LINK}
    MLIRArithDialect
    MLIRBufferizationDialect
    MLIRControlFlowInterfaces
    MLIRDLTIDialect
    MLIRDestinationStyleOpInterface
    MLIRFuncDialect
    MLIRFunctionInterfaces
    MLIRIR
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRLinalgDialect
    MLIRMathDialect
    MLIRMemRefDialect
    MLIRPass
    MLIRSCFDialect
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTensorDialect
    MLIRTensorUtils
    MLIRTransformUtils
    MLIRVectorDialect
    MLIRViewLikeInterface
)

# The plugin loads at runtime, so it has to find libLLVM/libMLIR without a wrapper script.
set(MIM_ASCEND_RPATH "${LLVM_LIBRARY_DIRS}")
foreach(hint IN LISTS MIM_ASCEND_BISHENGIR_LIB_HINTS)
    if(IS_DIRECTORY "${hint}")
        list(APPEND MIM_ASCEND_RPATH "${hint}")
    endif()
endforeach()
list(REMOVE_DUPLICATES MIM_ASCEND_RPATH)
if(MIM_ASCEND_RPATH)
    set_target_properties(mim_ascend PROPERTIES
        BUILD_RPATH "${MIM_ASCEND_RPATH}"
        INSTALL_RPATH "${MIM_ASCEND_RPATH}"
    )
endif()
