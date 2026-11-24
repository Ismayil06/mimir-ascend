# The `ascend` plugin

This plugin lowers one direct-style MimIR function to an MLIR module for AscendNPU-IR. A test picks the phase with `_compile`:

```mim
extern lam _compile (): compile.Phase = ascend.emit_hivm;
```

`_compile` is internalized by `optimize` before the phase runs, so the emitter sees only the kernel. `-X ascend:o=<file>` chooses the output (`-` is stdout). With no `-X`, the file is `<world>.ascend.mlir`.

Both phases build their module with the MLIR C++ API and run the MLIR verifier over it before printing. Neither prints MLIR text by hand.

HIVM and HACC come from the [AscendNPU-IR](https://gitcode.com/Ascend/AscendNPU-IR) submodule under `third_party/AscendNPU-IR`, linked as BiShengIR dialect libraries—not from a local TableGen subset.

## Files

| File | Owns |
| --- | --- |
| `ascend.mim` | The two phase axioms. Bootstrap turns them into `build/include/mim/plug/ascend/autogen.h`. |
| `src/mim/plug/ascend/ascend.cpp` | `mim_get_plugin`. Registers both phases and the `-X` arguments. No lowering. |
| `include/mim/plug/ascend/kernel.h`, `src/mim/plug/ascend/kernel.cpp` | `analyze`: the MimIR world reduced to a `Kernel`, or a diagnostic. No MLIR. |
| `include/mim/plug/ascend/emit.h`, `src/mim/plug/ascend/emit.cpp` | What the two emitters share: `EmitPhase`, the HACC-annotated entry function, verification and printing. |
| `src/mim/plug/ascend/hfusion.cpp` | `emit_hfusion`. Builds a Linalg-on-tensors module. |
| `src/mim/plug/ascend/hivm.cpp` | `emit_hivm`. Builds an HIVM module with explicit GM/UB placement. |
| `third_party/AscendNPU-IR` | AscendNPU-IR submodule. Source of `bishengir/Dialect/{HIVM,HACC}` ODS and C++. |
| `lit/` | FileCheck tests. They do not need CANN. |

## How a phase is reached

```
ascend.mim axiom
    -> autogen.h enum class (emit_hfusion / emit_hivm)
    -> Phase::hook in register_hfusion / register_hivm
    -> EmitPhase::start
```

`Phase::hook<Axiom, PhaseClass>` keys the phase class on the axiom's flags. The C++ class must not be named `emit_hivm` or `emit_hfusion`: those names are the axiom enum classes, and a class with the same name makes `Phase::hook<ascend::emit_hivm, ...>` fail to compile.

## `analyze` and `Kernel`

`analyze` walks the body in post-order and returns a `Kernel`: a DAG of same-shape elementwise binaries over the parameters. Every value has an id. The first `num_params` ids are the parameters; the rest index `nodes`. A `Def` is entered into the id map on first use, so a shared subexpression becomes one node with two users.

A kernel `add(a, b)` has two parameters, one `add` node, and `result` pointing at it. `((a + b) - a) * b / a` has two parameters and four nodes.

### What `analyze` accepts

- One set, direct-style external `Lam` (not a continuation).
- A non-empty parameter list. Every parameter and the result have the same static F32 shape. Rank is the nesting of `Arr`, so `«4; «4; F32»»` is `4x4xf32`.
- A body that is a DAG of `tensor.binary` applied to `math.arith` `add`, `sub`, `mul`, or `div`, at mode `0`, with an F32 scalar type.

`tensor.binary` has four curried pieces: element types, the scalar function, the shape, and the operand tuple. `match_arith` looks only at the scalar function, which is `uncurry_args<4>()` index 1; the two tensor operands are index 3, projected into a pair.

Everything else is rejected with an `fe::throwf` diagnostic that names the offending `Def`. That happens before any MLIR object exists, which matters: the MLIR libraries are compiled without exception unwind tables, so an exception crossing an MLIR frame aborts. `EmitPhase::start` therefore runs `analyze`, then `check`, and only then `build`, which reports verifier output through `Built::error` instead of throwing.

## `emit_hfusion` (`hfusion.cpp`)

One `func.func` over tensors that returns a tensor. Each node becomes a `tensor.empty` plus a `linalg.elemwise_binary` with the matching `#linalg.binary_fn`. No memory is allocated and neither GM nor UB is mentioned: this is the comparison path, and the vendor compiler is expected to fuse and schedule it.

## `emit_hivm` (`hivm.cpp`)

The HIVM kernel is void. Every tensor argument is a global-memory memref, and the MimIR result becomes one extra memref argument that the kernel writes. Everything the kernel computes lives in the unified buffer.

`build` emits, in order, one `memref.alloc` plus `hivm.hir.load` per parameter the kernel actually reads, then one `memref.alloc` plus `hivm.hir.v*` per node, then one `hivm.hir.store` into the last argument. An unread parameter costs nothing.

`check` rejects a kernel whose unified-buffer footprint, `num_elems * 4 * buffers`, exceeds `-X ascend:ub`. The default, `ascend950_ub_bytes`, is `UB_SIZE` from the Ascend950PR_9579 target spec (`2031616`).

## HIVM and HACC from AscendNPU-IR

The emitters include `bishengir/Dialect/HIVM/IR/HIVM.h` and `bishengir/Dialect/HACC/IR/HACC.h` and link `BiShengIRHIVMDialect` / `BiShengIRHACCDialect` (plus their BiShengIR closure). What this plugin constructs:

```text
#hivm.address_space<gm>     AddressSpace::GM
#hivm.address_space<ub>     AddressSpace::UB
hivm.hir.load  ins(...) outs(...)
hivm.hir.store ins(...) outs(...)
hivm.hir.vadd  ins(lhs, rhs : ...) outs(dst : ...)
#hacc.function_kind<DEVICE>
```

`hacc.entry` is a plain unit attribute; AscendNPU-IR does not model it as a dialect attribute either.

### Adding an operation

1. Use (or extend) the op in AscendNPU-IR under `bishengir/include/bishengir/Dialect/HIVM/IR/`.
2. Teach `match_arith` (`kernel.cpp`) to recognise the MimIR axiom and `create_binary` (`hivm.cpp`) to create the upstream op with its builder signature.
3. Add a `lit` test for the new line, and a rejection test if the axiom is only partly supported.

A unary operation does not fit `Kernel::Node`, which has two operands. Give it its own node kind, or make the operand list variable.

### Adding an element type

`shape_of` in `kernel.cpp` rejects anything that is not F32. Upstream load/store verify and vector op element-type constraints must still accept the type, and both emitters use `builder.getF32Type()` today; change those together with `f32_bytes` in the unified-buffer budget.

## Tests

`lit/*.mim` runs `%mim %s -X ascend:o=-` and FileChecks the text or the diagnostic. `add.mim` and `mix.mim` are HFusion; the `*_hivm.mim` files are HIVM. Golden tests bind SSA names with FileCheck variables rather than spelling them out, because MLIR picks those names and has changed them between releases. `reject_hivm_ub.mim` passes `-X ascend:ub=191` so the test does not depend on the default capacity: two inputs and one result, 16 F32 elements, is 192 bytes.

After editing a test, stage it before trusting `lit`:

```sh
cmake --build build --target mim_lit_tests
python3 lit/lit build/lit -a --filter 'extra/ascend'
```

## Build

Clone with the AscendNPU-IR submodule:

```sh
git submodule update --init --recursive
```

The plugin needs MLIR 19, 20 or 21 and a BiShengIR build of that same LLVM major. CMake probes `/usr/lib/llvm-*/lib/cmake/mlir` and honours `MLIR_DIR`. Without a usable MLIR or BiShengIR the plugin is skipped with a status message, and the `lit` tests under `extra/ascend/lit` then fail at `plugin ascend`. The upper bound is `linalg.elemwise_binary`, which MLIR 22 replaced with `linalg.elementwise`; `bishengir` is built on LLVM 19 and parses the older spelling, so following MLIR 22 here would break the HFusion comparison path rather than fix it.

Build BiShengIR from the submodule as an LLVM external project (dialect libraries only):

```sh
cmake -G Ninja \
  -S third_party/AscendNPU-IR/third-party/llvm-project/llvm \
  -B build-llvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_EXTERNAL_PROJECTS=bishengir \
  -DLLVM_EXTERNAL_BISHENGIR_SOURCE_DIR="$PWD/third_party/AscendNPU-IR" \
  -DBISHENGIR_BUILD_STANDALONE_IR_ONLY=ON \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_TARGETS_TO_BUILD=Native \
  -DLLVM_BSPUB_DAVINCI_BISHENGIR=ON \
  -DBSPUB_DAVINCI_BISHENGIR=ON \
  -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5=ON \
  -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5_NPUIR=ON
ninja -C build-llvm BiShengIRHIVMDialect BiShengIRHACCDialect
```

`STANDALONE_IR_ONLY` skips `bishengir-opt` / `hivmc`; leave `-DLLVM_INCLUDE_TESTS=OFF` so those tools are not still required by `check-bishengir`. The `BSPUB_DAVINCI_*` flags are required by Ascend’s LLVM fork (`mlir-config.h` / MemRef ODS); without them `MemRefOps.cpp` fails to compile.

Configure MimIR with matching `MLIR_DIR` and point `BISHENGIR_DIR` at the BiShengIR build directory (`build-llvm/tools/bishengir`) or an install prefix that contains the generated headers and libraries:

```sh
cmake -S mimir -B build \
  -DMLIR_DIR=/path/to/build-llvm/lib/cmake/mlir \
  -DBISHENGIR_DIR=/path/to/build-llvm/tools/bishengir
```

The plugin links `BiShengIRHIVMDialect`, `BiShengIRHACCDialect`, and the BiShengIR libraries in their link closure, plus `MLIRFuncDialect`, `MLIRLinalgDialect`, `MLIRMemRefDialect`, `MLIRTensorDialect`, `MLIRArithDialect`, `MLIRMathDialect`, `MLIRDLTIDialect`, `MLIRIR` and `MLIRSupport`. Its rpath includes the LLVM and BiShengIR library directories so the shared LLVM resolves when `mim` loads the plugin.

`bishengir-compile -enable-hivm-compile` parses the printed module and rewrites `hivm.hir.vadd` into library calls plus `set_flag` / `wait_flag`. On the CANN 9.1.0 image used while writing this, that link then fails with `undefined symbol: _mlir_ciface_vadd_1d_float`. The same error happens for a handwritten copy of the documented VecAdd kernel, so it is the bitcode link in that install, not a spelling bug in `build`.
