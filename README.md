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

## Future work

### Elementwise coverage (F16 / F32, unary and binary)

Today `analyze` only accepts same-shape F32 `tensor.binary` of `math.arith` `{add,sub,mul,div}`. The next language surface is the **MimIR ∩ HIVM** intersection at mode `0`, with uniform **F16 or F32** element type per kernel:

- **Binary:** `arith.rem` → `vmod`; `extrema.fmin` / `fmax` → `vmin` / `vmax`; `pow` → `vpow` (keep add/sub/mul/div). Reject `ieee754min` / `ieee754max` unless HIVM gains distinct ops.
- **Unary** via `tensor.unary`: `abs`, `exp`/`exp2`, `log`/`log2`/`log10`, `rt.sq` (`vsqrt`), `tri.sin`/`cos`/`tan`/`tanh`/`atan`, `er.f` (`verf`). Reject `rt.cb`, other `tri.*`, `er.fc`, `gamma.*`, `round.*` (no matching HIVM floor/ceil/round/trunc), Bool-producing ops, and `math.conv`.
- **Kernel IR:** replace the binary-only `Node` with an op enum that allows unary arity; record `f16`/`f32` on the kernel; size the UB budget with 2- or 4-byte elements (`math::isa_f` instead of an F32-only matcher).
- **Emitters:** HIVM maps the full intersection; HFusion emits `linalg.elemwise_unary` / `elemwise_binary` only where `UnaryFn` / `BinaryFn` exist and `check`s reject HIVM-only ops.
- **Tests:** lit for the new ops, at least one F16 path per phase, and rejects for unsupported axioms.

### Higher-order scalar functions (closures / lambdas)

`analyze` requires the scalar `app` of `tensor.binary` / `tensor.unary` to be a **known math axiom**. A user `Lam` (as in `lit/reject_hivm_closure.mim`) is rejected. HIVM emission wants a first-order elementwise DAG, not closures.

**Axiom-only kernels do not need defunctionalization.** That becomes relevant only if the backend later accepts higher-order values as the scalar `app` (or richer `tensor.map`).

| Goal | Need HO elimination? |
| --- | --- |
| Expand axiom coverage (F16/F32 unary/binary above) | No |
| `tensor.binary (lam …) (a, b)` / `tensor.unary (lam …) x` | Yes |
| Full `tensor.map` with capturing lambdas | Yes |
| Stay on axiom-only kernels | No |

Classic **defunctionalization** (Reynolds) replaces function values with a sum of tags + environments and one `apply` dispatch. That pays off when **many unknown closures** share one call site.

For Ascend elementwise kernels the common case is a **single known lambda** at the `tensor.*` site. Prefer:

1. **Specialize / inline** the lambda into the kernel (no free vars, or after it has been closed), then  
2. Pattern-match the body down to axioms / `Kernel` nodes the emitters already understand.

MimIR already has **typed closure conversion** in the `clos` plugin (`clos_conv_prep` → `clos_conv` → … → `lower_typed_clos` in the `opt` pipeline). That turns capturing `Lam`s into `(code, env)` pairs. It is related to, but not the same as, Reynolds defunctionalization, and it does not by itself turn a scalar `Lam` into `hivm.hir.vadd`.

If lambda support is added later, a practical pipeline is:

```text
tensor.binary/unary (lam ...)
  → optional clos.clos_conv (close captures) or reject free vars
  → ascend: inline/specialize the scalar Lam
  → match body as axiom / ElemOp DAG
  → existing HIVM / HFusion emit
```

Reserve full Reynolds-style defunctionalization for a deliberate design that allows **first-class function values** and multiple escaping closures inside kernels—not the default Ascend elementwise path.

### Build, CI, and dependency ergonomics

- Document or script a one-command BiShengIR + MimIR configure (submodule init, BSPUB flags, `BISHENGIR_DIR`), and optionally a CI job that builds `mim_ascend` and runs `extra/ascend` lit.
- Keep the AscendNPU-IR submodule pin explicit when bumping; re-run lit after Ascend moves (builder signatures and printer defaults can change).
- Optional: cache or publish a prebuilt BiShengIR for the pinned commit so contributors are not forced through a full LLVM external-project build.
- Optional: shrink the link closure if Ascend ships a smaller IR-only install than today’s `STANDALONE_IR_ONLY` dialect set.

### Emitter and lit stability

Upstream short builders can materialize defaults (`init_out_buffer = false`, empty `broadcast` / `transpose`, etc.). Prefer builder argument choices that keep printed lines stable; treat unexpected printer suffixes as emitter bugs, not FileCheck churn. Re-check lit when bumping AscendNPU-IR.

### End-to-end Ascend compile

`lit` does **not** need CANN. An optional later step is feeding printed HIVM modules to `bishengir-compile -enable-hivm-compile` (and a device run) once the vendor bitcode link is reliable. Until then, treat FileCheck of MLIR text as the supported regression surface; the `_mlir_ciface_vadd_1d_float` link failure noted above is outside this plugin.

### Explicitly out of scope for now

Integer / BF16 / F64 element types, vector–scalar broadcast as a separate node kind, comparisons that yield `Bool` tensors, `math.conv`, and teaching the emitters about HIVM ops that have no MimIR axiom twin (e.g. `vrelu` as a first-class MimIR form).
