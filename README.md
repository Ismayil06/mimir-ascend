# The `ascend` plugin

A third-party MimIR plugin: the repository is cloned into `extra/mimir-ascend` of a MimIR checkout and discovered at configure time by `mim_extra_plugins`, which keys off `extra/*/CMakeLists.txt`.
The plugin target is `mim_ascend`, the annex is `ascend`, and the lit tests are staged as `extra/mimir-ascend/*.mim`.
All relative paths below are relative to the plugin directory unless they start with `mimir/`.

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
| `Dockerfile`, `.dockerignore` | The self-contained build and test image; see [Docker](#docker). |
| `scripts/fetch-deps.sh` | Fetches AscendNPU-IR and its `llvm-project` at their pinned commits, retrying the transfers gitcode drops. Used by the Dockerfile and CI. |
| `.github/workflows/ci.yml` | CI: clang-format, the cached BiShengIR build, and the plugin's lit suite against a pinned MimIR. |

## How a phase is reached

```
ascend.mim axiom
    -> autogen.h enum class (emit_hfusion / emit_hivm)
    -> Phase::hook in register_hfusion / register_hivm
    -> EmitPhase::start
```

`Phase::hook<Axiom, PhaseClass>` keys the phase class on the axiom's flags. The C++ class must not be named `emit_hivm` or `emit_hfusion`: those names are the axiom enum classes, and a class with the same name makes `Phase::hook<ascend::emit_hivm, ...>` fail to compile.

## `analyze` and `Kernel`

`analyze` walks the body in post-order and returns a `Kernel`: a DAG of same-shape elementwise unary and binary operations over the parameters, with one element type (`elem_bits`, 16 or 32) for the whole kernel. A `Node` holds an `Op` and one operand id per argument. Every value has an id. The first `num_params` ids are the parameters; the rest index `nodes`. A `Def` is entered into the id map on first use, so a shared subexpression becomes one node with two users.

A kernel `add(a, b)` has two parameters, one `add` node, and `result` pointing at it. `((a + b) - a) * b / a` has two parameters and four nodes.

### What `analyze` accepts

- One set, direct-style external `Lam` (not a continuation).
- A non-empty parameter list. Every parameter and the result have the same static shape and the same element type, F16 or F32. Tensors are `tensor.Tensor r s T` with a literal rank of at least 1, so `tensor.Tensor 2 (4, 4) math.F32` is `4x4xf32`; plain arrays are rejected.
- A body that is a DAG of
  - `tensor.binary` applied to `math.arith` `add`, `sub`, `mul`, or `div`, and
  - `tensor.unary` applied to `math.abs`, `math.exp.(exp, exp2, log, log2, log10)`, `math.rt.sq`, `math.tri.(sin, cos, tan, tanh, atan)`, or `math.er.f`,

  each at mode `0` with an F16 or F32 scalar type.

`tensor.binary` and `tensor.unary` both have four curried pieces: element types, the scalar function, the shape, and the operand (a pair for `binary`, one tensor for `unary`). `match_binary` and `match_unary` look only at the scalar function, which is `uncurry_args<4>()` index 1.

Everything else is rejected with an `fe::throwf` diagnostic that names the offending `Def`. That happens before any MLIR object exists, which matters: the MLIR libraries are compiled without exception unwind tables, so an exception crossing an MLIR frame aborts. `EmitPhase::start` therefore runs `analyze`, then `check`, and only then `build`, which reports verifier output through `Built::error` instead of throwing.

## `emit_hfusion` (`hfusion.cpp`)

One `func.func` over tensors that returns a tensor. Each node becomes a `tensor.empty` plus a `linalg.elemwise_binary` with the matching `#linalg.binary_fn`, or, for a unary node, a `linalg.elemwise_unary` (`abs`, `exp`, `log`) or an `hfusion.elemwise_unary` (every other unary op). The split follows `bishengir`'s HFusion-to-HIVM conversion, which lowers only `exp`, `log`, `abs` and `negf` from `linalg.elemwise_unary`. No memory is allocated and neither GM nor UB is mentioned: this is the comparison path, and the vendor compiler is expected to fuse and schedule it.

## `emit_hivm` (`hivm.cpp`)

The HIVM kernel is void. Every tensor argument is a global-memory memref, and the MimIR result becomes one extra memref argument that the kernel writes. Everything the kernel computes lives in the unified buffer.

`build` emits, in order, one `memref.alloc` plus `hivm.hir.load` per parameter the kernel actually reads, then one `memref.alloc` plus `hivm.hir.v*` per node, then one `hivm.hir.store` into the last argument. An unread parameter costs nothing.

`check` rejects a kernel whose unified-buffer footprint, `num_elems * elem_bits / 8 * buffers`, exceeds `-X ascend:ub`. The default, `ascend950_ub_bytes`, is `UB_SIZE` from the Ascend950PR_9579 target spec (`2031616`).

## HIVM and HACC from AscendNPU-IR

The emitters include `bishengir/Dialect/HIVM/IR/HIVM.h` and `bishengir/Dialect/HACC/IR/HACC.h` and link `BiShengIRHIVMDialect` / `BiShengIRHACCDialect` (plus their BiShengIR closure). What this plugin constructs:

```text
#hivm.address_space<gm>     AddressSpace::GM
#hivm.address_space<ub>     AddressSpace::UB
hivm.hir.load  ins(...) outs(...)
hivm.hir.store ins(...) outs(...)
hivm.hir.vadd  ins(lhs, rhs : ...) outs(dst : ...)   also vsub, vmul, vdiv
hivm.hir.vexp  ins(src : ...) outs(dst : ...)        also vabs, vexp2, vln, vlog2, vlog10, vsqrt,
                                                     vsin, vcos, vtan, vtanh, vatan, verf
#hacc.function_kind<DEVICE>
```

`hacc.entry` is a plain unit attribute; AscendNPU-IR does not model it as a dialect attribute either.

### Adding an operation

1. Use (or extend) the op in AscendNPU-IR under `bishengir/include/bishengir/Dialect/HIVM/IR/`.
2. Add it to `Op` (`kernel.h`), teach `match_binary` or `match_unary` (`kernel.cpp`) to recognise the MimIR axiom, `create_op` (`hivm.cpp`) to create the HIVM op, and `hfusion.cpp` to pick a Linalg or HFusion function that `bishengir` lowers.
3. Add a `lit` test for the new line, and a rejection test if the axiom is only partly supported.

### Adding an element type

`desc_of` in `kernel.cpp` accepts F16 and F32. Another type has to pass the HIVM vector ops' element-type constraints, get an MLIR type in `elem_type` (`emit.h`), and be a whole number of bytes for the unified-buffer budget.

## Tests

`lit/*.mim` runs `%mim %s -X ascend:o=-` and FileChecks the text or the diagnostic. `add.mim` and `mix.mim` are HFusion; the `*_hivm.mim` files are HIVM. Golden tests bind SSA names with FileCheck variables rather than spelling them out, because MLIR picks those names and has changed them between releases. `reject_hivm_ub.mim` passes `-X ascend:ub=191` so the test does not depend on the default capacity: two inputs and one result, 16 F32 elements, is 192 bytes; `reject_hivm_ub_f16.mim` is the same kernel at F16, 96 bytes. `unary.mim` and `unary_hivm.mim` chain all thirteen unary ops; `f16.mim` and `f16_hivm.mim` are the F16 goldens.

lit executes the copies staged into `build/lit/tests/extra/mimir-ascend/`, not the working tree, so a test has to be re-staged after every edit.
The commands below are run from the MimIR root (the `mimir` clone itself, e.g. `cd mimir`) — not from its parent and not from the plugin directory. `probe.sh` does the staging for you and accepts the path as it is spelled here:

```sh
cd lit && ../scripts/probe.sh extra/mimir-ascend/lit/add_hivm.mim
```

The whole plugin suite, staging included:

```sh
cmake --build build --target mim_lit_tests
lit/lit build/lit -a --filter 'extra/mimir-ascend'
```

`lit/lit` needs the Python `lit` package on the interpreter it runs under (`pip install lit`); a BiShengIR build also leaves a usable one at `extra/mimir-ascend/build-llvm/bin/llvm-lit`, which takes the same arguments.

## Build

### 1. Place the plugin in a MimIR checkout

The plugin is built by MimIR's own build, so it needs a MimIR clone to live in.
`extra/*` is git-ignored by MimIR, so the plugin is a plain clone there, not a submodule of MimIR, and it brings its own AscendNPU-IR submodule:

```sh
git clone --recursive git@github.com:mimir/mimir.git
git clone https://github.com/Ismayil06/mimir-ascend.git mimir/extra/mimir-ascend
git -C mimir/extra/mimir-ascend submodule update --init
git -C mimir/extra/mimir-ascend/third_party/AscendNPU-IR submodule update --init third-party/llvm-project
```

In an existing MimIR checkout, `git -C mimir submodule update --init --recursive` first: `BUILD_TESTING=ON` configures `submodules/fe/submodules/doctest`, so step 4 fails in `test/CMakeLists.txt` while MimIR's own submodules are empty, whatever this plugin does.

Clone the plugin without `--recursive` and name `third-party/llvm-project` explicitly: AscendNPU-IR's other submodules are `torch-mlir` (2.2 GB, with a second LLVM checkout inside it) and `shmem`, and nothing here builds either.
`third-party/llvm-project` is Ascend's LLVM fork at `llvmorg-19.1.7`, pinned with the MLIR changes already in it, so there is no patch step; `build-tools/apply_patches.sh` is for a plain upstream checkout and `build.sh --apply-patches` is deprecated.

### 2. Dependencies

The plugin needs MLIR 19, 20 or 21 and a BiShengIR build of that same LLVM major. CMake probes `/usr/lib/llvm-*/lib/cmake/mlir` and honours `MLIR_DIR`. Without a usable MLIR or BiShengIR the plugin is skipped with a status message, and the `lit` tests under `extra/mimir-ascend/lit` then fail at `plugin ascend`. The upper bound is `linalg.elemwise_binary`, which MLIR 22 replaced with `linalg.elementwise`; `bishengir` is built on LLVM 19 and parses the older spelling, so following MLIR 22 here would break the HFusion comparison path rather than fix it.

### 3. Build BiShengIR

Build it from the submodule as an LLVM external project (dialect libraries only), from the plugin directory:

```sh
cd mimir/extra/mimir-ascend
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
ninja -C build-llvm BiShengIRHIVMDialect BiShengIRHACCDialect MLIRTensorUtils MLIRLLVMCommonConversion
```

The two dialect targets pull in most of the MLIR libraries the plugin links, but not `MLIRTensorUtils` or `MLIRLLVMCommonConversion`, which the BiShengIR closure needs; CMake imports those as prebuilt libraries, so step 4 fails at link rather than building them for you.

`STANDALONE_IR_ONLY` skips `bishengir-opt` / `hivmc`; leave `-DLLVM_INCLUDE_TESTS=OFF` so those tools are not still required by `check-bishengir`. The `BSPUB_DAVINCI_*` flags are required by Ascend’s LLVM fork (`mlir-config.h` / MemRef ODS); without them `MemRefOps.cpp` fails to compile.

This is a plain LLVM configure with `bishengir` as an external project, so it does not go through `build-tools/build.sh`, and the `ninja` targets pull in only MLIR's share of LLVM rather than a full toolchain (about 1900 compile steps).
It leaves the two directories step 4 needs: `build-llvm/lib/cmake/mlir` from the LLVM half and `build-llvm/tools/bishengir/bishengir/include` (the TableGen output `BISHENGIR_DIR` is probed for) from the external project.

### 4. Configure and build MimIR

Configure MimIR itself — there is no standalone build of this plugin — with matching `MLIR_DIR`, and point `BISHENGIR_DIR` at the BiShengIR build directory (`build-llvm/tools/bishengir`) or an install prefix that contains the generated headers and libraries.
`--preset debug` configures into `build` (i.e. `mimir/build`) with `BUILD_TESTING=ON`, which is what the lit commands above assume. Step 3 left the shell in `mimir/extra/mimir-ascend`; go back up to the MimIR root first:

```sh
cd ../..
ASCEND=$PWD/extra/mimir-ascend
cmake --preset debug \
  -DMLIR_DIR=$ASCEND/build-llvm/lib/cmake/mlir \
  -DBISHENGIR_DIR=$ASCEND/build-llvm/tools/bishengir
cmake --build build --target mim_ascend     # the plugin alone
cmake --build build -j$(nproc)              # mim, all plugins, tests
```

Configuration prints `MimIR ascend: …` and returns early whenever a dependency is missing, so check that line rather than looking for a build error; a configured plugin instead shows up as the `mim_ascend` target and `build/lib/mim/libmim_ascend.*`.
Both `-D` values are cached, so later `cmake --build build` runs do not repeat them, but `cmake --preset debug` alone on a fresh build directory silently drops the plugin.

The plugin links `BiShengIRHIVMDialect`, `BiShengIRHACCDialect`, and the BiShengIR libraries in their link closure, plus `MLIRFuncDialect`, `MLIRLinalgDialect`, `MLIRMemRefDialect`, `MLIRTensorDialect`, `MLIRArithDialect`, `MLIRMathDialect`, `MLIRDLTIDialect`, `MLIRIR` and `MLIRSupport`. Its rpath includes the LLVM and BiShengIR library directories so the shared LLVM resolves when `mim` loads the plugin.

`bishengir-compile -enable-hivm-compile` parses the printed module and rewrites `hivm.hir.vadd` into library calls plus `set_flag` / `wait_flag`. On the CANN 9.1.0 image used while writing this, that link then fails with `undefined symbol: _mlir_ciface_vadd_1d_float`. The same error happens for a handwritten copy of the documented VecAdd kernel, so it is the bitcode link in that install, not a spelling bug in `build`.

## Docker

The `Dockerfile` builds everything from sections 1-4 above inside an Ubuntu 26.04 image and runs the plugin's lit suite, so a remote server needs only Docker and network access, not MLIR, BiShengIR or a MimIR checkout.
It needs no NPU or CANN either: the tests check the printed MLIR, not a device run.

### Requirements

- Docker 23 or newer, whose default builder is BuildKit (`docker buildx version` prints a version); the Dockerfile uses cache mounts.
- An `x86_64` or `aarch64` Linux host. `LLVM_TARGETS_TO_BUILD=Native` builds the LLVM backend of whichever it is.
- About 25 GB of free disk for the build cache and 2 GB of RAM per parallel compile job; cap the jobs with `JOBS` (below) on a small machine.
- Access to `github.com` (MimIR), `gitcode.com` (AscendNPU-IR and Ascend's `llvm-project`), Docker Hub and the Ubuntu archive.

### Build and test

```sh
git clone https://github.com/Ismayil06/mimir-ascend.git
cd mimir-ascend
docker build -t mimir-ascend .
docker run --rm mimir-ascend
```

No `git submodule update` is needed on the host: the image fetches AscendNPU-IR itself, and `.dockerignore` keeps a local `third_party/` and `build-llvm/` out of the build context.
`docker run` runs `lit -sv --filter extra/mimir-ascend` and exits non-zero if a test fails.

On a 12-core machine with `JOBS=8`, the first build took about 16 minutes: 5 to fetch from gitcode, 5 for BiShengIR, 4 for MimIR, and seconds for the plugin.
A machine with fewer cores takes proportionally longer for the two compiles; each later build reuses them from Docker's layer cache.
gitcode tends to cut the `llvm-project` transfer off after a few minutes; `scripts/fetch-deps.sh` retries it, so `retrying (1/3)` in the log is expected and not an error.
The stages are ordered by how rarely they change:

| Stage | Rebuilt when |
| --- | --- |
| `toolchain` | `UBUNTU_VERSION` or `LLVM_VERSION` changes |
| `bishengir` | `ASCENDNPU_IR_REF` changes (ccache keeps most objects across that) |
| `mimir` | `MIMIR_REF` changes |
| `plugin` | anything in this repository changes |

So the usual loop on the server is to edit (or `git pull`), then run `docker build -t mimir-ascend . && docker run --rm mimir-ascend`, which recompiles only the plugin.
The build copies the working tree, uncommitted changes included.

### Other commands

```sh
# A shell in /work/mimir, with mim on PATH and the plugin at extra/mimir-ascend.
docker run --rm -it mimir-ascend bash

# Print the MLIR of one kernel.
docker run --rm mimir-ascend mim extra/mimir-ascend/lit/add_hivm.mim -X ascend:o=-

# Write it to the host instead.
mkdir -p out
docker run --rm -v "$PWD/out:/out" mimir-ascend mim extra/mimir-ascend/lit/add_hivm.mim -X ascend:o=/out/add_hivm.mlir

# Only the tests whose path matches a pattern.
docker run --rm mimir-ascend lit/lit build/lit -sv --filter 'extra/mimir-ascend/unary'
```

### Build arguments

Pass any of these with `--build-arg NAME=VALUE`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `JOBS` | all cores | Parallel compile jobs for BiShengIR, MimIR and the plugin. |
| `MIMIR_REF` | `298bf2f…` | MimIR commit to build against. CI pins the same commit in `.github/workflows/ci.yml`; change both together. |
| `ASCENDNPU_IR_REF` | `bb840a6…` | AscendNPU-IR commit. It has to equal the `third_party/AscendNPU-IR` submodule commit, and the build fails with the right value to pass when it does not. |
| `MIMIR_REPOSITORY`, `ASCENDNPU_IR_REPOSITORY` | GitHub, gitcode | Clone URLs, e.g. for a mirror. |
| `LLVM_VERSION` | `22` | Ubuntu's clang, FileCheck and llvm-link. It compiles everything, including Ascend's LLVM 19 fork, and is not the MLIR the plugin links. |
| `UBUNTU_VERSION` | `26.04` | Base image tag. MimIR needs a C++23 libstdc++, i.e. GCC 15's. |

Behind a proxy, Docker forwards the standard variables to the build: `--build-arg HTTP_PROXY=… --build-arg HTTPS_PROXY=…`.
After bumping the AscendNPU-IR submodule, the pin can be passed straight from git:

```sh
docker build -t mimir-ascend --build-arg ASCENDNPU_IR_REF=$(git ls-tree HEAD third_party/AscendNPU-IR | awk '{print $3}') .
```

## Future work

### Elementwise coverage (binary)

F16/F32 kernels and the unary ops are done. The remaining binary part of the **MimIR ∩ HIVM** intersection at mode `0`: `arith.rem` → `vmod`; `extrema.fmin` / `fmax` → `vmin` / `vmax`; `pow` → `vpow`. Reject `ieee754min` / `ieee754max` unless HIVM gains distinct ops. `linalg.elemwise_binary` has `powf` and the signed `max`/`min`, but `bishengir` lowers only `add`, `sub`, `mul`, `div` and the integer `max`/`min` from it, so check which HFusion `BinaryFn` the vendor lowers before choosing a dialect.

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

- Keep the AscendNPU-IR submodule pin explicit when bumping; re-run lit after Ascend moves (builder signatures and printer defaults can change).
- Optional: cache or publish a prebuilt BiShengIR for the pinned commit so contributors are not forced through a full LLVM external-project build.
- Optional: shrink the link closure if Ascend ships a smaller IR-only install than today’s `STANDALONE_IR_ONLY` dialect set.

### Emitter and lit stability

Upstream short builders can materialize defaults (`init_out_buffer = false`, empty `broadcast` / `transpose`, etc.). Prefer builder argument choices that keep printed lines stable; treat unexpected printer suffixes as emitter bugs, not FileCheck churn. Re-check lit when bumping AscendNPU-IR.

### End-to-end Ascend compile

`lit` does **not** need CANN. An optional later step is feeding printed HIVM modules to `bishengir-compile -enable-hivm-compile` (and a device run) once the vendor bitcode link is reliable. Until then, treat FileCheck of MLIR text as the supported regression surface; the `_mlir_ciface_vadd_1d_float` link failure noted above is outside this plugin.

### Explicitly out of scope for now

Integer / BF16 / F64 element types, vector–scalar broadcast as a separate node kind, comparisons that yield `Bool` tensors, `math.conv`, and teaching the emitters about HIVM ops that have no MimIR axiom twin (e.g. `vrelu` as a first-class MimIR form).
