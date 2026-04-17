# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Specialized skills

Prefer these over re-discovering the information yourself. All are under `.claude/skills/`:

- `paddle-build` — cmake + ninja + wheel install flow, incremental rebuild rules by what changed (Python / C++ / YAML / CMake).
- `paddle-op-dev` — end-to-end C++ operator addition: YAML → InferMeta → Kernel → Python API → unittest → build.
- `paddle-debug` — structured debugging workflow, CUDA/GPU failure modes, sticky-error & fork-safety pitfalls, `.so` deployment traps.
- `paddle-design-phi-kernel` — PHI kernel registration, `KernelFactory` two-level map, `KernelKey` bit layout, code-gen pipeline, composite/VJP decomposition.
- `paddle-design-eager-graph` — dynamic graph forward call chain (ops_api → eager_op_function → dygraph_functions → api → PHI), `AutogradMeta` / `GradNodeBase` / `TensorWrapper`, inplace versioning.
- `paddle-design-compiler` — SOT → PIR → CINN pipeline, `to_static(full_graph=True)`, PIR SSA/Dialect/Pass design, CINN fusion & codegen, PirInterpreter.
- `paddle-design-distributed` — DP/ZeRO/TP/PP/SP strategies, `ProcessMesh` + `shard_tensor`, SPMD inference rules, pipeline schedules.
- `paddle-pull-request` — Paddle PR template (4 sections, `###` level), `prek` formatting, title conventions.

## Build

Paddle uses CMake + Ninja. Typical flow: configure → `ninja` → install wheel.

`WITH_GPU` (NVIDIA/CUDA) and `WITH_ROCM` (AMD) are mutually exclusive (`CMakeLists.txt:105`). Pick the variant matching your hardware.

```bash
# --- NVIDIA CUDA variant (GPU + CINN + distributed) ---
mkdir -p build && cd build
cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPY_VERSION=3.10 -DPADDLE_VERSION=0.0.0 -DCUDA_ARCH_NAME=Auto \
  -DWITH_GPU=ON -DWITH_DISTRIBUTE=ON -DWITH_CINN=ON \
  -DWITH_UNITY_BUILD=OFF -DWITH_TESTING=OFF
```

```bash
# --- AMD ROCm variant (MI300X / gfx942, ROCm 7.x at /opt/rocm) ---
# Requires the 3 ROCm 7 commits from PaddlePaddle/Paddle#77454 cherry-picked onto develop.
# See "Host environment" below for the working branch (rocm7-dev) and the cherry-pick recipe.
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
mkdir -p build && cd build
cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPY_VERSION=3.12 -DPADDLE_VERSION=0.0.0 \
  -DWITH_GPU=OFF -DWITH_ROCM=ON \
  -DWITH_DISTRIBUTE=ON -DWITH_CINN=OFF \
  -DWITH_UNITY_BUILD=OFF -DWITH_TESTING=OFF \
  -DWITH_XBYAK=OFF -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DPYTHON_EXECUTABLE=$VIRTUAL_ENV/bin/python \
  -DPYTHON_INCLUDE_DIR=/usr/include/python3.12 \
  -DPYTHON_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython3.12.so
```

Notes on the ROCm variant:
- `WITH_CINN` is kept off: CINN GPU codegen targets CUDA/NVRTC (see Architecture § SOT → PIR → CINN).
- `WITH_XBYAK=OFF` and explicit `CMAKE_HIP_ARCHITECTURES=gfx942` follow the PR #77454 recipe.
- `PYTHON_INCLUDE_DIR`/`PYTHON_LIBRARY` must be passed explicitly — Paddle's cmake uses the legacy `FindPythonInterp`/`FindPythonLibs` pair, and without them `PythonLibs` picks up whatever libpython it finds first (may mismatch the interpreter).
- `apt install patchelf` required before configure (cmake errors at `python/CMakeLists.txt:205` otherwise).

**ROCm 7.x upstream gap** (raw develop): `cmake/hip.cmake` hardcodes `HIP_PATH=${ROCM_PATH}/hip` and `cmake/generic.cmake:786` calls the legacy `hip_add_library` macro. ROCm 7 has a flat layout (no `/opt/rocm/hip` subdir) and its `hip-config.cmake` no longer defines `hip_add_library`. Fix lives in PR #77454 — specifically the 3 commits `f0b3f93b8c` (`[ROCm 7.0] Add support for AMD CDNA3 and ROCm 7.0`), `e45ff1ad3a` (`feat(rocm): Add ROCm 7.0 CI support`), `053aa3a852` (`Delete product version < MI300 in cmake`). Cherry-pick them onto develop rather than using the PR branch directly (the PR tip is a merge commit that drags along unrelated noise). See "Host environment" for the exact cherry-pick command.

```bash
# incremental rebuild
ninja -j$(nproc)

# install resulting wheel (into the active venv)
pip install build/python/dist/*.whl --no-deps --force-reinstall
```

Rebuild rules by what changed:
- **Python only** (`python/`): no rebuild. Either edit `build/python/` directly or `cp python/<src> build/python/<src>`.
- **C++/CUDA kernel**: `ninja` + reinstall wheel.
- **YAML** (`paddle/phi/ops/yaml/*.yaml`): `ninja` (triggers code generation) + reinstall wheel.
- **CMakeLists / cmake options**: re-run cmake, then `ninja`.

**`.so` deployment trap** (incremental-build pitfall): Paddle has two `.so` locations. After relinking, verify that `build/python/paddle/libs/libphi_core.so`, `libphi_gpu.so`, and `build/python/paddle/base/libpaddle.so` have newer timestamps than their `build/paddle/**/*.so` sources. If "I edited the source and rebuilt but the error line number didn't change", the Python side loaded a stale `.so` — manually `cp` the fresh build products into `build/python/paddle/{libs,base}/`. See `paddle-debug` skill for the full table.

### Host environment (current machine)

This box has an AMD MI300X (`gfx942`) + ROCm 7.2.0 at `/opt/rocm`. Known-good build recipe, verified end-to-end (wheel `paddlepaddle_dcu-0.0.0-cp312-cp312-linux_x86_64.whl` installs and runs GPU matmul + topk on the MI300X):

- **Branch**: `rocm7-dev`, built from the latest `origin/develop` plus the 3 ROCm 7 commits cherry-picked from PR #77454. Recipe:
  ```bash
  git fetch origin develop
  git checkout -b rocm7-dev origin/develop
  # Cherry-pick preserving original author AND committer identities.
  GIT_COMMITTER_NAME="vivienfanghua" GIT_COMMITTER_EMAIL="vivienfanghua@163.com" \
    git cherry-pick 160ebc422e 882f50c86b
  GIT_COMMITTER_NAME="M4jupitercannon" GIT_COMMITTER_EMAIL="speedforcy@outlook.com" \
    git cherry-pick a8ed0d11d6
  git submodule update --init --recursive third_party/flashattn
  ```
  (Old SHAs `160ebc422e / 882f50c86b / a8ed0d11d6` are on the `pr-77454` branch; landing on `rocm7-dev` as `f0b3f93b8c / e45ff1ad3a / 053aa3a852`.)
- **Python venv**: `/root/Paddle/.venv`, created with system `/usr/bin/python3` (3.12.3) via `python3 -m venv .venv` (requires apt packages `python3-venv` + `python3.12-dev`). Seed pip deps with `pip install -r python/requirements.txt` **and** `pip install numpy protobuf wheel setuptools` (build-time deps the cmake configure + `setup.py bdist_wheel` steps check for). Do not replace with a uv-managed interpreter — the native 3.12 matches PR #77454's `PY_VERSION=3.12`.
- **System packages**: `ninja-build`, `cmake` (3.28.3), `patchelf`, `python3-venv`, `python3.12-dev`, `libssl-dev` (`eager_generator` links against `-lssl -lcrypto`).
- **Local source patch** (not in PR #77454, not upstream): `paddle/phi/kernels/funcs/top_k_function_cuda.h:404` — change `__shared__ Pair<T> shared_max[BlockSize / WARP_SIZE]` to `__shared__ Pair<T> shared_max[(BlockSize + WARP_SIZE - 1) / WARP_SIZE]`. On HIP, `WARP_SIZE=64`, so the smallest `FIXED_BLOCK_DIM_BASE(32)` case in `top_k_kernel.cu` yields a zero-length shared array that HIP rejects. The ceiling-division form is identical on CUDA (all BlockSize values are multiples of 32) and yields 1 slot on HIP.
- **Paddle wheel**: install with `.venv/bin/pip install build/python/dist/*.whl --no-deps --force-reinstall`. Without this, `import paddle` from `/root/Paddle` resolves to the source directory as a namespace package (`__file__ is None`, no `__version__`) — not a working install.

## Testing

```bash
# Run a single unittest
python test/legacy_test/test_xxx_op.py
python -m pytest test/legacy_test/test_xxx_op.py -v

# Via ctest (from build dir)
cd build && ctest -R test_xxx_op -V
```

CUDA debug env vars (put before `python`):
- `FLAGS_check_cuda_error=1` — synchronous CUDA error checking.
- `FLAGS_use_system_allocator=1` — bypass caching allocator for cleaner error provenance.
- `CUDA_LAUNCH_BLOCKING=1` — force synchronous kernel launches.

Common CUDA error codes: `9` (invalid kernel config — usually empty-tensor grid=0), `700` (illegal memory access), `2` (OOM), `3` (`cudaErrorInitializationError`, typically fork-after-CUDA-init — CUDA context is not fork-safe).

## Pre-commit / style

Hooks live in `.pre-commit-config.yaml` and run clang-format 13, cpplint, cmake-format, ruff (check + format), ast-grep, typos, copyright checker, and YAML formatter. Run locally before creating PRs:

```bash
pre-commit run -a     # or `prek` if installed
```

Python is ruff-enforced (config in `pyproject.toml`, target py39, line length 80 but `E501` ignored). C++ follows Google style via clang-format. YAML `ops.yaml` / `backward.yaml` are sorted by `sort-simple-yaml` hook — preserve alphabetical-ish ordering when editing.

## Architecture

Paddle is a large deep-learning framework with three execution systems coexisting: eager (dynamic graph), PIR (new static IR + executor), and the legacy Fluid stack. Most new work targets PHI (op library) + PIR (IR) + eager (dynagraph).

### Top-level layout

| Path | Role |
|------|------|
| `paddle/phi/` | Op library: kernels, InferMeta, YAML op definitions, code generators, C API. Device-independent kernels in `kernels/`, device-specific in `kernels/{cpu,gpu,xpu,onednn,...}/`. |
| `paddle/pir/` | Paddle IR core (MLIR-style SSA): `Type`, `Value`, `Operation`, `Block`, `Region`, `Dialect`, Pass framework, Pattern Rewrite. |
| `paddle/cinn/` | CINN compiler: frontend (`hlir/`), IR (`ir/`), schedules (`ir/schedule/`, `ir/group_schedule/`), codegen (`backends/codegen_cuda_dev.cc`, `backends/nvrtc/`). |
| `paddle/fluid/` | Legacy Fluid + glue layers that haven't moved to phi/pir yet: `framework/`, `operators/`, `eager/` (dynamic graph autograd), `pir/` (Paddle dialects on top of `paddle/pir/`), `primitive/` (composite/VJP decomposition rules), `pybind/` (Python bindings), `inference/`, `distributed/`. |
| `paddle/common/` | Cross-layer utilities (ddim, enforce, flags, errors). |
| `paddle/scripts/` | Build/packaging helpers (`paddle_build.sh`, docker scripts). |
| `python/paddle/` | Public Python API. Organized by domain: `nn/`, `tensor/`, `optimizer/`, `distributed/`, `jit/` (includes SOT under `jit/sot/`), `pir/`, `static/`, `base/` (internal runtime; includes `executor.py`, `framework.py`, and the `core`/`libpaddle` bindings). |
| `test/` | Tests. `legacy_test/` holds most op unittests (including `OpTest`-based). Other subdirs target specific subsystems: `sot/`, `cinn/`, `ir/`, `auto_parallel/`, `distributed_passes/`, `dygraph_to_static/`, `standalone_executor/`, `prim/`, etc. `white_list/` holds opt-in/exception lists used by the test harness. |
| `tools/` | Build/CI helpers, code-style, PR helpers, op-related generators and checkers. |
| `ci/` | CI shell scripts and rule configurations. |
| `cmake/` | CMake modules (external deps, toolchain, flags). |
| `third_party/` | Vendored dependencies (do not modify — excluded from pre-commit). |
| `patches/` | Patches applied to third-party deps during build. |

### YAML-driven code generation (critical concept)

A large part of Paddle's surface is generated from YAML definitions in `paddle/phi/ops/yaml/`:
- `ops.yaml`, `backward.yaml` — forward/backward op definitions (args, outputs, `infer_meta`, `kernel`, `backward`).
- `fused_ops.yaml`, `fused_backward.yaml`, `sparse_ops.yaml`, `sparse_backward.yaml`, `strings_ops.yaml` — specialized families.
- `op_compat.yaml` — legacy op-name / arg-name aliases for compatibility.
- `op_version.yaml` — op versioning.

Generators live in `paddle/phi/api/generator/` (`api_gen.py`, `backward_api_gen.py`, `dist_api_gen.py`, etc.) and `paddle/fluid/eager/auto_code_generator/` / `paddle/fluid/pybind/`. They produce:
- `paddle/phi/api/lib/api.cc` — C++ API layer (KernelKey, PrepareData, InferMeta, Kernel dispatch).
- `paddle/fluid/eager/api/generated/eager_generated/forwards/dygraph_functions.cc` + `nodes.cc` — dynamic-graph forward funcs and `GradNode` definitions.
- `paddle/fluid/pybind/eager_op_function.cc` and `ops_api.cc` — Python↔C++ binding layer.

**Editing a YAML file triggers regeneration on next `ninja`.** If a generator output references a nonexistent InferMeta/Kernel symbol, it's almost always a YAML ↔ C++ name mismatch.

### Forward / backward execution (eager mode)

Call chain for `paddle.add(x, y)`:

```
ops_api.cc  →  eager_op_function.cc  →  dygraph_functions.cc  →  api.cc  →  PHI Kernel
 (Py-C)       (arg parse, GIL,          (AMP, type promotion,   (KernelKey,
              dist tensor, backend)      GradNode creation)      PrepareData,
                                                                  InferMeta)
```

Backward builds while forward runs: each op that needs grad attaches a `GradNode` via `AutogradMeta`; `Tensor.backward()` does a topo sort over `GradNode`s and calls their `operator()`.

Key data structures (see `paddle/fluid/eager/`):
- `AutogradMeta` — per-Tensor grad metadata: gradient, source `GradNode`, slot/rank.
- `GradNodeBase` — backward node, pure-virtual `operator()`.
- `Edge` — edge to successor `GradNode` (`in_slot_id_`, `in_rank_`).
- `TensorWrapper` — captures forward tensor for use in backward, with inplace version snapshot.
- `GradTensorHolder` — transient 2-D buffer that accumulates grads during backward.

### PHI kernel dispatch

PHI kernels are stored in a `KernelFactory` singleton as `api_name → KernelKeyMap → Kernel`. A `KernelKey` packs `(Backend, DataLayout, DataType)` into a 32-bit hash:

```
bit  31 ──── 20 | 19 ── 12 | 11 ── 8 | 7 ── 0
     Extended    DataType   Layout    Backend
```

Registered via `PD_REGISTER_KERNEL(op_name, BACKEND, LAYOUT, phi::KernelFn, dtype1, dtype2, ...)` in `paddle/phi/kernels/{cpu,gpu,...}/xxx_kernel.{cc,cu}`. The name in the registration **must match** the YAML `kernel.func` field.

### Composite operators (Prim)

~1061 ops are decomposable to ~200 primitive ops for compiler / distributed / new-hardware backends:
- Forward decomposition: `DecompInterface` → `paddle/fluid/primitive/decomp_rule/decomp_rule/composite.h`.
- Backward (VJP): `VjpInterface` / `DecompVjpInterface` → `paddle/fluid/primitive/decomp_rule/decomp_vjp/details.h`.
- `CustomVJP` handles numerically-sensitive ops (sigmoid, log_softmax) with handwritten backward.

### SOT → PIR → CINN (3.0 compiler stack)

`paddle.jit.to_static(net)` (default `full_graph=False`) activates SOT:

1. **SOT** (bytecode dy2st): `python/paddle/jit/sot/` — PEP 523 `eval_frame` callback, `OpcodeExecutor` simulates Python VM at bytecode level, tracks tensors via `Variable`/`Tracker`, emits `StatementIR`. On unsupportable constructs (data-dependent control flow, unsimulated ops, blacklisted calls), falls back to splitting the subgraph — never fails hard.
2. SOT then calls `to_static(full_graph=True)` (AST Transformer path) on the captured SIR to produce a `pir::Program`.
3. **PIR** (`paddle/pir/` + `paddle/fluid/pir/`) applies passes: `ShapeOptimizationPass` (symbolic-shape inference), composite decomposition, standard optimizations (const-fold, DCE).
4. **CINN** (`paddle/cinn/`): `PdOpToCinnOpPass` / `PdOpToDynamicShapeCinnOpPass` map Paddle ops to CINN ops; `add_cinn_pass` fuses into `cinn_op.group`; `OpLower` lowers to AST IR with schedule; `CodeGenCUDA_Dev` emits CUDA source; NVRTC produces a `CUfunction`. `CompilationCache` keys on `FusionInfo` hash so structurally-identical subgraphs reuse kernels.
5. **Execution**: `PirInterpreter` (`paddle/fluid/framework/new_executor/pir_interpreter.cc`) builds per-op `Instruction`s, analyzes stream dependencies (`stream_analyzer.cc`), and schedules via work-queue; CINN kernels are launched through `CinnJitInstruction`.

### Distributed

Three programming models in `python/paddle/distributed/`:
- Manual: `fleet.meta_parallel`.
- Semi-auto dynamic: `ProcessMesh` + `shard_tensor` + SPMD inference.
- Semi-auto static: `auto_parallel.Engine` (PIR-based, global optimization).

SPMD rules (per-op: derive output sharding from input shardings, insert communication on conflict) live in `paddle/phi/infermeta/spmd_rules/`, registered through `rules.h`. Tests at `test/auto_parallel/spmd_rules/`.

## Logging

C++ uses glog. `LOG(INFO/WARNING/ERROR)` for general info; `VLOG(k)` for debug traces. Verbosity conventions:
- level 1: framework
- level 3: operators
- level 5: memory, platform
- level 7: math kernels

Run with `GLOG_vmodule=buddy_allocator=2 GLOG_v=10 python ...` to get fine-grained output.
