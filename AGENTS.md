# AGENTS.md

Scaluq is a high-performance C++/Python quantum circuit simulator built on Kokkos (for portable CPU/GPU parallelism) and nanobind (for Python bindings), supporting multiple precisions (`f64`, `f32`, `f16`, `bf16`), density matrices, noisy/parametric circuits, and batched execution.
Contribution workflow and PR size expectations live in `CONTRIBUTING.md`.

## Review Guidelines

Focus reviews on design judgment, scope discipline, numerical/parallel correctness, and contract consistency.
Do not comment on formatting, stylistic preferences, or issues already caught mechanically by CI (`ninja -C build format` / `.clang-format`, `ninja -C build-tidy clang-tidy` / `.clang-tidy`, `yamllint` / `actionlint`, compiler warnings, line endings, or test failures). If a PR has no meaningful design or correctness concerns, stay concise and avoid inventing minor nits.

### 1. Scope Discipline & Minimal Diff
- **One PR, one concern**: Flag unrelated bug fixes, opportunistic cleanups, or bundled refactors across C++ core (`include/`, `src/`), Python bindings (`python/`), and docs (`doc/`) that should be split into separate PRs. Respect `CONTRIBUTING.md`'s guideline of keeping manual diffs focused (roughly <= 300 lines unless split or pre-aligned).
- **Prefer natural simplification over forced abstraction**: Question new headers, base classes, class-level template parameters, or tiny single-use wrappers whose indirection, compile-time cost, or boilerplate outweighs the duplication they remove.
- **Avoid unnecessary duplication**: Flag copy-pasted gate kernels, density-matrix/batched branches, or nanobind boilerplate that can be unified cleanly via a small compile-time or local parameter without adding runtime cost or hurting clarity.

### 2. Responsibility Boundary (Caller vs. Library & Host vs. Device)
- **Validate once at boundaries; trust preconditions on hot paths**: Enforce structural invariants (qubit index ranges, duplicate target/control qubits, matrix dimensions, batch-size alignment, precision/execution-space compatibility) at public C++ and Python API entry points rather than repeating redundant checks inside Kokkos kernels. Hot paths must avoid runtime rescue branches, implicit allocations, or defensive copies.
- **No silent repair or hidden heuristics**: Reject contract violations explicitly at API boundaries or document them as caller preconditions. Never silently drop invalid qubits, implicitly re-normalize invalid states/matrices, fall back silently across precisions or execution spaces, or insert hidden synchronization; fail loudly or let the caller choose explicitly.
- **Avoid defensive bloat**: Boundary checks should catch realistic caller mistakes and preserve type and memory-space invariants, rather than adding convoluted guards for contrived inputs that belong to caller responsibility.

### 3. API Economy, Safety & Consistency
- **Keep the concept count small**: Before introducing a new public class, gate type, overload family, or mode switch, ask whether the need fits cleanly into an existing abstraction or is speculative (YAGNI).
- **Preserve safe ownership and lifetime invariants**: Scaluq intentionally hides raw pointers from users. Keep public value types and handles self-contained; avoid exposing raw host/device pointers or non-owning views (`Kokkos::View` with `Kokkos::Unmanaged`, spans, raw buffers) that can dangle across lifetimes or cross incompatible memory spaces. While `StateVector`, `StateVectorBatched`, and `DensityMatrix` already expose raw `Kokkos::View` publicly, do not newly expose raw `Kokkos::View`s in public APIs.
- **Preserve symmetry across layers and dimensions**: Keep naming, argument order (e.g., target/control conventions, qubit ordering), error semantics, and behavior consistent across:
  - C++ API (`include/scaluq/`) and Python bindings (`python/binding.cpp`, `python/scaluq/`),
  - `StateVector`, `StateVectorBatched`, and `DensityMatrix`,
  - execution spaces (`ExecutionSpace::Default`, `Host`, `HostSerial`), and
  - enabled floating-point precisions (`F64`, `F32`, `F16`, `BF16`).
  Flag changes that introduce asymmetry across sibling gates, states, operators, or bindings.

### 4. Clean Dependency, Backend & Portability Boundaries
- **Protect the C++ core boundary**: Keep core headers and sources free of mandatory Python/nanobind coupling (isolate any nanobind interop behind `#ifdef SCALUQ_USE_NANOBIND`). Optional backends (`SCALUQ_USE_CUDA`, `SCALUQ_USE_HIP`, `SCALUQ_USE_SYCL`, `SCALUQ_USE_OMP`) and precision flags (`SCALUQ_FLOAT16/32/64`, `SCALUQ_BFLOAT16`) must build cleanly in any valid combination, and static-analysis stubs (`SCALUQ_STATIC_ANALYSIS`, `src/analysis_stubs/`) must not be broken.
- **Use Kokkos abstractions over scattered backend specifics**: Prefer portable Kokkos primitives (`ExecutionSpace`, `MemorySpace`, `KOKKOS_INLINE_FUNCTION`, `Kokkos::Array`, portable math) over scattered `#ifdef` blocks or vendor intrinsics. Isolate genuinely backend-specific optimizations in narrow internal seams.
- **Respect host/device execution boundaries**: Watch for unintended implicit host-device transfers (`Kokkos::deep_copy`), unnecessary `Kokkos::fence()` calls inside hot loops, or host-only constructs (exceptions, dynamic allocations, host STL containers) leaking into device-executable code.
- **Do not intrude on caller environments**: Keep `CMakeLists.txt` and `pyproject.toml` self-contained—avoid unexpected network fetches, global runtime state changes, or opinionated compiler flags imposed on downstream consumers. Preserve cross-platform hygiene (Linux/Windows portability and LF line endings).

### 5. Evidence-Backed Optimization, Precision & Scalability
- **Complexity, state, and instantiations must pay for themselves**: State-vector simulation is often memory-bandwidth bound. Non-trivial optimizations that add persistent state, specialized kernel paths, or extra explicit template instantiations (across `Precision` × `ExecutionSpace` × gate/state kind) must address a real, measured bottleneck without unnecessarily bloating compile times, binary size, or penalizing callers on other paths.
- **Protect parallel scalability and memory access patterns**: Watch for uncoalesced GPU memory access, unnecessary temporary buffer allocations, serial host phases or single-threaded initialization breaking NUMA first-touch placement, and optimizations tuned for one backend or small qubit count that regress on GPU, multi-threaded CPU, large qubit counts, or batched workloads.
- **Guard numerical stability across precisions**: For `F32`, `F16`, and `BF16` paths (and fast-reduction options like `SCALUQ_CUDA_F32_FAST_REDUCTIONS`), check for avoidable overflow/underflow, catastrophic cancellation, or precision loss in reductions (inner products, expectation values, probabilities, normalization), and ensure accumulator types and precision trade-offs are intentional.
- **Explain the "why" behind non-obvious optimizations**: Bit-manipulation indexing tricks, block/tiling kernels (`update_ops_*`), gate fusion heuristics, or backend workarounds should carry a concise comment explaining the underlying bottleneck, constraint, or trade-off rather than restating what the code does.

### 6. User-Centric Documentation
- **Write natural, affirmative prose for current behavior**: Describe current specifications directly and concisely. Flag diff-driven negations (explaining removed behavior instead of current behavior), vague hedging about supported backends or precisions, or internal implementation jargon leaking into user-facing text.
- **Document contracts and trade-offs, not internals**: User-facing docs (`README.md`, `README_ja.md`, `doc/source/tutorials/python/{en,ja}/`, and Python docstrings in `include/scaluq/` `#ifdef SCALUQ_USE_NANOBIND` blocks and `python/binding.cpp`) should explain idiomatic usage, qubit-ordering conventions, execution-space and precision trade-offs, memory footprint expectations, and non-trivial caller preconditions—not internal implementation trivia.
- **Keep C++, Python, stubs, and docs in sync**: Public API, signature, or contract changes should be reflected concisely across C++ headers/comments, `include/scaluq/all.hpp` (including `SCALUQ_OMIT_TEMPLATE`), nanobind bindings/docstrings (`include/scaluq/` `#ifdef SCALUQ_USE_NANOBIND` blocks and `python/binding.cpp`), `python/scaluq/__init__.py`, generated stubs (`python/install_public_stubs.py`), and `doc/` tutorials (including en/ja parity where touched) in the same PR.

### 7. Meaningful, Reproducible Tests
- **Use independent oracles and meaningful tolerances**: Prefer independent references (explicit Eigen/NumPy matrix products, scalar reference loops, analytical identities, unitarity/norm/trace invariants) over comparing paths that share the same internal construction. Keep tolerances tight enough for each precision (`F64`, `F32`, `F16`, `BF16`) to catch real regressions—when a low-precision check cannot assert accuracy meaningfully, skip it explicitly rather than loosening the threshold into a vacuous pass.
- **Make regressions provable and reproducible**: Exercise the actual target path—SIMD lanes, parallel execution, target/control layouts, batched/density-matrix strides, and edge cases (e.g., 0-qubit or empty batches)—at the smallest qubit count and batch size that genuinely trigger it. Fix or log RNG seeds so failures are reproducible rather than flaky.

### 8. Naming & Symbol Economy
- **Follow repository casing and role grammar**:
  - C++: `PascalCase` for types, enums, and template parameters (`StateVector`, `Precision`, `ExecutionSpace`, `Prec`, `Space`); `snake_case` for namespaces (`scaluq`, `scaluq::internal`), functions, methods, and variables; `_snake_case` for class data members (`_n_qubits`, `_dim`, `_raw`, `_angle`); and `SCALUQ_*` for macros.
  - Keep lightweight metadata accessors concise (`n_qubits()`, `dim()`, `phase()`, `angle()`), reserve verbs for operations that compute, allocate, copy, or mutate (`get_amplitudes()`, `get_squared_norm()`, `set_zero_state()`, `update_quantum_state()`), and use consistent domain terms across C++ and Python (do not mix synonyms like `n_qubits` vs. `qubit_count`).
- **Eliminate prefix-colliding and asymmetric siblings**: Never leave one sibling as an unmarked default while extending peers with ad-hoc suffixes when a symmetric naming scheme, overload, or explicit enum/template parameter is cleaner.
- **Scale name length with scope; group internals under `scaluq::internal`**: Keep local indices short and omit context already implied by the enclosing class or namespace. Place internal implementation helpers under `scaluq::internal` rather than flat overly long descriptor chains.
- **Distinguish checked vs. unsafe seams explicitly**: When a helper or accessor skips boundary validation already enforced by its caller, mark that contract consistently with `*_unsafe` (matching `at_unsafe`) rather than mixing unmarked, `unchecked`, and `trusted` conventions.
- **Keep diagnostics, bindings, and docs in sync**: Symbol renames must update exception messages, `include/scaluq/all.hpp`, nanobind bindings/docstrings (`include/scaluq/` and `python/binding.cpp`), `python/scaluq/__init__.py`, and `doc/` in the same change. Delegate mechanical whitespace and lint checks to `.clang-format` and `.clang-tidy`.
