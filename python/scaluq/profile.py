"""Calibrate host OpenMP dispatch with python -m scaluq.profile."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import scaluq as sq

from .scaluq_core import _profile_cache_path

_KINDS = ("StateVector", "StateVectorBatched")
_COMPLEX_BYTES = {"f64": 16, "f32": 8, "f16": 4, "bf16": 4}


def _crossover(points):
    """Fit one split to (bytes, serial / parallel time), charging 5% for switching."""
    # Minimize total log runtime (equal relative weights). Moving the split past a
    # point replaces the challenger's cost with the incumbent's. Prefer later ties.
    points = sorted(points)
    cost = best = 0.0
    split = 0
    for i, (_, ratio) in enumerate(points):
        cost += math.log(ratio / 1.05)
        if cost <= best:
            best, split = cost, i + 1
    if split == 0:
        return 0
    if split == len(points):
        return points[-1][0] + 1
    return points[split][0]


def _stats(samples, niter):
    median = statistics.median(samples)
    q1, _, q3 = statistics.quantiles(samples, method="inclusive")
    return dict(
        niter=niter,
        samples_ns=samples,
        median_ns=median,
        q1_ns=q1,
        q3_ns=q3,
        relative_iqr=(q3 - q1) / median,
    )


def _sample(run, niter, scratch):
    sq.synchronize()
    if scratch is None:
        start = perf_counter_ns()
        for _ in range(niter):
            run()
        sq.synchronize()
        return perf_counter_ns() - start

    # Read every cache line outside each timed circuit. An inner warm loop here
    # would dilute cold starts. This targets the CPU LLC only.
    total = 0
    for _ in range(niter):
        scratch.find(b"\x00")
        start = perf_counter_ns()
        run()
        sq.synchronize()
        total += perf_counter_ns() - start
    return total


def _calibrate(measure, target_ns, max_iters=100_000):
    niter = 1
    while True:
        start = perf_counter_ns()
        elapsed = max(1, measure(niter))
        wall = max(1, perf_counter_ns() - start)
        # Limit predicted wall time including cache eviction. One circuit is
        # always the minimum even when it alone exceeds the budget.
        cap = min(max_iters, 5 * target_ns * niter // wall)
        if elapsed >= target_ns or niter >= cap:
            return niter
        niter = min(cap, niter * 16, math.ceil(niter * target_ns * 1.1 / elapsed))


def _measure(run, samples, target_ns, scratch):
    def measure(name, count):
        # Override outside the timed region, including during warmup and pilots.
        sq.set_host_parallel_threshold_bytes(2**64 - 1 if name == "host_fallback" else 0)
        return _sample(run, count, scratch)

    previous = sq.get_host_parallel_threshold_bytes()
    try:
        names = ("host_fallback", "host")
        for name in names:
            measure(name, 1)
        counts = {name: _calibrate(lambda n: measure(name, n), target_ns) for name in names}
        results = {name: [] for name in names}
        for i in range(samples):
            offset = i % len(names)
            for name in names[offset:] + names[:offset]:
                elapsed = measure(name, counts[name])
                results[name].append(elapsed / counts[name])
        return {name: _stats(values, counts[name]) for name, values in results.items()}
    finally:
        sq.set_host_parallel_threshold_bytes(previous)


def _benchmark(kind, precision, n, args, scratch):
    circuit = sq.Circuit(precision=precision)
    for i in range(n):
        circuit.add_gate(sq.gate.RX(i, 0.37, precision=precision))
        circuit.add_gate(sq.gate.RZ(i, 0.21, precision=precision))
        circuit.add_gate(sq.gate.Ecr(i, (i + 1) % n, precision=precision))

    space = "default" if sq.get_default_execution_space() == "host" else "host"
    shape = (args.batch_size, n) if kind == "StateVectorBatched" else (n,)
    state = getattr(sq, kind)(*shape, precision=precision, space=space)
    params = {}

    def run():
        circuit.update_quantum_state(state, params, 0)

    return _measure(run, args.samples, args.target_ms * 1_000_000, scratch)


def _fit(timings):
    # Multiple precisions or batches can have the same footprint. Pool ratios
    # before fitting so the split cannot fall between equal byte counts.
    ratios = {}
    for row in timings:
        times = row["times"]
        ratio = times["host_fallback"]["median_ns"] / times["host"]["median_ns"]
        ratios.setdefault(row["bytes"], []).append(ratio)
    return _crossover([(size, statistics.median(rs)) for size, rs in ratios.items()])


def _plot(timings, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    series = {}
    for row in timings:
        for space, stats in row["times"].items():
            key = f"{row['kind']} {row['precision']} {space}"
            series.setdefault(key, []).append((row["n_qubits"], stats["median_ns"]))
    for label, points in series.items():
        ax.semilogy(*zip(*points), marker=".", label=label)
    ax.set(xlabel="Qubits", ylabel="Median ns per circuit")
    ax.legend()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--show", action="store_true", help="Show the active profile and exit")
    actions.add_argument("--clear", action="store_true", help="Remove the current cache and exit")
    parser.add_argument(
        "--precision",
        nargs="+",
        choices=sq.get_available_precisions(),
        default=[sq._DEFAULT_PRECISION],
    )
    parser.add_argument("--kind", nargs="+", choices=_KINDS, default=["StateVector"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-nqubits", type=int, default=4)
    parser.add_argument("--max-nqubits", type=int, default=20)
    parser.add_argument(
        "--max-state-mib",
        type=int,
        default=128,
        help="Skip larger logical states (limit per candidate)",
    )
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument(
        "--scratch-mib",
        type=int,
        default=128,
        help="Cold CPU cache eviction buffer, choose larger than LLC",
    )
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--target-ms", type=int, default=25)
    parser.add_argument("--output", type=Path, help="Write here instead of the cache")
    parser.add_argument("--plot", type=Path, help="Optional plot filename (requires matplotlib)")
    args = parser.parse_args(argv)
    cache = _profile_cache_path()
    info = sq.get_profile_info()
    if args.show:
        print(f"Default backend: {info['default_backend']}")
        print(f"Host threads: {info['omp_threads']}")
        print(f"Profile source: {info['source']}")
        print(f"Profile path: {info['path'] or '(none)'}")
        print(f"Host parallel threshold: {info['host_parallel_threshold_bytes']} bytes")
        print(f"Threshold source: {info['threshold_source']}")
        print(f"Cache path: {cache if cache != Path() else '(unavailable)'}")
        return
    if args.clear:
        if cache != Path():
            cache.unlink(missing_ok=True)
            print(f"Cleared cache: {cache}")
        return
    if args.output is None:
        if cache == Path():
            parser.error("No cache directory available, specify --output PATH")
        args.output = cache
    if not 2 <= args.min_nqubits <= args.max_nqubits < 64:
        parser.error("Require 2 <= min-nqubits <= max-nqubits < 64")
    if args.samples < 7 or args.samples % 2 == 0:
        parser.error("Choose an odd number of samples >= 7")
    if min(args.target_ms, args.max_state_mib, args.scratch_mib, args.batch_size) < 1:
        parser.error("Durations, sizes and memory limits must be positive")

    scratch = bytearray(b"\x01") * (args.scratch_mib << 20) if args.cache_mode == "cold" else None
    timings = []
    for kind in dict.fromkeys(args.kind):
        batch = args.batch_size if kind == "StateVectorBatched" else 1
        for precision in dict.fromkeys(args.precision):
            for n in range(args.min_nqubits, args.max_nqubits + 1):
                size = batch * (1 << n) * _COMPLEX_BYTES[precision]
                if size >= 2**64 or size > args.max_state_mib << 20:
                    print(f"Skipping {kind} {precision} from {n} qubits (state size limit)")
                    break
                print(f"Measuring {kind} {precision} at {n} qubits", flush=True)
                times = _benchmark(kind, precision, n, args, scratch)
                timings.append(
                    dict(kind=kind, precision=precision, n_qubits=n, bytes=size, times=times)
                )
    if not timings:
        parser.error("No states fit the size limit")
    settings = {
        k: v for k, v in vars(args).items() if k not in ("output", "plot", "show", "clear")
    }
    settings["circuit"] = "RX(0.37), RZ(0.21), Ecr to next qubit in ring"
    profile = dict(
        schema_version=1,
        environment={key: info[key] for key in ("default_backend", "omp_threads")},
        host_parallel_threshold_bytes=_fit(timings),
        measurement=settings,
        timings=timings,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(
        "w", dir=args.output.parent, delete=False, encoding="utf-8", newline="\n"
    )
    try:
        with out:
            json.dump(profile, out, indent=2)
            out.write("\n")
        os.replace(out.name, args.output)
    finally:
        Path(out.name).unlink(missing_ok=True)
    print(f"Saved {args.output}")
    if args.plot:
        _plot(timings, args.plot)


if __name__ == "__main__":
    main()
