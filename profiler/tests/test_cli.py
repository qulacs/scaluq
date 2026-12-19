import json
from unittest.mock import Mock

import pytest
import scaluq as sq
from scaluq import profile


def test_monotonic_fit():
    # One noisy win at 16, then a sustained crossover at 64.
    points = [(8, 0.5), (16, 1.1), (32, 0.6), (64, 1.5), (128, 2.2)]
    assert profile._crossover(points) == 64
    assert profile._crossover([(8, 1.04)]) > 8
    assert profile._crossover([(8, 1.1)]) == 0


def test_fit_pools_duplicate_sizes():
    rows = [
        dict(
            bytes=size,
            times={
                "host": {"median_ns": 10},
                "host_fallback": {"median_ns": serial},
            },
        )
        for size, serial in [(16, 3), (32, 14), (32, 1), (32, 15), (64, 20)]
    ]
    assert profile._fit(rows) == 32


def test_calibration(monkeypatch):
    monkeypatch.setattr(profile, "perf_counter_ns", lambda: 0)
    assert profile._calibrate(lambda n: n * 100, 1000) == 11
    assert profile._calibrate(lambda n: n * 1100, 1000) == 1
    assert profile._calibrate(lambda n: n, 1000, max_iters=20) == 20
    monkeypatch.setattr(profile, "perf_counter_ns", iter([0, 10000]).__next__)
    assert profile._calibrate(lambda n: n, 1000) == 1


@pytest.mark.parametrize("cold", [True, False])
def test_timing_boundaries(monkeypatch, cold):
    events = []
    monkeypatch.setattr(sq, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(profile, "perf_counter_ns", lambda: events.append("clock") or len(events))
    scratch = Mock()
    scratch.find.side_effect = lambda value: events.append("evict")
    elapsed = profile._sample(lambda: events.append("run"), 2, scratch if cold else None)
    if cold:
        assert events == ["sync"] + ["evict", "clock", "run", "sync", "clock"] * 2
        assert elapsed == 6
    else:
        assert events == ["sync", "clock", "run", "run", "sync", "clock"]
        assert elapsed == 4


def test_interleaving_and_restore(monkeypatch):
    previous = sq.get_host_parallel_threshold_bytes()
    events = []
    monkeypatch.setattr(profile, "_calibrate", lambda measure, target: 3)

    def sample(run, n, scratch):
        events.append(sq.get_host_parallel_threshold_bytes())
        return n

    monkeypatch.setattr(profile, "_sample", sample)
    stats = profile._measure(Mock(), 3, 1000, None)
    serial = 2**64 - 1
    assert events == [serial, 0, serial, 0, 0, serial, serial, 0]
    assert stats["host"]["niter"] == 3
    assert stats["host"]["median_ns"] == 1
    assert stats["host"]["relative_iqr"] == 0
    assert sq.get_host_parallel_threshold_bytes() == previous


@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_run_benchmark(tmp_path, mode, monkeypatch):
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    path = tmp_path / "profile.json"
    profile.main(
        [
            "--cache-mode",
            mode,
            "--scratch-mib",
            "1",
            "--kind",
            "StateVector",
            "StateVectorBatched",
            "--min-nqubits",
            "2",
            "--max-nqubits",
            "2",
            "--samples",
            "7",
            "--target-ms",
            "1",
            "--output",
            str(path),
        ]
    )
    result = json.loads(path.read_text())
    assert result["schema_version"] == 1
    assert len(result["timings"]) == 2
    assert "thresholds" not in result
    for row in result["timings"]:
        assert set(row["times"]) == {"host_fallback", "host"}
        for timing in row["times"].values():
            assert len(timing["samples_ns"]) == 7
            assert timing["q1_ns"] <= timing["median_ns"] <= timing["q3_ns"]
    assert result["timings"][1]["bytes"] == 8 * result["timings"][0]["bytes"]
    assert result["measurement"]["cache_mode"] == mode
    try:
        sq.load_profile(path)
        assert sq.get_host_parallel_threshold_bytes() == result["host_parallel_threshold_bytes"]
    finally:
        sq.reset_profile()


def test_show_and_clear(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cache = profile._profile_cache_path()
    cache.parent.mkdir(parents=True)
    other = cache.with_name("other-omp3.json")
    explicit = tmp_path / "explicit.json"
    for path in (cache, other, explicit):
        path.write_text("keep")
    monkeypatch.setenv("SCALUQ_PROFILE", str(explicit))
    monkeypatch.setattr(profile, "_benchmark", Mock(side_effect=AssertionError))
    profile.main(["--show"])
    output = capsys.readouterr().out
    assert str(cache) in output
    info = sq.get_profile_info()
    assert f"Profile source: {info['source']}" in output
    assert f"Threshold source: {info['threshold_source']}" in output
    assert f"{info['host_parallel_threshold_bytes']} bytes" in output
    assert cache.read_text() == "keep"

    profile.main(["--clear"])
    profile.main(["--clear"])
    assert not cache.exists()
    assert other.read_text() == explicit.read_text() == "keep"


def test_atomic_cache_update(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cache = profile._profile_cache_path()
    cache.parent.mkdir(parents=True)
    cache.write_text("old")
    times = {"host_fallback": {"median_ns": 2}, "host": {"median_ns": 1}}
    monkeypatch.setattr(profile, "_benchmark", Mock(return_value=times))
    with monkeypatch.context() as ctx:
        ctx.setattr(profile.os, "replace", Mock(side_effect=OSError))
        with pytest.raises(OSError):
            profile.main([])
        assert cache.read_text() == "old"
        assert list(cache.parent.iterdir()) == [cache]
    profile.main([])
    result = json.loads(cache.read_text())
    assert result["measurement"]["target_ms"] == 25
    assert result["measurement"]["samples"] == 9
    assert result["host_parallel_threshold_bytes"] == 0


@pytest.mark.parametrize("args", [["--samples", "8"], ["--show", "--clear"], ["--target-ms", "0"]])
def test_invalid_options(args):
    with pytest.raises(SystemExit, match="2"):
        profile.main(args)
