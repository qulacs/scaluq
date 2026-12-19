import json
import os
import subprocess
import sys

import pytest
import scaluq as sq
from scaluq.profile import _profile_cache_path


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD", raising=False)
    info = sq.get_profile_info()
    yield {
        "schema_version": 1,
        "environment": {key: info[key] for key in ("default_backend", "omp_threads")},
        "host_parallel_threshold_bytes": 73,
    }
    sq.reset_profile()


def test_lifecycle(tmp_path, profile, monkeypatch):
    path = tmp_path / "\u8a2d\u5b9a.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(TypeError):
        sq.initialize(path)
    sq.load_profile(path)
    info = sq.get_profile_info()
    assert info == dict(
        profile["environment"],
        source="explicit",
        path=str(path),
        host_parallel_threshold_bytes=73,
        threshold_source="profile",
    )
    info["source"] = "changed"
    assert sq.get_profile_info()["source"] == "explicit"

    monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", "0")
    sq.load_profile(str(path))
    assert sq.get_host_parallel_threshold_bytes() == 0
    assert sq.get_profile_info()["threshold_source"] == "env"
    sq.set_host_parallel_threshold_bytes(42)
    sq.initialize()
    assert sq.get_host_parallel_threshold_bytes() == 42
    assert sq.get_profile_info()["threshold_source"] == "manual"
    sq.reset_profile()
    assert sq.get_profile_info() == dict(
        profile["environment"],
        source="default",
        path="",
        host_parallel_threshold_bytes=65536,
        threshold_source="default",
    )
    monkeypatch.delenv("SCALUQ_HOST_PARALLEL_THRESHOLD")
    sq.set_host_parallel_threshold_bytes(0)
    sq.load_profile(path)
    assert sq.get_host_parallel_threshold_bytes() == 73


def test_bad_replacement(tmp_path, profile, monkeypatch):
    path = tmp_path / "active.json"
    path.write_text(json.dumps(profile))
    sq.load_profile(path)
    sq.set_host_parallel_threshold_bytes(123)
    previous = sq.get_profile_info()
    bad = tmp_path / "bad.json"
    with pytest.raises(RuntimeError):
        sq.load_profile(bad)
    assert sq.get_profile_info() == previous
    missing = profile.copy()
    del missing["host_parallel_threshold_bytes"]
    for text in ("{", json.dumps(missing), json.dumps(dict(profile, schema_version=2))):
        bad.write_text(text)
        with pytest.raises(ValueError):
            sq.load_profile(bad)
        assert sq.get_profile_info() == previous
    for value in ("-1", "42x", str(2**64)):
        monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", value)
        with pytest.raises(ValueError, match="unsigned bytes"):
            sq.load_profile(path)
        assert sq.get_profile_info() == previous


@pytest.mark.parametrize("key", ["default_backend", "omp_threads"])
def test_mismatch(tmp_path, profile, key):
    profile["environment"][key] = "other" if key == "default_backend" else 0
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match=key):
        sq.load_profile(path)


@pytest.mark.parametrize("value", [-1, 1.5, 2**64, False, None])
def test_invalid_bytes(tmp_path, profile, value):
    profile["host_parallel_threshold_bytes"] = value
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        sq.load_profile(path)


def test_discovery(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("SCALUQ_PROFILE", raising=False)
    cache = _profile_cache_path()
    env = profile["environment"]
    assert cache.parent.parent == tmp_path / "scaluq" / "profiles" / "v1"
    assert cache.name == f"{env['default_backend']}-omp{env['omp_threads']}.json"
    cache.parent.mkdir(parents=True)
    override = tmp_path / "other.json"

    def start(source, threshold_source, value, path="", warnings=0):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, scaluq as s; s.initialize(); "
                "print(json.dumps(s.get_profile_info()))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(result.stdout) == dict(
            env, source=source, path=str(path), threshold_source=threshold_source,
            host_parallel_threshold_bytes=value,
        )
        assert result.stderr.count("ignoring profile") == warnings

    start("default", "default", 65536)
    cache.write_text("{")
    start("default", "default", 65536, warnings=1)
    cache.write_text(json.dumps(dict(profile, schema_version=2)))
    start("default", "default", 65536, warnings=1)
    cache.write_text(json.dumps(profile))
    start("cache", "profile", 73, cache)
    monkeypatch.setenv("SCALUQ_PROFILE", str(override))
    start("default", "default", 65536, warnings=1)
    override.write_text(json.dumps(dict(profile, host_parallel_threshold_bytes=99)))
    start("env", "profile", 99, override)
    monkeypatch.setenv("SCALUQ_PROFILE", "none")
    start("disabled", "default", 65536)
    monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", "8")
    start("disabled", "env", 8)
    monkeypatch.delenv("SCALUQ_PROFILE")
    start("cache", "env", 8, cache)


def test_invalid_threshold_on_import(monkeypatch):
    monkeypatch.setenv("SCALUQ_HOST_PARALLEL_THRESHOLD", "-1")
    result = subprocess.run(
        [sys.executable, "-c", "import scaluq"], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "SCALUQ_HOST_PARALLEL_THRESHOLD expects unsigned bytes" in result.stderr


@pytest.mark.skipif(os.name == "nt", reason="Unix cache layout")
def test_home_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".cache" / "scaluq" / "profiles" / "v1"
    assert _profile_cache_path().parent.parent == root


@pytest.mark.parametrize("threshold", [0, 2**64 - 1])
def test_host_controlled_gate(profile, threshold):
    sq.set_host_parallel_threshold_bytes(threshold)
    space = "default" if sq.get_default_execution_space() == "host" else "host"
    state = sq.StateVector(5, space=space)
    sq.gate.X(1).update_quantum_state(state)
    sq.gate.CX(1, 4).update_quantum_state(state)
    assert state.get_amplitude_at(18) == 1
