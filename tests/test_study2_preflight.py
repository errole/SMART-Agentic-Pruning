"""Tests for Study 2 environment diagnostics."""

import sys
from types import SimpleNamespace
from importlib.metadata import PackageNotFoundError

from capprune import study2_preflight as pf


def test_collect_dependencies_records_versions(monkeypatch):
    monkeypatch.setattr(
        pf, "version", lambda package: "1.2.3"
    )

    result = pf.collect_dependencies()

    assert set(result) == set(pf.PACKAGES)
    assert all(
        value == "1.2.3" for value in result.values()
    )


def test_collect_dependencies_handles_missing_package(monkeypatch):
    def fake_version(package):
        if package == "torch":
            raise PackageNotFoundError(package)

        return "1.2.3"

    monkeypatch.setattr(pf, "version", fake_version)

    result = pf.collect_dependencies()

    assert result["torch"] is None
    assert result["numpy"] == "1.2.3"


def test_gpu_diagnostics_cpu_only(monkeypatch):
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(
            is_available=lambda: False
        ),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    result = pf.collect_gpu_info()

    assert result["cuda_available"] is False
    assert result["cuda_version"] is None
    assert result["device_count"] == 0
    assert result["devices"] == []
    assert result["error"] is None


def test_gpu_diagnostics_a100(monkeypatch):
    properties = SimpleNamespace(
        name="NVIDIA A100-SXM4-40GB",
        total_memory=40 * 1024 ** 3,
        major=8,
        minor=0,
        multi_processor_count=108,
    )

    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda index: properties,
        ),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    result = pf.collect_gpu_info()

    assert result["cuda_available"] is True
    assert result["cuda_version"] == "12.8"
    assert result["device_count"] == 1

    device = result["devices"][0]

    assert device["name"] == "NVIDIA A100-SXM4-40GB"
    assert device["total_memory_gib"] == 40.0
    assert device["compute_capability"] == "8.0"
    assert device["multiprocessor_count"] == 108
    assert result["error"] is None


def test_gpu_diagnostics_handles_cuda_failure(monkeypatch):
    def failing_cuda():
        raise RuntimeError("CUDA initialization failed")

    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=failing_cuda
        ),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    result = pf.collect_gpu_info()

    assert result["cuda_available"] is False
    assert result["error"] == "CUDA initialization failed"

def test_system_resources_local_environment(monkeypatch):
    variables = (
        "SLURM_JOB_ID",
        "SLURM_JOB_PARTITION",
        "SLURM_CPUS_PER_TASK",
        "CUDA_VISIBLE_DEVICES",
    )

    for variable in variables:
        monkeypatch.delenv(variable, raising=False)

    result = pf.collect_system_resources()

    assert result["total_ram_gib"] > 0
    assert result["available_ram_gib"] >= 0
    assert result["free_disk_gib"] >= 0

    assert all(
        value is None
        for value in result["slurm"].values()
    )


def test_system_resources_slurm_environment(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "57388")
    monkeypatch.setenv(
        "SLURM_JOB_PARTITION", "c12m85-a100-1"
    )
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    result = pf.collect_system_resources()

    assert result["slurm"] == {
        "job_id": "57388",
        "partition": "c12m85-a100-1",
        "cpus_per_task": "12",
        "cuda_visible_devices": "0",
    }