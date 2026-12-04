"""Read-only environment diagnostics for Study 2 reproduction."""

from __future__ import annotations

import os
import platform
import shutil

import psutil


import json
import sys
from importlib.metadata import PackageNotFoundError, version

from .results_index import environment, git


PACKAGES = (
    "capprune",
    "torch",
    "transformers",
    "datasets",
    "numpy",
    "safetensors",
    "huggingface-hub",
    "pyyaml",
    "psutil",
    "pytest",
)


def collect_dependencies() -> dict:
    """Record installed package versions without importing them."""

    dependencies = {}

    for package in PACKAGES:
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None

    return dependencies

def collect_gpu_info() -> dict:
    """Collect CUDA availability and visible GPU properties."""

    result = {
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
        "error": None,
    }

    try:
        import torch

        result["cuda_version"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()

        if not result["cuda_available"]:
            return result

        result["device_count"] = torch.cuda.device_count()

        for index in range(result["device_count"]):
            props = torch.cuda.get_device_properties(index)

            result["devices"].append({
                "index": index,
                "name": props.name,
                "total_memory_gib": round(
                    props.total_memory / (1024 ** 3), 2
                ),
                "compute_capability": f"{props.major}.{props.minor}",
                "multiprocessor_count": props.multi_processor_count,
            })

    except Exception as exc:
        result["error"] = str(exc)

    return result

def collect_system_resources() -> dict:
    """Collect system resources and HPC allocation information."""

    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(os.getcwd())

    return {
        "hostname": platform.node(),
        "logical_cpu_count": os.cpu_count(),
        "total_ram_gib": round(memory.total / (1024 ** 3), 2),
        "available_ram_gib": round(
            memory.available / (1024 ** 3), 2
        ),
        "free_disk_gib": round(disk.free / (1024 ** 3), 2),
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
        },
    }

def collect_environment() -> dict:
    """Collect software and Git information for reproducibility."""

    return {
        "environment": environment(),
        "python_executable": sys.executable,
        "dependencies": collect_dependencies(),
        "gpu_diagnostics": collect_gpu_info(),
        "system_resources": collect_system_resources(),
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "status": git("status", "--porcelain"),
        },
    }


if __name__ == "__main__":
    print(json.dumps(collect_environment(), indent=2))