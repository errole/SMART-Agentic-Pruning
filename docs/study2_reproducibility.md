# Study 2: Environment Diagnostics and Reproducibility

## Objective

Provide a standalone environment diagnostic utility to support cross-platform reproduction of Study 2 across local development environments and HPC systems.

Development branch: `research/study2-reproducibility`

Base commit: `71576eb`

## Implementation

The diagnostic utility is implemented in `capprune/study2_preflight.py`.

It collects:

- Python version and executable path.
- Installed dependency versions.
- Operating system information.
- CUDA availability and PyTorch CUDA version.
- Visible GPU properties, memory capacity and compute capability.
- System memory, CPU count and filesystem capacity.
- Slurm environment variables.
- Git commit, branch and working-tree status.

The utility is read-only and does not load models, modify registered configurations, access sealed evaluation data or execute confirmation experiments.

## Usage

From the repository root, run:

```bash
python -m capprune.study2_preflight
```

The utility produces a structured JSON report for environment inspection and comparison.

## Local Validation — December 4, 2026

| Component        | Version    |
| ---------------- | ---------- |
| Operating system | Windows 11 |
| Python           | 3.12.10    |
| PyTorch          | 2.15.0+cpu |
| Transformers     | 5.26.0     |
| NumPy            | 2.5.5      |
| Pytest           | 9.2.0      |

Seven new unit tests cover dependency collection, missing dependencies, CPU-only execution, simulated GPU properties, CUDA initialization failures and local/Slurm environment detection.

Combined regression testing:

```bash
python -m pytest tests/test_study2_confirm.py tests/test_study2_preflight.py -v
```

Results:

- Existing confirmation tests: 14 passed.
- New diagnostic tests: 7 passed.
- Total: 21 passed.
- Execution time: 80.38 seconds.

## NYU HPC Preliminary Setup

The following infrastructure checks were completed on December 4, 2026:

- Successfully allocated an NVIDIA A100-SXM4-40GB GPU.
- Verified GPU availability using `nvidia-smi`.
- Verified GPU visibility inside Singularity.
- Selected the CUDA 12.9.1 container with Ubuntu 24.04.2.
- Created a 15 GB writable ext3 overlay in scratch storage.
- Verified overlay filesystem integrity using `e2fsck -fn`.

The GPU session was released to conserve computational resources.

## Limitations and Pending Work

- Installation of Python 3.12 and CUDA-enabled PyTorch on HPC.
- Execution of the diagnostic utility on actual GPU hardware.
- Comparison of HPC and original experimental environments.
- Cross-hardware pruning-mask reproducibility assessment.

System resource measurements do not necessarily represent individual Slurm allocation limits or storage quotas. Simulated GPU tests do not establish actual CUDA compatibility or numerical equivalence across GPU architectures.

No registered experimental conditions or confirmation results have been modified.
