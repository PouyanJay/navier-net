"""Where a training step's time goes on the H100: a few minutes, no run is changed.

Continues a copy of ghost14-15-s0's final save (in the container's /tmp, never written back to
the volume) with ghost15's part-2 settings:
  pass A: 20 steps as they run in production, with the GPU's utilisation sampled once a second;
  pass B: 10 steps under cProfile with CUDA_LAUNCH_BLOCKING=1, so time lands on the call that
          spends it.

usage, from the repository root:  modal run <this file> [--extra "more overrides"] [--tag name]
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(".")
HERE = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/navier-net"
DATASET = "Series-1-w300"
SOURCE_RUN = "ghost14-15-s0"
CPUS = 4

app = modal.App("navier-net-profile")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.0",
        "numpy>=1.24",
        "scipy>=1.10",
        "opencv-python-headless>=4.8",
        "pillow>=10.0",
        "matplotlib>=3.7",
        "hydra-core>=1.3",
        "omegaconf>=2.3",
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            "NAVIERNET_CONFIG_DIR": f"{REMOTE_ROOT}/configs",
            "OMP_NUM_THREADS": str(CPUS),
        }
    )
    .add_local_dir(REPO / "src", f"{REMOTE_ROOT}/src")
    .add_local_dir(REPO / "configs", f"{REMOTE_ROOT}/configs")
    .add_local_file(
        REPO / "data" / "processed" / DATASET / "tensors.npz",
        f"{REMOTE_ROOT}/data/processed/{DATASET}/tensors.npz",
    )
    .add_local_file(
        REPO / "data" / "processed" / DATASET / "outline.npz",
        f"{REMOTE_ROOT}/data/processed/{DATASET}/outline.npz",
    )
)
volume = modal.Volume.from_name("navier-net-outputs")
OUTPUTS = f"{REMOTE_ROOT}/outputs"


def _command(work: str, steps: int, overrides: list[str], profile: str | None) -> list[str]:
    head = [sys.executable]
    if profile:
        head += ["-m", "cProfile", "-o", profile]
    return [
        *head,
        "-m",
        "naviernet.cli",
        f"paths.root={REMOTE_ROOT}",
        f"dataset={DATASET}",
        "model=trusted",
        "training=trusted",
        "training.seed=0",
        "training.device=cuda",
        *overrides,
        f"training.steps={steps}",
        "training.log_chunk_residuals=false",
        "training.checkpoint_every=0",
        f"paths.output_dir={work}",
        "run_name=profile",
        "stage=train",
    ]


PASS_LIMIT_S = 240  # a pass that has not finished by then is killed and its log returned


@app.function(image=image, gpu="H100", cpu=CPUS, memory=8192, timeout=900, volumes={OUTPUTS: volume})
def profile(overrides: str) -> dict:
    import shutil

    import torch

    extra = overrides.split()
    out = {"gpu": torch.cuda.get_device_name(0), "cpus": os.cpu_count()}
    out["cpu_model"] = subprocess.run(
        "grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True
    ).stdout.strip()
    print(out, flush=True)
    # A: as in production. B: under cProfile, every GPU call waited for. C: on a small
    # instant grid, whose solves are all met within a few steps.
    grid = ["training.instant_grid=64", "training.log_every=20"]
    passes = (
        ("D", 80, grid, False),  # production cadence of logging, solves all met after ~20 steps
        ("E", 50, grid, True),
    )
    for name, steps, more, profiled in passes:
        work = f"/tmp/prof{name}"
        os.makedirs(f"{work}/checkpoints")
        shutil.copyfile(f"{OUTPUTS}/{SOURCE_RUN}/checkpoints/ckpt.pt", f"{work}/checkpoints/ckpt.pt")
        env = dict(os.environ)
        sampler = None
        if profiled:
            env["CUDA_LAUNCH_BLOCKING"] = "1"
        else:
            sampler = subprocess.Popen(
                "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 1 "
                f"> {work}/gpu.txt",
                shell=True,
            )
        stats = f"{work}/prof.out" if profiled else None
        print(f"== pass {name}", flush=True)
        with open(f"{work}/log.txt", "w") as log:
            try:
                subprocess.run(
                    _command(work, steps, [*extra, *more], stats),
                    cwd=REMOTE_ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=PASS_LIMIT_S,
                )
            except subprocess.TimeoutExpired:
                print(f"pass {name} killed at {PASS_LIMIT_S} s", flush=True)
        if sampler is not None:
            sampler.terminate()
            out[f"gpu_samples{name}"] = Path(f"{work}/gpu.txt").read_text()
        out[f"log{name}"] = Path(f"{work}/log.txt").read_text()
        print(out[f"log{name}"][-1500:], flush=True)
        if stats and os.path.exists(stats):
            out[f"stats{name}"] = Path(stats).read_bytes()
    return out


@app.local_entrypoint()
def main(extra: str = "", tag: str = "h100") -> None:
    base = (HERE.parent / "overrides_part2.txt").read_text().split()
    base = [o for o in base if not o.startswith("training.steps=")]
    result = profile.remote(" ".join([*base, *extra.split()]))
    target = HERE / f"gpu_{tag}"
    target.mkdir(exist_ok=True)
    for key, value in result.items():
        if isinstance(value, bytes):
            (target / f"{key}.out").write_bytes(value)
        else:
            (target / f"{key}.txt").write_text(str(value))
    print(result["gpu"], "|", result["cpus"], "cpus |", result["cpu_model"])
    print(f"saved to {target}")
