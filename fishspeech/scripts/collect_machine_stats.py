#!/usr/bin/env python3
"""
Coleta informações do ambiente para relatório de experimento (mestrado):
GPU, driver, CPU, RAM, SO, PyTorch, CUDA, versões relevantes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


def nvidia_gpus() -> list[dict]:
    code, out, err = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version,cuda_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0 or not out:
        return [{"error": err or "nvidia-smi indisponível"}]
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        rows.append(
            {
                "index": parts[0],
                "name": parts[1],
                "memory_total_mib": parts[2],
                "memory_free_mib": parts[3],
                "driver_version": parts[4],
                "cuda_version_reported": parts[5],
            }
        )
    return rows or [{"raw": out}]


def linux_meminfo() -> dict:
    mi = Path("/proc/meminfo")
    if not mi.is_file():
        return {}
    out = {}
    for ln in mi.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip()
    return {
        k: out.get(k)
        for k in ("MemTotal", "MemAvailable", "SwapTotal") if out.get(k)
    }


def try_torch_versions() -> dict:
    info: dict = {"python": sys.version.split()[0]}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_compile"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            names = []
            for i in range(torch.cuda.device_count()):
                names.append(torch.cuda.get_device_name(i))
            info["cuda_device_names"] = names
    except ImportError as e:
        info["torch_note"] = f"não instalado neste interpreter: {e}"
    return info


def hostname() -> str:
    code, out, _ = _run(["hostname"])
    return out if code == 0 else platform.node()


def docker_cgroup_v2() -> str | None:
    p = Path("/proc/1/cgroup")
    if not p.is_file():
        return None
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "docker" in txt or "containerd" in txt:
        return "provável container Linux"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    print("[machine_profile] a recolher SO / RAM / nvidia-smi / PyTorch…", flush=True)

    data = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "locale_reporting": "pt-BR",
        "system": {
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "hostname": hostname(),
            "container_hint": docker_cgroup_v2(),
        },
        "cpu": {
            "logical_cores": os.cpu_count(),
        },
        "memory": linux_meminfo()
        if platform.system() == "Linux"
        else {"note": "Memória detalhada só em /proc no Linux; use os utilitários do SO no host."},
        "nvidia_smi": nvidia_gpus(),
        "pytorch": try_torch_versions(),
        "env_relevant": {
            k: os.environ.get(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
                "HF_HOME",
                "HF_TOKEN",
            )
            if os.environ.get(k)
        },
    }
    # Não persistir token completo
    if data["env_relevant"].get("HF_TOKEN"):
        t = data["env_relevant"]["HF_TOKEN"]
        data["env_relevant"]["HF_TOKEN"] = f"definido (len={len(t)})"

    print("[machine_profile] a gravar JSON e imprimir resumo…", flush=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    print(f"[machine_profile] concluído → {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
