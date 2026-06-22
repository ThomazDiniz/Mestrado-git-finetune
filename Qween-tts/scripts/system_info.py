import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone


def _run(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (p.stdout or "") + (p.stderr or "")
        return out.strip()
    except Exception as e:
        return f"<failed to run {cmd!r}: {e}>"


def main() -> int:
    info: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "torch": None,
        "nvidia_smi": None,
    }

    try:
        import torch  # type: ignore

        info["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "devices": [],
        }
        if torch.cuda.is_available():
            devices = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                devices.append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
            info["torch"]["devices"] = devices
    except Exception as e:
        info["torch"] = {"error": str(e)}

    info["nvidia_smi"] = _run(["nvidia-smi"])

    print("=== SYSTEM_INFO_JSON ===")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("=== SYSTEM_INFO_JSON_END ===")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("system_info")
    raise SystemExit(main_guard(main, "system_info"))

