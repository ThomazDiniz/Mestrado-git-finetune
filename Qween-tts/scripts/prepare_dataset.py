import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Iterable

import soundfile as sf

from logutil import log, phase


ID_RE = re.compile(r"segment_(\d+)$")


@dataclass
class Row:
    seg_id: str
    text: str


def read_metadata(path: str) -> Iterable[Row]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format observed: segment_0|text...
            parts = line.split("|", 1)
            if len(parts) != 2:
                raise ValueError(f"Unexpected metadata line (no '|'): {line[:200]}")
            yield Row(seg_id=parts[0].strip(), text=parts[1].strip())


def seg_index(seg_id: str) -> int | None:
    m = ID_RE.match(seg_id)
    if not m:
        return None
    return int(m.group(1))


def load_durations(duration_json_path: str) -> list[float] | None:
    try:
        with open(duration_json_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and isinstance(obj.get("duration"), list):
            return [float(x) for x in obj["duration"]]
    except Exception:
        return None
    return None


def ensure_24k_wav(in_wav: str, out_wav: str) -> None:
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    # Use ffmpeg for resampling. If input is already 24k, ffmpeg is still deterministic.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        in_wav,
        "-ac",
        "1",
        "-ar",
        "24000",
        out_wav,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {in_wav}: {(p.stderr or p.stdout).strip()}")


def is_24k_mono(wav_path: str) -> bool:
    try:
        info = sf.info(wav_path)
        return int(info.samplerate) == 24000 and int(info.channels) == 1
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--raw_jsonl", required=True)
    ap.add_argument("--ref_id", default="segment_0")
    ap.add_argument("--log_every_n", type=int, default=2000, help="Log progress every N metadata rows")
    args = ap.parse_args()

    phase("PREP: metadata + WAV → train_raw.jsonl")
    dataset_dir = args.dataset_dir
    prep_dir = args.prep_dir
    wavs_dir = os.path.join(dataset_dir, "wavs")
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    duration_path = os.path.join(dataset_dir, "duration.json")

    out_wavs_dir = os.path.join(prep_dir, "wavs_24k")
    ref_in = os.path.join(wavs_dir, f"{args.ref_id}.wav")
    if not os.path.exists(ref_in):
        raise FileNotFoundError(f"ref audio not found: {ref_in}")
    ref_out = os.path.join(out_wavs_dir, "ref.wav")
    if is_24k_mono(ref_in):
        ref_out = ref_in
    else:
        ensure_24k_wav(ref_in, ref_out)

    log(f"ref_audio resolved → {ref_out}")

    durations = load_durations(duration_path)

    rows = list(read_metadata(metadata_path))
    log(f"metadata.csv: {len(rows)} lines | wavs_dir={wavs_dir} | ref_id={args.ref_id}")

    n_missing = 0
    n_reused_24k = 0
    n_resampled = 0
    jsonl_lines: list[dict] = []
    dur_vals: list[float] = []

    for i, r in enumerate(rows, start=1):
        in_wav = os.path.join(wavs_dir, f"{r.seg_id}.wav")
        if not os.path.exists(in_wav):
            n_missing += 1
            continue
        if is_24k_mono(in_wav):
            out_wav = in_wav
            n_reused_24k += 1
        else:
            out_wav = os.path.join(out_wavs_dir, f"{r.seg_id}.wav")
            if not os.path.exists(out_wav):
                ensure_24k_wav(in_wav, out_wav)
                n_resampled += 1

        idx = seg_index(r.seg_id)
        if durations is not None and idx is not None and 0 <= idx < len(durations):
            dur_vals.append(float(durations[idx]))

        jsonl_lines.append(
            {
                "audio": out_wav,
                "text": r.text,
                "ref_audio": ref_out,
            }
        )

        if i % args.log_every_n == 0 or i == len(rows):
            log(
                f"PREP progress: {i}/{len(rows)} rows | "
                f"kept={len(jsonl_lines)} missing_wav={n_missing} "
                f"reused_24k={n_reused_24k} resampled_new={n_resampled}"
            )

    os.makedirs(os.path.dirname(args.raw_jsonl), exist_ok=True)
    with open(args.raw_jsonl, "w", encoding="utf-8") as f:
        for obj in jsonl_lines:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    stats = {
        "num_samples": len(jsonl_lines),
        "num_missing_audio": n_missing,
        "ref_audio": ref_out,
        "dataset_dir": dataset_dir,
        "wavs_24k_dir": out_wavs_dir,
        "duration_seconds": {
            "count": len(dur_vals),
            "mean": (sum(dur_vals) / len(dur_vals)) if dur_vals else None,
            "min": min(dur_vals) if dur_vals else None,
            "max": max(dur_vals) if dur_vals else None,
            "total": sum(dur_vals) if dur_vals else None,
        },
    }
    sent_path = os.path.join(prep_dir, "dataset_stats.json")
    with open(sent_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log(f"PREP done: raw_jsonl={args.raw_jsonl} (n={len(jsonl_lines)})")
    log(f"PREP done: dataset_stats={sent_path}")
    if dur_vals:
        log(
            f"PREP duration stats: total_audio_s≈{sum(dur_vals):.1f} "
            f"mean_s={sum(dur_vals)/len(dur_vals):.2f}"
        )
    phase("PREP: dataset stage finished")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("prepare_dataset")
    raise SystemExit(main_guard(main, "prepare_dataset"))

