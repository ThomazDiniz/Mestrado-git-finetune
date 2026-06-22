import os
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple, Optional

import datasets


def _find_filtered_char_dir() -> str:
    """
    Hugging Face copies this script under ~/.cache/.../datasets_modules/, so __file__ is not
    next to filtered_char/. Walk up parents until we find filtered_char/metadata.csv, or use
    PB_PARLER_WORKSPACE (repo root, e.g. /workspace in Docker).
    """
    override = os.environ.get("PB_PARLER_WORKSPACE", "").strip()
    if override:
        cand = Path(override) / "filtered_char"
        if (cand / "metadata.csv").is_file():
            return str(cand)
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        cand = p / "filtered_char"
        if (cand / "metadata.csv").is_file():
            return str(cand)
    raise FileNotFoundError(
        "filtered_char/metadata.csv not found. Set PB_PARLER_WORKSPACE to the project root "
        "(directory that contains filtered_char/), e.g. /workspace in Docker."
    )


def _dataset_log_interval() -> int:
    """0 = disable; else print every N yielded examples (and periodic CSV scan lines)."""
    try:
        return max(0, int(os.environ.get("PB_DATASET_LOG_EVERY", "10")))
    except ValueError:
        return 10


def _pinpoint_every_n() -> int:
    """1 = log every row for about_to_yield + hf_consumed; same as PB_DATASET_LOG_EVERY=1."""
    try:
        return max(1, int(os.environ.get("PB_DATASET_LOG_EVERY", "10")))
    except ValueError:
        return 10


def _log(msg: str) -> None:
    if _dataset_log_interval() <= 0:
        return
    print(f"[pb_parler_dataset] {msg}", flush=True)


def _should_detail_log(yielded: int) -> bool:
    n = _pinpoint_every_n()
    return yielded == 1 or yielded % n == 0


@dataclass
class PbParlerConfig(datasets.BuilderConfig):
    description_text: str = "Voz brasileira natural, com sotaque paraibano."
    test_size: float = 0.02
    seed: int = 1337


class PbParlerDataset(datasets.GeneratorBasedBuilder):
    """
    Local dataset loader for Parler-TTS fine-tuning.

    Expects the repository layout:
      - filtered_char/metadata.csv  (pipe-separated: segment_id|text)
      - filtered_char/wavs/segment_<N>.wav
    """

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        PbParlerConfig(name="default", version=VERSION, description="PB accent dataset (local)"),
    ]

    DEFAULT_CONFIG_NAME = "default"

    def _info(self) -> datasets.DatasetInfo:
        return datasets.DatasetInfo(
            description="Local dataset for Parler-TTS fine-tuning from filtered_char.",
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    "prompt": datasets.Value("string"),
                    "description": datasets.Value("string"),
                    "audio": datasets.Audio(sampling_rate=44100),
                }
            ),
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager):
        filtered_dir = _find_filtered_char_dir()
        meta_path = os.path.join(filtered_dir, "metadata.csv")
        wav_dir = os.path.join(filtered_dir, "wavs")

        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"metadata.csv not found at: {meta_path}")
        if not os.path.isdir(wav_dir):
            raise FileNotFoundError(f"wavs/ dir not found at: {wav_dir}")

        if _dataset_log_interval() > 0:
            print(
                f"[pb_parler_dataset] _split_generators meta={meta_path} wav_dir={wav_dir}",
                flush=True,
            )

        gen_kwargs = {
            "meta_path": meta_path,
            "wav_dir": wav_dir,
            "description_text": self.config.description_text,
            "test_size": self.config.test_size,
            "seed": self.config.seed,
        }

        return [
            datasets.SplitGenerator(name=datasets.Split.TRAIN, gen_kwargs={**gen_kwargs, "split": "train"}),
            datasets.SplitGenerator(name=datasets.Split.TEST, gen_kwargs={**gen_kwargs, "split": "test"}),
        ]

    def _generate_examples(
        self,
        meta_path: str,
        wav_dir: str,
        description_text: str,
        test_size: float,
        seed: int,
        split: str,
    ) -> Iterator[Tuple[str, Dict]]:
        # Deterministic split by hashing id with seed.
        seed_bytes = str(seed).encode("utf-8")
        log_every = _dataset_log_interval()
        scanned = 0
        yielded = 0
        skipped_missing_wav = 0

        _log(
            f"_generate_examples start split={split!r} test_size={test_size} "
            f"log_every={log_every} (0=off, 1=every row; after yield = HF finished audio for that row)"
        )

        with open(meta_path, "r", encoding="utf-8") as f:
            # metadata.csv is pipe-separated with no header.
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                scanned += 1
                if log_every > 0 and scanned % 10000 == 0:
                    _log(f"split={split} scanned_csv_rows={scanned} yielded_so_far={yielded}")

                if not row or len(row) < 2:
                    continue
                seg_id = row[0].strip()
                prompt = row[1].strip()
                if not seg_id or not prompt:
                    continue

                wav_path = os.path.join(wav_dir, f"{seg_id}.wav")
                if not os.path.isfile(wav_path):
                    # Skip missing audio rather than failing whole build.
                    skipped_missing_wav += 1
                    continue

                h = hashlib.sha256(seed_bytes + seg_id.encode("utf-8")).digest()
                # map first 4 bytes -> [0,1)
                r = int.from_bytes(h[:4], "big") / 2**32
                is_test = r < float(test_size)

                if (split == "test" and not is_test) or (split == "train" and is_test):
                    continue

                yielded += 1
                log_wav_bytes = os.environ.get("PB_DATASET_LOG_WAV_BYTES", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
                wav_bytes = 0
                if log_wav_bytes:
                    try:
                        wav_bytes = os.path.getsize(wav_path)
                    except OSError:
                        wav_bytes = -1
                extra_sz = f" wav_bytes={wav_bytes}" if log_wav_bytes else ""

                if log_every > 0 and _should_detail_log(yielded):
                    _log(
                        f"split={split} about_to_yield #{yielded} id={seg_id!r}{extra_sz} "
                        f"(next line hf_consumed = HF finished decode/resample for this item)"
                    )

                yield seg_id, {
                    "id": seg_id,
                    "prompt": prompt,
                    "description": description_text,
                    "audio": wav_path,
                }

                # Runs when the generator resumes: datasets has finished this row (incl. Audio).
                if log_every > 0 and _should_detail_log(yielded):
                    _log(f"split={split} hf_consumed #{yielded} id={seg_id!r}{extra_sz}")

        _log(
            f"_generate_examples end split={split!r} scanned_csv_rows={scanned} "
            f"yielded={yielded} skipped_missing_wav={skipped_missing_wav}"
        )


# datasets expects a top-level `Builder` when loading from file path
Builder = PbParlerDataset

