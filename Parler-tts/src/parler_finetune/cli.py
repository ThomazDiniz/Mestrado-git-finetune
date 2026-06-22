import os
import sys
import json
import time
import shutil
import hashlib
import platform
import subprocess
import traceback
from pathlib import Path


EVAL_PHRASES = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _optional_int_cli_flag(env_name: str, cli_flag: str) -> list[str]:
    """Append --flag N when env is set (e.g. MAX_TRAIN_SAMPLES for smoke tests)."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return []
    return [cli_flag, str(int(raw))]


def _configure_stdio_utf8() -> None:
    """Best-effort UTF-8 inside the container; host Tee-Object may still need PowerShell UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _stage(msg: str) -> None:
    # Log lines are ASCII-only so Windows/PowerShell train.log does not mojibake (UTF-8 as CP1252).
    print(f"[parler_finetune] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def _report_to_arg() -> str:
    v = _env("REPORT_TO", "tensorboard").strip().lower()
    if v in ("none", "no", "off", "disabled"):
        return "none"
    if v in ("tb", "tensorboard"):
        return "tensorboard"
    return _env("REPORT_TO", "tensorboard").strip()


def _run(cmd, cwd=None, extra_env=None, *, label: str = "subprocess"):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    argv0 = cmd[0] if cmd else ""
    cwd_s = str(cwd) if cwd else os.getcwd()
    _stage(f"{label}: spawn argv0={argv0} argc={len(cmd)} cwd={cwd_s}")
    p0 = Path(argv0) if argv0 else Path()
    if argv0 and not p0.is_file():
        _stage(f"{label}: WARN argv0 not a file on this filesystem: {argv0}")
    if any("run_parler_tts_training.py" in str(a) for a in cmd):
        parler_runner = Path("/opt/parler-tts/training/run_parler_tts_training.py")
        parler_data = Path("/opt/parler-tts/training/data.py")
        _stage(
            f"{label}: parler runner exists={parler_runner.is_file()} "
            f"data.py exists={parler_data.is_file()}"
        )
        if parler_data.is_file():
            try:
                body = parler_data.read_text(encoding="utf-8", errors="replace")
                fix_ok = "if metadata_dataset_names is not None else None" in body
                bad_convert = "splits, label_column_names, dataset_samples" in body
                _stage(
                    f"{label}: data.py metadata_none_guard={fix_ok} "
                    f"upstream_bad_convert_call={bad_convert}"
                )
            except OSError as e:
                _stage(f"{label}: data.py read check failed: {e}")

    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, env=env)
    elapsed = time.perf_counter() - t0
    if p.returncode != 0:
        _stage(f"{label}: EXIT_FAILURE code={p.returncode} after {elapsed:.1f}s")
        raise SystemExit(p.returncode)
    _stage(f"{label}: EXIT_OK after {elapsed:.1f}s")


def _log_path_sanity(workspace: Path, dataset_script: str, tag: str) -> None:
    """Emit path checks to correlate mount/Docker issues with tracebacks."""
    ds = Path(dataset_script)
    _stage(
        f"{tag}: dataset_script file={ds} exists={ds.is_file()} "
        f"readable={os.access(ds, os.R_OK) if ds.is_file() else False}"
    )
    try:
        fc = _filtered_char_dir(workspace)
        meta = fc / "metadata.csv"
        wavs = fc / "wavs"
        _stage(
            f"{tag}: filtered_char={fc} metadata.csv={meta.is_file()} "
            f"wavs_dir={wavs.is_dir()}"
        )
    except Exception as e:
        _stage(f"{tag}: filtered_char ERROR {type(e).__name__}: {e}")
    hf = os.environ.get("HF_HOME", "")
    _stage(f"{tag}: HF_HOME={hf!r} PB_PARLER_WORKSPACE={os.environ.get('PB_PARLER_WORKSPACE', '')!r}")


def _nvidia_smi():
    try:
        out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception:
        return None


def _git_revision(workspace: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(workspace),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def _torch_info():
    try:
        import torch  # type: ignore

        return {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None,
        }
    except Exception as e:
        return {"torch": None, "error": str(e)}


def _ensure_dirs(run_root: Path):
    (run_root / "prep").mkdir(parents=True, exist_ok=False)
    (run_root / "run").mkdir(parents=True, exist_ok=False)
    (run_root / "artifacts").mkdir(parents=True, exist_ok=False)
    (run_root / "inference").mkdir(parents=True, exist_ok=False)


def _prep_complete(prep_dir: Path) -> bool:
    stats = prep_dir / "dataset_stats.json"
    vec = prep_dir / "vectorized"
    return stats.is_file() and vec.is_dir() and any(vec.iterdir())


def _experiment_dir_nonempty(run_root: Path) -> bool:
    """True if run_root exists and has any child (host may pre-create empty dir before docker)."""
    if not run_root.is_dir():
        return False
    return any(run_root.iterdir())


def _filtered_char_dir(workspace: Path) -> Path:
    """Same roots as datasets/pb_parler_dataset (PB_PARLER_WORKSPACE or workspace/filtered_char)."""
    override = os.environ.get("PB_PARLER_WORKSPACE", "").strip()
    if override:
        cand = Path(override) / "filtered_char"
        if (cand / "metadata.csv").is_file():
            return cand.resolve()
    cand = (workspace / "filtered_char").resolve()
    if (cand / "metadata.csv").is_file():
        return cand
    raise FileNotFoundError(
        "filtered_char/metadata.csv not found (needed for dataset stats cache fingerprint)."
    )


def _dataset_stats_fingerprint(filtered_dir: Path) -> str:
    """Invalidate cache when metadata or wav set/size changes (sem reler todos os WAV)."""
    h = hashlib.sha256()
    meta = filtered_dir / "metadata.csv"
    h.update(meta.read_bytes())
    wav_dir = filtered_dir / "wavs"
    n_wav = 0
    total_bytes = 0
    if wav_dir.is_dir():
        for p in wav_dir.iterdir():
            if p.suffix.lower() != ".wav":
                continue
            try:
                st = p.stat()
                total_bytes += st.st_size
                n_wav += 1
            except OSError:
                pass
    h.update(f"|n_wav={n_wav}|bytes={total_bytes}".encode())
    return h.hexdigest()


def _dataset_stats_cache_path(workspace: Path) -> Path:
    return workspace / ".cache" / "parler_finetune" / "dataset_stats_cache.json"


def _write_dataset_stats(
    prep_dir: Path, workspace: Path, dataset_script: str, description_text: str
):
    """Counts/avg from HF dataset; reused across runs via fingerprint cache (DATASET_STATS_CACHE=0 to force refresh)."""
    _stage("dataset stats: enter _write_dataset_stats")
    use_cache = _env("DATASET_STATS_CACHE", "1").strip().lower() not in ("0", "false", "no")
    cache_path = _dataset_stats_cache_path(workspace)
    filtered = _filtered_char_dir(workspace)
    fp = _dataset_stats_fingerprint(filtered)

    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fp and "splits" in cached:
                stats = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "description_text": description_text,
                    "splits": cached["splits"],
                    "dataset_stats_cache_hit": True,
                    "dataset_stats_computed_at": cached.get("computed_at", ""),
                }
                prep_dir.mkdir(parents=True, exist_ok=True)
                out = prep_dir / "dataset_stats.json"
                out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
                _stage(
                    f"dataset stats: cache hit - skip load_dataset (fingerprint {fp[:12]}...). "
                    f"Delete {cache_path} or DATASET_STATS_CACHE=0 to recompute."
                )
                _stage(f"dataset stats: wrote {out}")
                return
        except (json.JSONDecodeError, OSError, TypeError, KeyError):
            pass

    import datasets  # type: ignore

    hf_home = os.environ.get("HF_HOME", "(default ~/.cache/huggingface)")
    _stage(
        "dataset stats: load_dataset(...) - first build can be slow; "
        "about_to_yield vs hf_consumed shows HF decode progress (hf_consumed after each row). "
        f"HF_HOME={hf_home}"
    )
    _stage(
        "tip: PB_DATASET_LOG_EVERY=1 PB_DATASET_LOG_WAV_BYTES=1 for verbose rows; "
        "clear HF cache under HF_HOME/datasets/ or datasets_modules/.../pb_parler_dataset if needed."
    )
    ds = datasets.load_dataset(dataset_script, "default", trust_remote_code=True)
    _stage("dataset stats: splits loaded; computing aggregates...")
    train = ds["train"]
    test = ds["test"]

    def _avg_chars(split):
        if len(split) == 0:
            return 0.0
        prompts = split["prompt"]
        return sum(len(p) for p in prompts) / len(prompts)

    stats = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "description_text": description_text,
        "splits": {
            "train": {"count": len(train), "avg_prompt_chars": _avg_chars(train)},
            "test": {"count": len(test), "avg_prompt_chars": _avg_chars(test)},
        },
        "dataset_stats_cache_hit": False,
    }
    prep_dir.mkdir(parents=True, exist_ok=True)
    out = prep_dir / "dataset_stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    _stage(f"dataset stats: wrote {out}")

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": fp,
            "computed_at": stats["timestamp"],
            "splits": stats["splits"],
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        _stage(f"dataset stats: cache updated at {cache_path} (same fingerprint next run skips load_dataset).")


def _infer(
    run_root: Path,
    model_path: str,
    step_tag: str,
    description: str,
    output_dir: Path | None = None,
):
    from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore
    from transformers import AutoTokenizer, AutoFeatureExtractor  # type: ignore
    import torch  # type: ignore
    import soundfile as sf  # type: ignore

    out_dir = output_dir if output_dir is not None else (run_root / "inference")
    out_dir.mkdir(parents=True, exist_ok=True)
    _stage(f"infer: start tag={step_tag!r} model={model_path!r} out_dir={out_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    _stage(f"infer: loading model device={device} dtype={torch_dtype}")
    model = ParlerTTSForConditionalGeneration.from_pretrained(model_path).to(device, dtype=torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
    _stage("infer: model/tokenizer/feature_extractor ready; generating audio")

    for i, text in enumerate(EVAL_PHRASES, start=1):
        inputs = tokenizer(description, return_tensors="pt").to(device)
        prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            generation = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                prompt_input_ids=prompt_inputs["input_ids"],
                prompt_attention_mask=prompt_inputs.get("attention_mask"),
                do_sample=True,
                temperature=_env_float("INFER_TEMPERATURE", 1.0),
                max_length=_env_int("INFER_MAX_LENGTH", 1200),
                return_dict_in_generate=True,
            )

        wav = generation.sequences[0, : generation.audios_length[0]].detach().cpu().float().numpy().squeeze()
        path = out_dir / f"{step_tag}_case_{i:02d}.wav"
        sf.write(str(path), wav, samplerate=feature_extractor.sampling_rate)
        _stage(f"infer: wrote {path.name} ({i}/{len(EVAL_PHRASES)})")

    if output_dir is not None:
        (out_dir / "prompts.txt").write_text(
            "\n\n".join(f"{i}. {t}" for i, t in enumerate(EVAL_PHRASES, start=1)),
            encoding="utf-8",
        )
        _stage(f"infer: wrote prompts.txt under {out_dir}")

    _stage(f"infer: end tag={step_tag!r}")


def _parler_effective_save_steps(
    save_strategy: str,
    save_steps_env: int,
    vec_dir: Path,
    per_device_batch: int,
    gradient_accumulation: int,
    world_size: int = 1,
) -> tuple[int, str]:
    """Parler's training loop checkpoints with (cur_step % save_steps == 0); it does not apply HF save_strategy=epoch."""
    train_batch = max(1, per_device_batch) * max(1, world_size)
    ga = max(1, gradient_accumulation)
    ss = save_strategy.strip().lower()
    if ss == "steps":
        return max(1, save_steps_env), "steps (SAVE_STEPS)"
    if ss == "no":
        # No intermediate checkpoints; Parler still saves when cur_step == total_train_steps.
        return 2**30, "no (intermediate saves disabled; final step only)"
    if ss == "epoch":
        try:
            from datasets import load_from_disk  # type: ignore

            n_train = len(load_from_disk(str(vec_dir))["train"])
            # Same floor formula as run_parler_tts_training.py (single-process default).
            steps_per_epoch = n_train // (train_batch * ga)
            steps_per_epoch = max(1, steps_per_epoch)
            return steps_per_epoch, f"epoch (steps_per_epoch={steps_per_epoch}, n_train={n_train})"
        except Exception as e:
            return max(1, save_steps_env), f"epoch (fallback SAVE_STEPS={save_steps_env}; load vec failed: {e})"
    return max(1, save_steps_env), f"unknown SAVE_STRATEGY={save_strategy!r} -> SAVE_STEPS"


def main():
    _configure_stdio_utf8()
    # Modes
    mode = _env("MODE", "pipeline").lower()

    run_name = _env("RUN_NAME", time.strftime("run_%Y%m%d_%H%M%S"))
    exp_root = Path(_env("EXPERIMENTS_DIR", "/workspace/experiments"))
    run_root = exp_root / run_name

    base_model = _env("BASE_MODEL", "freds0/parler-tts-mini-v1.1-ptbr")
    dataset_script = _env("DATASET_SCRIPT", "/workspace/datasets/pb_parler_dataset.py")
    description_text = _env("DESCRIPTION_TEXT", "Voz brasileira natural, com sotaque paraibano.")

    # Training knobs (defaults chosen to be safe on consumer GPUs; adjust via env)
    max_steps = _env("MAX_STEPS", "")
    num_epochs = _env("NUM_EPOCHS", "1")
    batch_size = _env_int("BATCH_SIZE", 1)
    accum = _env_int("ACCUM", 8)
    lr = _env_float("LR", 1e-5)
    log_every = _env_int("LOG_EVERY", 5)
    save_steps = _env_int("SAVE_STEPS", 200)
    save_strategy = _env("SAVE_STRATEGY", "epoch").strip().lower()
    eval_steps = _env_int("EVAL_STEPS", 200)
    save_top_k = _env_int("SAVE_TOP_K", 3)
    num_workers = _env_int("NUM_WORKERS", 1)
    save_codec_steps = _env_int("SAVE_CODEC_STEPS", 2000)
    codec_postprocess_workers = _env_int("CODEC_POSTPROCESS_NUM_WORKERS", 1)
    precision = _env("DTYPE", "float16")  # float16/bfloat16/float32 per training args

    skip_preprocess = _env("SKIP_PREPROCESS", "0") == "1"
    skip_train = _env("SKIP_TRAIN", "0") == "1"
    skip_infer = _env("SKIP_INFER", "0") == "1"

    if mode == "infer_baseline":
        _stage(f"mode=infer_baseline run_root={run_root}")
        run_root.mkdir(parents=True, exist_ok=True)
        infer_out = _env("INFER_OUTPUT_DIR", "").strip()
        step_tag = _env("INFER_STEP_TAG", "step_baseline")
        if infer_out:
            _infer(
                run_root,
                base_model,
                step_tag,
                description_text,
                output_dir=Path(infer_out),
            )
        else:
            _infer(run_root, base_model, "step_baseline", description_text)
        _stage("mode=infer_baseline done.")
        return

    if mode not in {"pipeline"}:
        raise SystemExit(f"Unknown MODE={mode}")

    if _experiment_dir_nonempty(run_root):
        raise SystemExit(f"Refusing to overwrite non-empty experiment: {run_root}")

    _ensure_dirs(run_root)
    prep_dir = run_root / "prep"
    out_dir = run_root / "run"
    artifacts_dir = run_root / "artifacts"

    workspace = Path(_env("WORKSPACE_ROOT", "/workspace"))

    # Print run header (captured by tee in host scripts)
    header = {
        "git_revision": _git_revision(workspace),
        "run_name": run_name,
        "base_model": base_model,
        "dataset_script": dataset_script,
        "description_text": description_text,
        "env": {
            "MAX_STEPS": max_steps,
            "NUM_EPOCHS": num_epochs,
            "BATCH_SIZE": batch_size,
            "ACCUM": accum,
            "LR": lr,
            "LOG_EVERY": log_every,
            "SAVE_STRATEGY": save_strategy,
            "SAVE_STEPS": save_steps,
            "EVAL_STEPS": eval_steps,
            "SAVE_TOP_K": save_top_k,
            "NUM_WORKERS": num_workers,
            "SAVE_CODEC_STEPS": save_codec_steps,
            "CODEC_POSTPROCESS_NUM_WORKERS": codec_postprocess_workers,
            "DTYPE": precision,
            "SKIP_PREPROCESS": skip_preprocess,
            "SKIP_TRAIN": skip_train,
            "SKIP_INFER": skip_infer,
            "REPORT_TO": _report_to_arg(),
            "MAX_TRAIN_SAMPLES": _env("MAX_TRAIN_SAMPLES", ""),
            "MAX_EVAL_SAMPLES": _env("MAX_EVAL_SAMPLES", ""),
        },
        "system": {
            "platform": platform.platform(),
            "python": sys.version,
            "nvidia_smi": _nvidia_smi(),
            "torch": _torch_info(),
        },
    }
    print(json.dumps(header, ensure_ascii=True, indent=2))

    _stage(
        f"pipeline: start run_root={run_root} "
        f"(skip_preprocess={skip_preprocess} skip_train={skip_train} skip_infer={skip_infer})"
    )
    _log_path_sanity(workspace, dataset_script, "pipeline")

    # PREP (cheap stats + Parler vectorization/codec labeling via official script)
    if not skip_preprocess:
        _stage("etapa=prep - dataset stats + vectorization")
        _write_dataset_stats(prep_dir, workspace, dataset_script, description_text)

        vec_dir = prep_dir / "vectorized"
        vec_dir.mkdir(parents=True, exist_ok=True)
        # TrainingArguments always requires output_dir; preprocess-only still parses it.
        # Re-runs may leave trackers/logs here; overwrite_output_dir avoids ValueError.
        preprocess_output_dir = prep_dir / "hf_preprocess_output"
        # Parler encode step uses os.path.join(temporary_save_to_disk, split); default None crashes.
        codec_temp_dir = prep_dir / "codec_temp"
        codec_temp_dir.mkdir(parents=True, exist_ok=True)

        # Use Parler-TTS official training script in preprocessing-only mode to build cached dataset.
        cmd = [
            sys.executable,
            "/opt/parler-tts/training/run_parler_tts_training.py",
            "--model_name_or_path",
            base_model,
            "--output_dir",
            str(preprocess_output_dir),
            "--overwrite_output_dir",
            "True",
            "--report_to",
            "none",
            "--train_dataset_name",
            dataset_script,
            "--train_dataset_config_name",
            "default",
            "--train_split_name",
            "train",
            "--eval_dataset_name",
            dataset_script,
            "--eval_dataset_config_name",
            "default",
            "--eval_split_name",
            "test",
            "--target_audio_column_name",
            "audio",
            "--prompt_column_name",
            "prompt",
            "--description_column_name",
            "description",
            # HF TrainingArguments defaults do_train/do_eval to False; Parler only loads splits when True.
            "--do_train",
            "True",
            "--do_eval",
            "True",
            "--trust_remote_code",
            "True",
            "--preprocessing_only",
            "True",
            "--save_to_disk",
            str(vec_dir),
            "--temporary_save_to_disk",
            str(codec_temp_dir),
            "--preprocessing_num_workers",
            str(num_workers),
            "--save_codec_steps",
            str(save_codec_steps),
            "--overwrite_cache",
            "False",
        ]
        cmd += _optional_int_cli_flag("MAX_TRAIN_SAMPLES", "--max_train_samples")
        cmd += _optional_int_cli_flag("MAX_EVAL_SAMPLES", "--max_eval_samples")
        _stage(
            "preprocess: run_parler_tts_training.py --preprocessing_only "
            f"(workers={num_workers}; codec map workers={codec_postprocess_workers})."
        )
        _stage(
            "preprocess: EnCodec progress N/Total is NOT training; first codec checkpoint often "
            f"near step {save_codec_steps - 1} (save_codec_steps={save_codec_steps}). "
            "Look for 'INICIO: codec checkpoint' in log if it seems stuck."
        )
        _stage(
            f"preprocess: save_to_disk vec_dir={vec_dir} hf_out={preprocess_output_dir} "
            f"codec_temp={codec_temp_dir}"
        )
        _run(cmd, label="preprocess_parler")
        _stage("etapa=prep - done (vectorized under prep/vectorized).")
    else:
        _stage("etapa=prep skipped (SKIP_PREPROCESS=1); using existing prep")
        if not _prep_complete(prep_dir):
            raise SystemExit("SKIP_PREPROCESS=1 but prep/ is not complete (missing sentinels).")
        _stage("prep OK (dataset_stats.json + vectorized/).")

    # TRAIN
    if not skip_train:
        vec_dir = prep_dir / "vectorized"
        if not (vec_dir.is_dir() and any(vec_dir.iterdir())):
            raise SystemExit("Vectorized dataset not found. Run without SKIP_PREPROCESS first.")

        try:
            top_names = [p.name for p in vec_dir.iterdir()]
            sample = sorted(top_names)[:12]
            _stage(f"train: vec_dir={vec_dir} top_level_count={len(top_names)} sample={sample!r}")
        except OSError as e:
            _stage(f"train: vec_dir list failed: {e}")
        _log_path_sanity(workspace, dataset_script, "train")

        ss = save_strategy if save_strategy in ("no", "steps", "epoch") else "epoch"
        world_size = max(1, _env_int("WORLD_SIZE", 1))
        eff_save_steps, eff_save_note = _parler_effective_save_steps(
            ss, save_steps, vec_dir, batch_size, accum, world_size=world_size
        )
        _stage(
            "train: Parler checkpoints when (cur_step % save_steps) == 0; HF save_strategy is not used for that. "
            f"effective_save_steps={eff_save_steps} ({eff_save_note})"
        )

        resolved_args = {
            "max_steps": max_steps,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "accum": accum,
            "lr": lr,
            "log_every": log_every,
            "save_strategy": save_strategy,
            "save_steps_env": save_steps,
            "effective_save_steps": eff_save_steps,
            "effective_save_steps_note": eff_save_note,
            "eval_steps": eval_steps,
            "save_top_k": save_top_k,
            "save_codec_steps": save_codec_steps,
            "codec_postprocess_workers": codec_postprocess_workers,
            "dtype": precision,
        }
        (artifacts_dir / "resolved_hparams.json").write_text(
            json.dumps(resolved_args, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _stage(f"artifact: {artifacts_dir / 'resolved_hparams.json'}")

        cmd = [
            sys.executable,
            "/opt/parler-tts/training/run_parler_tts_training.py",
            "--model_name_or_path",
            base_model,
            "--train_dataset_name",
            dataset_script,
            "--train_dataset_config_name",
            "default",
            "--train_split_name",
            "train",
            "--eval_dataset_name",
            dataset_script,
            "--eval_dataset_config_name",
            "default",
            "--eval_split_name",
            "test",
            "--target_audio_column_name",
            "audio",
            "--prompt_column_name",
            "prompt",
            "--description_column_name",
            "description",
            "--do_train",
            "True",
            "--do_eval",
            "True",
            "--trust_remote_code",
            "True",
            "--save_to_disk",
            str(vec_dir),
            "--output_dir",
            str(out_dir),
            "--per_device_train_batch_size",
            str(batch_size),
            "--gradient_accumulation_steps",
            str(accum),
            "--learning_rate",
            str(lr),
            "--logging_steps",
            str(log_every),
            "--save_strategy",
            ss,
            "--save_steps",
            str(eff_save_steps),
        ]
        cmd += [
            "--eval_steps",
            str(eval_steps),
            "--save_total_limit",
            str(save_top_k),
            "--report_to",
            _report_to_arg(),
            "--dtype",
            precision,
            "--overwrite_output_dir",
            "False",
        ]
        cmd += _optional_int_cli_flag("MAX_TRAIN_SAMPLES", "--max_train_samples")
        cmd += _optional_int_cli_flag("MAX_EVAL_SAMPLES", "--max_eval_samples")
        cmd += [
            "--preprocessing_num_workers",
            str(num_workers),
            "--save_codec_steps",
            str(save_codec_steps),
        ]

        if max_steps:
            cmd += ["--max_steps", str(int(max_steps))]
        else:
            cmd += ["--num_train_epochs", str(float(num_epochs))]

        _stage(
            f"etapa=train - start output_dir={out_dir} "
            f"save_strategy={ss} epochs={num_epochs} max_steps={max_steps or '(unset)'}"
        )
        _stage("etapa=train: cmd = " + " ".join(cmd))
        _run(cmd, label="train_parler")
        ckpt_dirs = sorted([p for p in out_dir.glob("checkpoint-*") if p.is_dir()])
        _stage(
            f"etapa=train - done; checkpoints: {len(ckpt_dirs)} "
            + (f"(latest: {ckpt_dirs[-1].name})" if ckpt_dirs else "(no checkpoint-* under run/)")
        )
    else:
        _stage("etapa=train skipped (SKIP_TRAIN=1).")

    # INFER (baseline + optionally latest checkpoint)
    if not skip_infer:
        _stage("etapa=infer - baseline with base model")
        _infer(run_root, base_model, "step_baseline", description_text)

        # Best-effort: infer from latest saved checkpoint folder (trainer convention).
        ckpts = sorted([p for p in (run_root / "run").glob("checkpoint-*") if p.is_dir()])
        if ckpts:
            latest = ckpts[-1]
            _stage(f"etapa=infer - latest checkpoint: {latest}")
            _infer(run_root, str(latest), "step_finetuned_latest", description_text)
        else:
            _stage("etapa=infer: no checkpoint-*; baseline WAVs only.")
        _stage("etapa=infer - done; WAVs under experiments/.../inference/")
    else:
        _stage("etapa=infer skipped (SKIP_INFER=1).")

    # Minimal manifest
    outputs = {
        "prep_dir": str(prep_dir),
        "run_dir": str(out_dir),
        "artifacts_dir": str(artifacts_dir),
        "inference_dir": str(run_root / "inference"),
    }
    manifest_path = artifacts_dir / "outputs_manifest.json"
    manifest_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    _stage(f"etapa=artifacts - manifest written: {manifest_path}")
    if not skip_train and _report_to_arg() == "tensorboard":
        _stage(
            "TensorBoard: tensorboard --logdir experiments/<RUN_NAME>/run on host "
            f"(container path: {out_dir}). pip install tensorboard if needed."
        )
    _stage(
        "pipeline: end - "
        f"prep={outputs['prep_dir']} run={outputs['run_dir']} "
        f"artifacts={outputs['artifacts_dir']} inference={outputs['inference_dir']}"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _configure_stdio_utf8()
        _stage("fatal: KeyboardInterrupt")
        raise
    except SystemExit as e:
        code = e.code
        if code not in (0, None):
            _configure_stdio_utf8()
            _stage(f"fatal: SystemExit code={code!r}")
        raise
    except Exception as e:
        _configure_stdio_utf8()
        _stage(f"fatal: {type(e).__name__}: {e}")
        traceback.print_exc(file=sys.stdout)
        raise

