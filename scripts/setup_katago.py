"""Cross-platform KataGo binary + neural network installer for local CPU, Colab T4, and Vast.ai."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import zipfile

import requests

# Ensure src/ is importable when run directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baduk_coach.core.board import GoBoard
from baduk_coach.engine.katago import KataGoAnalysisEngine, build_katago_env, ensure_katago_executable

MODELS = {
    "fast_b10": (
        "kata1-tf2-b10c384-s2941M-d5872M.bin.gz",
        "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf2-b10c384-s2941M-d5872M.bin.gz",
    ),
    "balanced_b10_tf3": (
        "kata1-tf3-b10c512-s3203M-d5937M.bin.gz",
        "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b10c512-s3203M-d5937M.bin.gz",
    ),
    "strong_b28": (
        "kata1-b28c512nbt-s13255194368-d5935380940.bin.gz",
        "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b28c512nbt-s13255194368-d5935380940.bin.gz",
    ),
}

KATAGO_URLS = {
    "win_cpu": "https://github.com/lightvector/KataGo/releases/download/v1.18.1/katago-v1.18.1-eigenavx2-windows-x64.zip",
    "linux_cpu": "https://github.com/lightvector/KataGo/releases/download/v1.18.1/katago-v1.18.1-eigenavx2-linux-x64.zip",
    "linux_cuda132_cudnn9": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip",
    "linux_cuda121_cudnn9": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.1-cudnn9.8.0-linux-x64.zip",
    "linux_cuda125_cudnn9": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.5-cudnn9.8.0-linux-x64.zip",
    "linux_cuda125_cudnn8": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.5-cudnn8.9.7-linux-x64.zip",
    "linux_cuda121_cudnn8": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.1-cudnn8.9.7-linux-x64.zip",
    "linux_cuda128_cudnn9": "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.8-cudnn9.8.0-linux-x64.zip",
}


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 100:
        print(f"[skip] Already exists: {dest}", flush=True)
        return dest
    print(f"[download] {url} -> {dest}", flush=True)
    with requests.get(url, stream=True, timeout=(15, 60)) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    return dest


def extract_katago_archive(archive_path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    exe_name = "katago.exe" if platform.system() == "Windows" else "katago"
    for p in target_dir.rglob(exe_name):
        if p.is_file():
            if os.name != "nt":
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            return p
    raise FileNotFoundError(f"Could not locate {exe_name} inside {archive_path}")


def _detect_linux_cuda_candidates() -> list[str]:
    """Order KataGo Linux CUDA builds by detected CUDA (13/12) and cuDNN (9/8) runtime availability."""
    candidates: list[str] = []
    env = build_katago_env()
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        out = ""
    ld_libs: list[str] = []
    for d in env.get("LD_LIBRARY_PATH", "").split(":"):
        dp = Path(d)
        if dp.is_dir():
            for pattern in ("libcudnn.so*", "libcublas.so*", "libnvrtc.so*"):
                for match in dp.glob(pattern):
                    ld_libs.append(match.name)
    combined = out + "\n" + "\n".join(ld_libs)
    has_cuda13 = "libcublas.so.13" in combined or "libnvrtc.so.13" in combined
    has_cuda12 = "libcublas.so.12" in combined or "libnvrtc.so.12" in combined
    has_cudnn9 = "libcudnn.so.9" in combined
    has_cudnn8 = "libcudnn.so.8" in combined

    if has_cuda13:
        candidates.append("linux_cuda132_cudnn9")
    if has_cuda12 or not has_cuda13:
        if has_cudnn9:
            candidates.extend(["linux_cuda125_cudnn9", "linux_cuda121_cudnn9", "linux_cuda128_cudnn9"])
        if has_cudnn8:
            candidates.extend(["linux_cuda125_cudnn8", "linux_cuda121_cudnn8"])

    # Fallback full list
    for k in (
        "linux_cuda132_cudnn9",
        "linux_cuda125_cudnn9",
        "linux_cuda121_cudnn9",
        "linux_cuda125_cudnn8",
        "linux_cuda121_cudnn8",
        "linux_cuda128_cudnn9",
    ):
        if k not in candidates:
            candidates.append(k)
    return candidates


def _verify_katago_binary(bin_path: Path, model_path: Path, cfg_path: Path) -> bool:
    try:
        exe = ensure_katago_executable(bin_path)
        env = build_katago_env()
        proc = subprocess.run([str(exe), "version"], capture_output=True, text=True, timeout=15, env=env)
        if proc.returncode != 0:
            print(f"[warn] katago version failed: {proc.stderr or proc.stdout}")
            if os.name != "nt":
                try:
                    ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, timeout=10, env=env)
                    missing = [ln.strip() for ln in ldd.stdout.splitlines() if "not found" in ln]
                    if missing:
                        print(f"[warn] ldd missing libraries: {missing}")
                except Exception:
                    pass
            return False
        engine = KataGoAnalysisEngine(exe, model_path, cfg_path, default_timeout_sec=45.0)
        try:
            b = GoBoard(19)
            b.play("B", "Q16")
            ana = engine.analyze(b, max_visits=8)
            print(f"[ok] KataGo live query verified: visits={ana.visits}, winrate_B={ana.winrate_black:.3f}")
            return True
        finally:
            engine.close()
    except Exception as exc:
        print(f"[warn] KataGo verification failed for {bin_path}: {exc}")
        return False


def setup_preset(preset: str) -> dict[str, str]:
    bin_root = ROOT / "bin"
    models_root = ROOT / "models"
    bin_root.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)

    if preset == "local-cpu":
        model_key = "fast_b10"
        cfg_path = ROOT / "configs" / "katago_local_cpu.cfg"
        url_keys = ["win_cpu"] if platform.system() == "Windows" else ["linux_cpu"]
    elif preset == "colab-t4-fast":
        model_key = "fast_b10"
        cfg_path = ROOT / "configs" / "katago_colab_t4.cfg"
        url_keys = _detect_linux_cuda_candidates()
    elif preset == "colab-t4":
        model_key = "balanced_b10_tf3"
        cfg_path = ROOT / "configs" / "katago_colab_t4.cfg"
        url_keys = _detect_linux_cuda_candidates()
    elif preset in ("vast-4090", "vast-a100"):
        model_key = "strong_b28"
        cfg_path = ROOT / "configs" / "katago_vast_gpu.cfg"
        url_keys = _detect_linux_cuda_candidates()
    else:
        raise ValueError(f"Unknown preset: {preset}")

    model_filename, model_url = MODELS[model_key]
    model_path = download_file(model_url, models_root / model_filename)

    chosen_exe: Path | None = None
    for uk in url_keys:
        url = KATAGO_URLS[uk]
        zip_dest = bin_root / f"{uk}.zip"
        extract_dir = bin_root / uk
        try:
            download_file(url, zip_dest)
            exe_path = extract_katago_archive(zip_dest, extract_dir)
            if _verify_katago_binary(exe_path, model_path, cfg_path):
                chosen_exe = ensure_katago_executable(exe_path)
                break
        except Exception as exc:
            print(f"[warn] Candidate {uk} failed: {exc}")
            shutil.rmtree(extract_dir, ignore_errors=True)

    if chosen_exe is None:
        raise RuntimeError(f"Failed to install a working KataGo binary for preset {preset}")

    manifest = {
        "preset": preset,
        "binary_path": str(chosen_exe),
        "model_path": str(model_path),
        "config_path": str(cfg_path),
    }
    manifest_path = bin_root / "katago_paths.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Saved manifest -> {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup KataGo binary and neural network model")
    parser.add_argument(
        "--preset",
        choices=["local-cpu", "colab-t4", "colab-t4-fast", "vast-4090", "vast-a100"],
        default="local-cpu",
    )
    args = parser.parse_args()
    res = setup_preset(args.preset)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
