from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = PROJECT_ROOT / "external" / "stylegan2-ada-pytorch"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "external" / "checkpoints" / "ffhq.pkl"
DEFAULT_SEED_START = 42123
DEFAULT_COUNT = 100
DEFAULT_PSI = 0.7
DEFAULT_BATCH_SIZE = 4
STYLEGAN_REPO_URL = "https://github.com/NVlabs/stylegan2-ada-pytorch.git"
STYLEGAN_COMMIT = "d72cc7d041b42ec8e806021a205ed9349f87c6a4"
CHECKPOINT_URL = (
    "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible batch of StyleGAN2-ADA FFHQ images."
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--psi", type=float, default=DEFAULT_PSI)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-archive", action="store_true")
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS was requested, but it is not available in this PyTorch."
        )
    return device


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_generator_repo(repo: Path) -> str:
    repo.parent.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", STYLEGAN_REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", STYLEGAN_COMMIT], check=True)
    actual_commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_commit != STYLEGAN_COMMIT:
        raise RuntimeError(
            f"Expected StyleGAN commit {STYLEGAN_COMMIT}, got {actual_commit}."
        )
    return actual_commit


def load_generator(repo: Path, checkpoint: Path, device: torch.device):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            f"Download it from {CHECKPOINT_URL} or pass --checkpoint PATH."
        )

    sys.path.insert(0, str(repo.resolve()))
    # Python 3.12+ removed distutils, which this pinned upstream code imports.
    sys.modules["distutils"] = importlib.import_module("setuptools._distutils")
    sys.modules["distutils.util"] = importlib.import_module(
        "setuptools._distutils.util"
    )
    dnnlib = importlib.import_module("dnnlib")
    legacy = importlib.import_module("legacy")
    with dnnlib.util.open_url(str(checkpoint)) as checkpoint_file:
        generator = legacy.load_network_pkl(checkpoint_file)["G_ema"].to(device).eval()
    return generator


@torch.no_grad()
def generate_batch(generator, seeds: list[int], psi: float, device: torch.device):
    latent = np.stack(
        [np.random.RandomState(seed).randn(generator.z_dim) for seed in seeds]
    ).astype(np.float32)
    z = torch.from_numpy(latent).to(device)
    labels = torch.zeros((len(seeds), generator.c_dim), device=device)
    generated = generator(z, labels, truncation_psi=psi, noise_mode="const")
    return (
        (generated.permute(0, 2, 3, 1) * 127.5 + 128)
        .clamp(0, 255)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )


def main() -> int:
    args = parse_args()
    if args.count < 1 or args.batch_size < 1:
        raise ValueError("--count and --batch-size must be positive.")
    if not 0 <= args.psi <= 2:
        raise ValueError("--psi must be between 0 and 2.")
    if args.psi == 0:
        raise ValueError(
            "psi=0 produces the same mean latent for every seed; use a value such as 0.7."
        )

    repo = args.repo.resolve()
    checkpoint = args.checkpoint.resolve()
    output = (
        args.output.resolve()
        if args.output
        else PROJECT_ROOT
        / "external"
        / "generated"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    generator_commit = prepare_generator_repo(repo)
    checkpoint_hash = sha256_file(checkpoint)
    generator = load_generator(repo, checkpoint, device)
    if int(generator.img_resolution) != 1024:
        raise ValueError(
            f"Expected a 1024px checkpoint; got {generator.img_resolution}px."
        )

    seeds = list(range(args.seed_start, args.seed_start + args.count))
    rows = []
    started = time.perf_counter()
    for offset in range(0, len(seeds), args.batch_size):
        batch_seeds = seeds[offset : offset + args.batch_size]
        images = generate_batch(generator, batch_seeds, args.psi, device)
        for seed, pixels in zip(batch_seeds, images):
            filename = f"seed{seed:05d}_psi{args.psi:.1f}.png"
            Image.fromarray(pixels, mode="RGB").save(output / filename)
            rows.append(
                {
                    "seed": seed,
                    "psi": args.psi,
                    "relative_path": filename,
                    "checkpoint_sha256": checkpoint_hash,
                    "generator_commit": generator_commit,
                    "device": str(device),
                }
            )
        print(f"Generated {len(rows)}/{len(seeds)} images")

    manifest_path = output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "count": args.count,
        "seed_start": args.seed_start,
        "psi": args.psi,
        "batch_size": args.batch_size,
        "device": str(device),
        "image_resolution": int(generator.img_resolution),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "generator_repository": STYLEGAN_REPO_URL,
        "generator_commit": generator_commit,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    archive_path = output.with_suffix(".zip")
    if not args.no_archive:
        with zipfile.ZipFile(
            archive_path, "w", compression=zipfile.ZIP_STORED
        ) as archive:
            for path in sorted(output.iterdir()):
                archive.write(path, arcname=f"{output.name}/{path.name}")

    print(f"\nDone: {len(rows)} images in {output}")
    print(f"Manifest: {manifest_path}")
    if not args.no_archive:
        print(f"Drive upload archive: {archive_path}")
    print(f"Checkpoint SHA256: {checkpoint_hash}")
    print(f"Elapsed: {metadata['elapsed_seconds']} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
