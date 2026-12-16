"""Download the filtered CelebA reference subset via Hugging Face streaming."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset

DEFAULT_FILTER_LIST = Path("results/gefilterte_500_bilder.txt")
DEFAULT_OUTPUT_DIR = Path("private_qualitative/celeba_subset")
DATASET_NAME = "nielsr/CelebA-faces"


def load_target_filenames(filter_list_path: Path) -> set[str]:
    """Read target image filenames (one per line) from ``filter_list_path``."""
    if not filter_list_path.is_file():
        raise FileNotFoundError(f"Filter list not found: {filter_list_path}")
    filenames = {
        line.strip()
        for line in filter_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not filenames:
        raise ValueError(f"Filter list is empty: {filter_list_path}")
    return filenames


def download_celeba_subset(
    filter_list_path: Path = DEFAULT_FILTER_LIST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_name: str = DATASET_NAME,
) -> tuple[int, int]:
    """Stream CelebA faces and save only the images listed in ``filter_list_path``."""
    target_filenames = load_target_filenames(filter_list_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(dataset_name, split="train", streaming=True)

    saved = 0
    total_targets = len(target_filenames)
    for idx, entry in enumerate(dataset, start=1):
        filename = f"{idx:06d}.jpg"
        if filename in target_filenames:
            destination = output_dir / filename
            entry["image"].save(destination)
            saved += 1
            if saved % 50 == 0 or saved == total_targets:
                print(f"Saved {saved}/{total_targets} images (scanned {idx})...")
            if saved == total_targets:
                break

    print(f"Fertig! {saved} Bilder nach {output_dir} heruntergeladen.")
    return saved, total_targets


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Download filtered CelebA subset into "
            "private_qualitative/celeba_subset/."
        )
    )
    parser.add_argument(
        "--filter-list",
        type=Path,
        default=DEFAULT_FILTER_LIST,
        help="Path to the newline-separated list of target CelebA filenames.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Target directory for downloaded reference images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    saved, total_targets = download_celeba_subset(
        filter_list_path=args.filter_list,
        output_dir=args.output_dir,
    )
    return 0 if saved == total_targets else 1


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid macOS C++/Rust thread teardown hang when exiting streaming early.
    os._exit(exit_code)
