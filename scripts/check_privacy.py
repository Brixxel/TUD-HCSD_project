import json
import sys
from pathlib import Path


def violations(path: Path) -> list[str]:
    errors = []
    normalized = path.as_posix().removeprefix("./")
    forbidden_parts = {"data", "private_qualitative", "external", "P6_data"}
    forbidden_suffixes = {
        ".jpg",
        ".jpeg",
        ".pkl",
        ".pth",
        ".pt",
        ".onnx",
        ".npy",
        ".npz",
    }
    if forbidden_parts.intersection(path.parts) or path.name == ".env":
        errors.append("private data or secrets path")
    if path.suffix.lower() in forbidden_suffixes:
        errors.append("data/model artifact")
    if path.suffix.lower() == ".png" and not (
        normalized.startswith("results/") and len(path.parts) == 2
    ):
        errors.append("PNG outside aggregated results directory")
    if path.suffix.lower() == ".ipynb":
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            if any(
                cell.get("outputs") or cell.get("execution_count") is not None
                for cell in notebook.get("cells", [])
            ):
                errors.append("notebook outputs/execution counts must be cleared")
            if any(cell.get("attachments") for cell in notebook.get("cells", [])):
                errors.append("embedded notebook attachments are prohibited")
        except (ValueError, OSError) as error:
            errors.append(f"invalid notebook: {error}")
    return errors


def main() -> int:
    failed = False
    for filename in sys.argv[1:]:
        for error in violations(Path(filename)):
            print(f"{filename}: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
