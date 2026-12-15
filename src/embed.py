"""Create identity embeddings from aligned face crops."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class Embedder(ABC):
    """Common interface for all face-recognition models."""

    name: str
    dim: int = 512

    @abstractmethod
    def embed(self, crops_bgr: np.ndarray) -> np.ndarray:
        """Embed N x 112 x 112 x 3 uint8 BGR aligned crops."""


def _get(cfg: Any, *keys: str, default: Any = None) -> Any:
    value = cfg
    for key in keys:
        if isinstance(value, Mapping):
            value = value.get(key, default)
        else:
            value = getattr(value, key, default)
        if value is default:
            return default
    return value


def _embedding_config(cfg: Any) -> Any:
    return _get(cfg, "embedding", default=cfg)


def _prepare(crops_bgr: np.ndarray, input_size: int) -> np.ndarray:
    crops = np.asarray(crops_bgr)
    expected = (input_size, input_size, 3)
    if crops.ndim != 4 or crops.shape[1:] != expected:
        raise ValueError(f"Expected N x {input_size} x {input_size} x 3, got {crops.shape}")
    if crops.dtype != np.uint8:
        raise TypeError(f"Expected uint8 crops, got {crops.dtype}")
    rgb = crops[..., ::-1].copy()
    return (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5


def _validate_config(cfg: Any) -> None:
    if _get(cfg, "color", default="rgb") != "rgb":
        raise ValueError("The embedding pipeline requires color=rgb")


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("The embedding model returned a zero vector")
    return (values / norms).astype(np.float32, copy=False)


class _TorchEmbedder(Embedder):
    def __init__(self, cfg: Any, model: Any, name: str) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover
            raise RuntimeError("ElasticFace requires PyTorch") from error

        self._torch = torch
        self._model = model.eval()
        self.name = name
        _validate_config(cfg)
        self._input_size = int(_get(cfg, "input_size", default=112))
        self._batch_size = int(_get(cfg, "batch_size", default=128))
        self._flip_tta = bool(_get(cfg, "flip_tta", default=False))
        if _get(cfg, "precision", default="fp32") != "fp32":
            raise ValueError("Only precision=fp32 is supported by the primary pipeline")
        self._device = torch.device(_get(cfg, "device", default="cpu"))
        self._model.to(self._device)

    def _infer(self, prepared: np.ndarray) -> np.ndarray:
        outputs: list[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, len(prepared), self._batch_size):
                batch = prepared[start : start + self._batch_size]
                tensor = self._torch.from_numpy(batch).permute(0, 3, 1, 2)
                tensor = tensor.to(self._device, dtype=self._torch.float32)
                result = self._model(tensor)
                if isinstance(result, (tuple, list)):
                    result = result[0]
                outputs.append(result.detach().float().cpu().numpy())
        if not outputs:
            return np.empty((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.concatenate(outputs, axis=0))

    def embed(self, crops_bgr: np.ndarray) -> np.ndarray:
        prepared = _prepare(crops_bgr, self._input_size)
        embeddings = self._infer(prepared)
        if self._flip_tta:
            flipped = prepared[:, :, ::-1, :].copy()
            embeddings = _l2_normalize(embeddings + self._infer(flipped))
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Expected {self.dim}-D output, got {embeddings.shape[1]}-D")
        return embeddings


def _load_elasticface(cfg: Any) -> Embedder:
    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("ElasticFace requires PyTorch") from error

    backbone_file = Path(
        _get(cfg, "backbone_file", default="external/ElasticFace/backbones/iresnet.py")
    )
    if not backbone_file.is_file():
        raise FileNotFoundError(
            "ElasticFace backbone missing. Clone https://github.com/fdbtrs/ElasticFace "
            f"and pass embedding.backbone_file; looked for {backbone_file}"
        )
    spec = importlib.util.spec_from_file_location("elasticface_iresnet", backbone_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ElasticFace backbone from {backbone_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constructor = getattr(module, "iresnet100", None)
    if constructor is None:
        raise AttributeError("ElasticFace iresnet.py does not expose iresnet100")
    model = constructor(num_features=512)
    checkpoint = Path(_get(cfg, "checkpoint", default=""))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ElasticFace checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return _TorchEmbedder(cfg, model, "elasticface_arc")


class _OnnxEmbedder(Embedder):
    def __init__(self, cfg: Any) -> None:
        try:
            import importlib

            ort = importlib.import_module("onnxruntime")
        except ImportError as error:  # pragma: no cover
            raise RuntimeError("arcface_r50 requires the optional onnxruntime package") from error
        checkpoint = Path(_get(cfg, "checkpoint", default=""))
        self._session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self.name = "arcface_r50"
        _validate_config(cfg)
        self._input_size = int(_get(cfg, "input_size", default=112))
        self._batch_size = int(_get(cfg, "batch_size", default=128))
        self._flip_tta = bool(_get(cfg, "flip_tta", default=False))

    def _infer(self, prepared: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            outputs.append(
                self._session.run(None, {self._input: batch.transpose(0, 3, 1, 2)})[0]
            )
        if not outputs:
            return np.empty((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.concatenate(outputs, axis=0))

    def embed(self, crops_bgr: np.ndarray) -> np.ndarray:
        prepared = _prepare(crops_bgr, self._input_size)
        embeddings = self._infer(prepared)
        if self._flip_tta:
            flipped = prepared[:, :, ::-1, :].copy()
            embeddings = _l2_normalize(embeddings + self._infer(flipped))
        return embeddings


def get_embedder(cfg: Any) -> Embedder:
    """Build the configured embedding model."""
    embedding_cfg = _embedding_config(cfg)
    model_name = _get(embedding_cfg, "model", default="elasticface_arc")
    if model_name == "elasticface_arc":
        return _load_elasticface(embedding_cfg)
    if model_name == "arcface_r50":
        return _OnnxEmbedder(embedding_cfg)
    raise ValueError(f"Unknown embedding model: {model_name}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def embed_set(set_name: str, cfg: Any) -> Path:
    """Embed aligned/<set_name>.npz and write the private output NPZ."""
    embedding_cfg = _embedding_config(cfg)
    data_root = Path(
        _get(cfg, "data_root", default=os.environ.get("P6_DATA_ROOT", "P6_data"))
    )
    aligned_dir = Path(_get(embedding_cfg, "aligned_dir", default=data_root / "aligned"))
    output_dir = Path(_get(embedding_cfg, "output_dir", default=data_root / "embeddings"))
    source = aligned_dir / f"{set_name}.npz"
    if not source.is_file():
        raise FileNotFoundError(f"Aligned set not found: {source}")
    with np.load(source, allow_pickle=False) as data:
        crop_key = "crops" if "crops" in data else "images"
        crops = data[crop_key]
        paths = data["paths"]
        ids = data["ids"] if "ids" in data else np.arange(len(crops))
    embedder = get_embedder(cfg)
    embeddings = embedder.embed(crops)
    checkpoint = Path(_get(embedding_cfg, "checkpoint", default=""))
    config_for_hash = json.dumps(embedding_cfg, sort_keys=True, default=str)
    metadata = {
        "model": embedder.name,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint.is_file() else "unknown",
        "flip_tta": bool(_get(embedding_cfg, "flip_tta", default=False)),
        "config_hash": hashlib.sha256(config_for_hash.encode()).hexdigest(),
        "git_commit": _git_commit(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
    }
    destination = output_dir / embedder.name / f"{set_name}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        emb=embeddings,
        paths=paths,
        ids=ids,
        meta=json.dumps(metadata, sort_keys=True),
    )
    return destination


def load_config(path: Path) -> dict[str, Any]:
    """Load the shared YAML configuration without making YAML a module import."""
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("Config loading requires PyYAML") from error
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a mapping in config: {path}")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set_name")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data_root is not None:
        cfg["data_root"] = args.data_root
    print(embed_set(args.set_name, cfg))


if __name__ == "__main__":
    main()