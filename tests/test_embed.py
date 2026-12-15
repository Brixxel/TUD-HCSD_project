import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - test environment dependent
    torch = None

from src import embed


@unittest.skipIf(torch is None, "PyTorch is required for embedding tests")
class EmbedderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(112 * 112 * 3, 512, bias=False)
        )
        self.crops = np.random.default_rng(4).integers(
            0, 256, (64, 112, 112, 3), dtype=np.uint8
        )

    def test_embeddings_are_normalized_and_512_dimensional(self):
        result = embed._TorchEmbedder({"batch_size": 16}, self.model, "test").embed(
            self.crops
        )
        self.assertEqual(result.shape, (64, 512))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-5)

    def test_embedding_is_deterministic_and_batch_independent(self):
        one = embed._TorchEmbedder({"batch_size": 1}, self.model, "test").embed(
            self.crops
        )
        large = embed._TorchEmbedder({"batch_size": 64}, self.model, "test").embed(
            self.crops
        )
        repeat = embed._TorchEmbedder({"batch_size": 1}, self.model, "test").embed(
            self.crops[:1]
        )
        np.testing.assert_array_equal(one[:1], repeat)
        self.assertLess(np.max(np.abs(one - large)), 1e-4)

    def test_flip_tta_keeps_mirrored_face_close(self):
        result = embed._TorchEmbedder(
            {"batch_size": 16, "flip_tta": True}, self.model, "test"
        ).embed(self.crops[:1])
        mirrored = self.crops[:1, :, ::-1, :].copy()
        mirrored_result = embed._TorchEmbedder(
            {"batch_size": 16, "flip_tta": True}, self.model, "test"
        ).embed(mirrored)
        similarity = float((result @ mirrored_result.T)[0, 0])
        self.assertGreater(similarity, 0.0)


class EmbedSetTests(unittest.TestCase):
    def test_rejects_non_rgb_configuration(self):
        with self.assertRaises(ValueError):
            embed._validate_config({"color": "bgr"})

    def test_writes_embeddings_and_metadata_without_refiltering(self):
        class FakeEmbedder:
            name = "fake"

            def embed(self, crops):
                return np.ones((len(crops), 512), dtype=np.float32) / np.sqrt(512)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            aligned = root / "aligned"
            aligned.mkdir()
            np.savez(
                aligned / "demo.npz",
                crops=np.zeros((2, 112, 112, 3), dtype=np.uint8),
                paths=np.array(["a.jpg", "b.jpg"]),
                ids=np.array(["a", "b"]),
            )
            cfg = {"data_root": root, "embedding": {"model": "fake"}}
            with patch.object(embed, "get_embedder", return_value=FakeEmbedder()):
                destination = embed.embed_set("demo", cfg)
            with np.load(destination) as result:
                self.assertEqual(result["emb"].shape, (2, 512))
                self.assertEqual(result["paths"].tolist(), ["a.jpg", "b.jpg"])
                metadata = json.loads(str(result["meta"]))
            self.assertEqual(metadata["model"], "fake")


if __name__ == "__main__":
    unittest.main()