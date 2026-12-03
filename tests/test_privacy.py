import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_privacy import violations


class PrivacyTests(unittest.TestCase):
    def test_images_and_models_are_rejected(self):
        for filename in (
            "face.jpg",
            "face.jpeg",
            "face.png",
            "model.pth",
            "data/a.txt",
        ):
            with self.subTest(filename=filename):
                self.assertTrue(violations(Path(filename)))

    def test_only_top_level_results_png_is_allowed(self):
        self.assertFalse(violations(Path("results/aggregate.png")))
        self.assertTrue(violations(Path("results/pairs/face.png")))

    def test_notebook_outputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "test.ipynb"
            notebook.write_text(
                json.dumps({"cells": [{"outputs": [{"text": "secret"}]}]})
            )
            self.assertTrue(violations(notebook))
            notebook.write_text(
                json.dumps({"cells": [{"outputs": [], "execution_count": None}]})
            )
            self.assertFalse(violations(notebook))


if __name__ == "__main__":
    unittest.main()
