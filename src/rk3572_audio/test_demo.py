import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import run
import tasks


class ModelTest(unittest.TestCase):
    def test_list_without_device(self):
        result = subprocess.check_output([sys.executable, run.__file__, "list"])
        self.assertEqual(json.loads(result), run.MODELS)
        for spec in run.MODELS.values():
            if "repo" in spec:
                self.assertRegex(spec["revision"], r"^[a-f0-9]{40}$")
            for digest in spec["files"].values():
                self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_cache_and_integrity(self):
        data = b"synthetic data"
        spec = {
            "repo": "owner/name",
            "revision": "a" * 40,
            "variant": "fp16",
            "files": {"test.rknn": hashlib.sha256(data).hexdigest()},
        }
        with tempfile.TemporaryDirectory() as d, patch("run.urlopen") as get:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                run.resolve(root, spec, True)
            get.assert_not_called()
            get.return_value = io.BytesIO(b"bad")
            with self.assertRaises(ValueError):
                run.resolve(root, spec)
            self.assertFalse((root / "RK3572/fp16/test.rknn").exists())
            get.return_value = io.BytesIO(data)
            folder = run.resolve(root, spec)
            self.assertEqual(run.resolve(root, spec, True), folder)
            self.assertEqual(get.call_count, 2)
            (folder / "test.rknn").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                run.resolve(root, spec, True)

    def test_audio_outputs(self):
        import wave

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wav = root / "input.wav"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(np.ones(512, dtype="<i2").tobytes())
            (mel,) = tasks.patches(wav)
            self.assertEqual(mel.shape, (1, 1, 96, 64))
            np.save(root / "basis.npy", np.ones((258, 256), np.float32))
            weights = {
                "silence": np.zeros((1, 128)),
                "decoder.decoder.2.weight": np.zeros((1, 128, 1)),
                "decoder.decoder.2.bias": np.zeros(1),
            }
            for suffix in ("ih", "hh"):
                weights["decoder.rnn.weight_" + suffix] = np.zeros((512, 128))
                weights["decoder.rnn.bias_" + suffix] = np.zeros(512)
            np.savez(root / "decoder.npz", **weights)
            calls = []

            def encode(x):
                calls.append(x.shape)
                return [np.zeros(128)]

            self.assertEqual(
                tasks.vad(str(wav), encode, 0, root)["probabilities"], [0.5]
            )
            self.assertEqual(calls, [(1, 129, 1, 4)])
            args = SimpleNamespace(
                task="vocoder", input=root / "x.npy", output=root / "y.npy"
            )
            np.save(args.input, np.zeros((1, 80, 64), np.float32))
            tasks.process(
                args, root, tasks.prepare(args, root), lambda x: [np.zeros(16384)]
            )
            self.assertEqual(np.load(args.output).shape, (16384,))
