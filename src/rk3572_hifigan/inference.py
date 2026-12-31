import base64
import io
import wave

import numpy as np


def predict(stream, infer, folder):
    x = np.load(stream, allow_pickle=False)
    if (
        not isinstance(x, np.ndarray)
        or x.shape != (1, 80, 64)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite float32 mel [1,80,64]")
    samples = infer(x)[0].reshape(16384)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 22050, 0, "NONE", "NONE"))
        wav.writeframes(
            (np.clip(samples.astype(float), -1, 1) * 32767).astype("<i2").tobytes()
        )
    return dict(samples=len(samples), wav=base64.b64encode(out.getvalue()).decode())
