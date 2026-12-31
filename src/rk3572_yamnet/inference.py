import wave

import numpy as np


def patches(path):
    with wave.open(path) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        samples = (
            np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("float32") / 32768
        )
    if not samples.size:
        raise ValueError("Empty WAV")
    # 96 STFT windows of 400 samples, step 160, with 48 frames of overlap.
    n = 1 + max(0, (len(samples) - 15600 + 7679) // 7680)
    samples = np.pad(samples, (0, 15600 + (n - 1) * 7680 - len(samples)))
    mel = np.log1p(np.arange(257)[:, None] * 16000 / 512 / 700)
    edges = np.linspace(np.log1p(125 / 700), np.log1p(7500 / 700), 66)
    bank = np.maximum(0, 1 - abs(mel - edges[1:-1]) / (edges[1] - edges[0]))
    window = np.hanning(401)[:-1]
    for i in range(n):
        chunk = samples[i * 7680 : i * 7680 + 15600]
        frames = np.lib.stride_tricks.sliding_window_view(chunk, 400)[::160]
        spectrum = abs(np.fft.rfft(frames * window, n=512))
        yield np.log(spectrum @ bank + 0.001).astype("float32")[None, None]


def top5(scores):
    return [{"id": int(i), "score": float(scores[i])} for i in np.argsort(-scores)[:5]]


def predict(stream, infer, folder):
    return [
        dict(start_s=round(i * 0.48, 2), top5=top5(infer(x)[0].reshape(521)))
        for i, x in enumerate(patches(stream))
    ]
