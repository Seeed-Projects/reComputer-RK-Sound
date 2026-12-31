import wave

import numpy as np


def vad(path, infer, limit, folder):
    import numpy as np

    with wave.open(path) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Expected mono 16 kHz PCM16 WAV")
        samples = (
            np.frombuffer(
                wav.readframes(limit * 512 if limit else wav.getnframes()), dtype="<i2"
            ).astype("float32")
            / 32768
        )
    basis = np.load(folder / "basis.npy")
    with np.load(folder / "decoder.npz") as data:
        weights = dict(data)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    h = c = np.zeros((1, 128), np.float32)
    padded = np.pad(samples, (64, (-len(samples)) % 512))
    scores = []
    for start in range(0, len(samples), 512):
        frame = np.pad(padded[start : start + 576], (0, 64), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(frame, 256)[::128]
        real, imag = np.split(basis @ windows.T, 2)
        spectrum = np.hypot(real, imag)[None, :, None, :]
        # Cache the constant FP32 response for digital silence. Include the
        # context in the test and always advance the recurrent state.
        if spectrum.any():
            x = infer(spectrum)[0].reshape(1, 128).astype("float32")
        else:
            x = weights["silence"]
        r = "decoder.rnn."
        gates = x @ weights[r + "weight_ih"].T + weights[r + "bias_ih"]
        gates += h @ weights[r + "weight_hh"].T + weights[r + "bias_hh"]
        i, f, g, o = np.split(gates, 4, axis=1)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        d = "decoder.decoder.2."
        logit = (
            np.maximum(0, h) @ weights[d + "weight"][:, :, 0].T + weights[d + "bias"]
        )
        scores.append(float(sigmoid(logit).item()))
    return dict(frame_ms=32, probabilities=scores)


def predict(stream, infer, folder):
    result = vad(stream, infer, None, folder)
    if not result["probabilities"]:
        raise ValueError("Empty audio")
    active = np.array(result["probabilities"]) >= 0.5
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    result["speech_ms"] = (edges.reshape(-1, 2) * 32).tolist()
    return result
