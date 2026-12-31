import wave


def top5(scores):
    import numpy as np

    return [{"id": int(i), "score": float(scores[i])} for i in np.argsort(-scores)[:5]]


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
    return {"frame_ms": 32, "probabilities": scores}


def patches(path):
    import numpy as np

    with wave.open(str(path)) as f:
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


def prepare(args, folder):
    import numpy as np

    if args.task in ("silero", "sound"):
        return str(args.input)
    x = np.load(args.input, allow_pickle=False)
    shape = (1, 80, 64)
    if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite float32 mel features {shape}")
    return np.ascontiguousarray(x)


def predict(args, folder, session):
    data = prepare(args, folder)
    with session(folder, args.task) as infer:
        return process(args, folder, data, infer)


def process(args, folder, data, infer):
    import numpy as np

    if args.task == "silero":
        return vad(data, infer, args.frames, folder)
    if args.task == "sound":
        return [
            {"start_s": round(i * 0.48, 2), "top5": top5(infer(x)[0].reshape(521))}
            for i, x in enumerate(patches(data))
        ]
    output = infer(data)[0].reshape(16384)
    with args.output.open("xb") as stream:
        np.save(stream, output)
    return {"shape": output.shape}
