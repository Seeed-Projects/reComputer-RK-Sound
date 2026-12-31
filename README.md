# reComputer-RK-Sound

Voice activity detection, sound classification and vocoder inference on RK3572.

Run these commands on **Linux ARM64 with an RK3572 NPU**. The image uses the [Seeed RKNN3 1.1.0 runtime](https://github.com/Seeed-Projects/reComputer-RK-CV/tree/66605e22a8d7f8564a75821378e589fc8601cd5d/runtime/rk3572). No host Python installation is needed for inference.

| Task | Model source | Result |
| --- | --- | --- |
| `silero` | [Silero VAD](https://huggingface.co/HanzoHuang/Silero-VAD-RKNN3) | Speech probability per 32 ms frame. Use `--frames 100` to cap the run. |
| `sound` | Local YAMNet | Five highest-scoring AudioSet IDs per patch at 0.48 s intervals |
| `vocoder` | Local HiFi-GAN | 16,384 waveform samples per float32 mel window of shape `(1, 80, 64)`. This is the vocoder stage, not a text frontend. |

## Run a sample

Use a working directory containing a 16 kHz mono PCM16 WAV named `speech.wav`. Reserve the NPU before inference. The first run downloads just the selected model from a pinned Hugging Face revision. The cache stays on the host.

```bash
IMAGE=ghcr.io/seeed-projects/recomputer-rk-sound/rk3572-audio:latest
mkdir -p models output
docker run --rm -v "$PWD/models:/models" "$IMAGE" silero --fetch-only

demo() {
  docker run --rm --cap-drop ALL --security-opt no-new-privileges \
    --device /dev/rknpu3:/dev/rknpu3:rw \
    --device /dev/dma_heap/system:/dev/dma_heap/system:rw \
    -v "$PWD/models:/models" -v "$PWD:/input:ro" -v "$PWD/output:/output" \
    "$IMAGE" "$@"
}
demo doctor
demo silero --offline --input /input/speech.wav
```

`doctor` checks the native device and runtime. `--fetch-only` checks the model files without opening a device. For disconnected inference, prepare the cache first and add `--network none` before `"$IMAGE"` in the function. Use fresh output paths. The demos refuse to overwrite existing outputs.

## Other tasks

Silero computes the input spectrum on CPU, runs the encoder on the NPU for nonzero spectra and updates the recurrent state on every frame. A completely silent file can use only the cached silence embedding. Use speech to exercise the accelerator.

For local exports, place `sound.rknn`, `sound.weight` or the `vocoder.rknn` and `vocoder.weight` pair under `models/RK3572/fp16/`. Use a 16 kHz mono PCM16 WAV for YAMNet. Supply one matching HiFi-GAN mel window as a NumPy file for the vocoder.

```bash
demo sound --input /input/speech.wav
demo vocoder --input /input/mel.npy --output /output/waveform.npy
```

## Build and test

Run from the repository root. The Dockerfile copies only Python source, tests and model metadata. Model files stay outside Git and the image. `models.json` pins paths and SHA-256 digests for all tasks. Local-only models must match those digests.

```bash
docker build --platform linux/arm64 -t "$IMAGE" -f docker/rk3572/audio.dockerfile src/rk3572_audio
docker run --rm "$IMAGE" list
docker run --rm --network none --entrypoint python3 "$IMAGE" -B -m unittest -v test_demo
```

GitHub Actions builds on ARM64, runs synthetic tests, and verifies online downloads and offline reuse. Pull requests only test. A successful main build publishes the commit tag and `latest` to GHCR.

The model files were checked on RK3572 with the native model-test CLI. This Docker entry point uses RKNN3 Lite. CI does not have an NPU and cannot validate board inference.
