# Silero VAD on RK3572

Speech probability every 32 ms and speech intervals at 0.5. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

On first start the service downloads the [pinned Hugging Face export](https://huggingface.co/HanzoHuang/Silero-VAD-RKNN3/tree/80bbe7c9a40fe1059cdbbfdc75e54aa31337093b/RK3572/fp16) and caches it in a Docker volume. The service verifies `basis.npy`, `decoder.npz`, `silero.rknn`, `silero.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v silero-vad-models:/app/model ghcr.io/seeed-projects/recomputer-rk-sound/rk3572-silero-vad:latest
```

Open [the web demo](http://localhost:8000) and upload `mono-16k-pcm16.wav`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@mono-16k-pcm16.wav http://localhost:8000/api/models/silero-vad/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/silero-vad.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
