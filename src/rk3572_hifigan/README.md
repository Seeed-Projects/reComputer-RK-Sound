# HiFi-GAN on RK3572

22.05 kHz waveform from mel features only. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

Supply your licensed RK3572 export in `./model/` before starting. The weights are distributed separately and no public download is configured. The service verifies `vocoder.rknn`, `vocoder.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v "$PWD/model:/app/model:ro" ghcr.io/seeed-projects/recomputer-rk-sound/rk3572-hifigan:latest
```

Open [the web demo](http://localhost:8000) and upload `mel.npy`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@mel.npy http://localhost:8000/api/models/hifigan/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/hifigan.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
