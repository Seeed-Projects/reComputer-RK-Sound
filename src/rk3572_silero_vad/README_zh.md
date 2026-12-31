# RK3572 · Silero VAD

需要带 NPU 驱动的 RK3572 和 Docker。首次启动会从 Hugging Face 下载并校验模型。文件列表为 `basis.npy`, `decoder.npz`, `silero.rknn`, `silero.weight`。

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v silero-vad-models:/app/model ghcr.io/seeed-projects/recomputer-rk-sound/rk3572-silero-vad:latest
```

打开 [Web 页面](http://localhost:8000)，上传 `mono-16k-pcm16.wav`。查看 [接口文档](http://localhost:8000/docs) 或运行 `docker compose up --build` 在本地构建。
