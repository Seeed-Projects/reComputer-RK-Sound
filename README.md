# reComputer-RK-Sound

Each RK3572 demo includes a web interface, Docker command and REST API. Select a project for its input format and model requirements.

| Project | Output | Model source |
|---|---|---|
| [Silero VAD](src/rk3572_silero_vad) | Speech probability every 32 ms and speech intervals at 0.5 | Hugging Face |
| [HiFi-GAN](src/rk3572_hifigan) | 22.05 kHz waveform from mel features only | Local mount |
| [YAMNet](src/rk3572_yamnet) | Top five AudioSet class IDs per 0.48 s hop | Local mount |
