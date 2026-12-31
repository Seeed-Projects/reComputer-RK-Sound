# Shared Seeed RK3572 runtime 1.1.0 (linux/arm64).
FROM ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-runtime@sha256:d6c1053d778812bb2d7f2ccbb084cfa927d1d85d8efb3248758fe74a1d8b84ec
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY run.py tasks.py models.json test_demo.py ./
ENTRYPOINT ["python3", "/app/run.py"]
CMD ["--help"]
