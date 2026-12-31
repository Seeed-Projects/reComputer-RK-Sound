"""Run a pinned RK3572 model from Hugging Face or a verified local export."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

from tasks import predict

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path}. Replace the file with the pinned export."
        )


def resolve(root, spec, offline=False):
    folder = root / "RK3572" / spec["variant"]
    for name, digest in spec["files"].items():
        path = folder / name
        if not path.exists():
            if offline or "repo" not in spec:
                raise FileNotFoundError(
                    f"Missing {path}. Mount the matching export under /models."
                )
            folder.mkdir(parents=True, exist_ok=True)
            relative = path.relative_to(root).as_posix()
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{relative}"
            print(f"Fetching {relative}", file=sys.stderr)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp) / name
                with urlopen(url, timeout=60) as response, part.open("xb") as out:
                    shutil.copyfileobj(response, out)
                check(part, digest)
                os.replace(part, path)
        else:
            check(path, digest)
    return folder


@contextmanager
def session(folder, name):
    import numpy as np
    from rknn3lite.api import RKNN3Lite

    net = RKNN3Lite()
    try:
        if net.load_rknn(str(folder / f"{name}.rknn"), str(folder / f"{name}.weight")):
            raise RuntimeError(f"Cannot load {name}")
        if net.init_runtime(target="rk3572", core_mask=1):
            raise RuntimeError("RK3572 initialization failed")

        def infer(x):
            layout = "nhwc" if name == "yunet" else "nchw"
            values = net.inference(
                inputs=[np.ascontiguousarray(x)], data_format=[layout]
            )
            count = {"yunet": 12, "pose": 5}.get(name, 1)
            if (
                values is None
                or len(values) != count
                or not all(np.isfinite(y).all() for y in values)
            ):
                raise RuntimeError(f"Invalid {name} outputs")
            return values

        yield infer
    finally:
        net.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*MODELS, "doctor", "list"])
    parser.add_argument("--models", type=Path, default=Path("/models"))
    parser.add_argument(
        "--offline", action="store_true", help="Never download missing models"
    )
    parser.add_argument(
        "--fetch-only", action="store_true", help="Verify files without opening the NPU"
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--frames", type=int, default=0, help="Silero frame cap (0 means full file)"
    )
    args = parser.parse_args()
    if args.task == "list":
        print(json.dumps(MODELS, indent=2))
        return
    if args.task != "doctor":
        if not args.fetch_only:
            if args.input is None or not args.input.is_file():
                parser.error("Supply a readable --input file")
            if args.task == "vocoder" and args.output is None:
                parser.error("The vocoder needs --output")
            if args.frames < 0:
                parser.error("Frame limit must be nonnegative")
        folder = resolve(args.models, MODELS[args.task], args.offline)
        if args.fetch_only:
            print(json.dumps({"task": args.task, "verified": True, "inference": False}))
            return
    # Use the pinned parent image's native SDK selector and ARM64 device probe.
    sys.path.insert(0, "/opt/rk3572-runtime")
    import runtime

    try:
        info = runtime.probe()
    except runtime.Failure as exc:
        raise RuntimeError(f"{exc.code}: {exc}") from exc
    result = info if args.task == "doctor" else predict(args, folder, session)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
