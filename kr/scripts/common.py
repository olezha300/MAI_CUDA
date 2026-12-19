import os
import shutil
import struct
import subprocess
from pathlib import Path

from PIL import Image

root = Path("results")
root.mkdir(exist_ok=True)


def checkpoint(path):
    if os.getenv("KR_DRIVE"):
        dest = Path(os.environ["KR_DRIVE"]) / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)


def config(name):
    return Path("configs", name + ".txt").read_text().splitlines()


def image(path):
    data = path.read_bytes()
    w, h = struct.unpack("<ii", data[:8])
    if (
        len(data) != 8 + 4 * w * h
        or w <= 0
        or h <= 0
        or any(a != 255 for a in data[11::4])
    ):
        raise ValueError(path)
    return Image.frombytes("RGBA", (w, h), data[8:]).convert("RGB")


def render(lines, name, mode, binary="./kp", env=None):
    folder = root / name
    folder.mkdir(exist_ok=True, parents=True)
    lines = lines.copy()
    lines[1] = str(folder / "frame_%d.data")
    text = "\n".join(lines) + "\n"
    (folder / "input.txt").write_text(text)
    args = [binary] + (["--" + mode] if mode else [])
    proc = subprocess.run(
        args, input=text, capture_output=True, text=True, env=env, check=True
    )
    (folder / "time.tsv").write_text(proc.stdout)
    (folder / "stderr.txt").write_text(proc.stderr)
    if "ERROR:" in proc.stderr or (env is None and proc.stderr):
        raise RuntimeError(proc.stderr)
    rows = proc.stdout.splitlines()
    assert len(rows) == int(lines[0]), proc.stderr
    for i, row in enumerate(rows):
        j, ms, rays = row.split("\t")
        assert int(j) == i and float(ms) > 0 and int(rays) > 0
        assert image(folder / f"frame_{i}.data").size == tuple(
            map(int, lines[2].split()[:2])
        )
    return rows, proc.stderr.splitlines()
