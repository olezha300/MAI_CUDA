import sys

import imageio_ffmpeg as ff
from common import *


def movie(name, mode="gpu", existing=False):
    a = config(name)
    count = int(a[0])
    fps = 30 if name == "final" else 16
    folder = Path(a[1]).parent
    folder.mkdir(exist_ok=True)
    stats = root / (name + ".tsv")
    (root / (name + ".txt")).write_text("\n".join(a) + "\n")
    checkpoint(root / (name + ".txt"))
    if not existing:
        binary = "./kp" if mode == "gpu" else "./kp_cpu"
        with (
            subprocess.Popen(
                [binary, "--" + mode],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc,
            stats.open("w") as out,
        ):
            proc.stdin.write("\n".join(a) + "\n")
            proc.stdin.close()
            for i, line in enumerate(proc.stdout):
                assert int(line.split("\t")[0]) == i
                out.write(line)
                out.flush()
                checkpoint(folder / f"frame_{i}.data")
                if i % 15 == 0:
                    checkpoint(stats)
                    print(name, i + 1, "/", count, flush=True)
            err = proc.stderr.read()
            if proc.wait() or err:
                raise RuntimeError(err)
    checkpoint(stats)
    assert len(stats.read_text().splitlines()) == count
    for i in range(count):
        img = image(folder / f"frame_{i}.data")
        assert img.size == tuple(map(int, a[2].split()[:2]))
        if i in (0, count // 2, count - 1):
            img.save(root / f"{'zoom' if name == 'zoom' else 'view'}_{i}.png")
    dest = root / (name + ".mp4")
    cmd = [
        ff.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        "x".join(a[2].split()[:2]),
        "-r",
        str(fps),
        "-i",
        "-",
        "-frames:v",
        str(count),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    (root / ("zoom_ffmpeg.txt" if name == "zoom" else "ffmpeg.txt")).write_text(
        " ".join(["ffmpeg"] + cmd[1:]) + "\nstdin: RGBA frames without headers"
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(count):
            encoder.stdin.write((folder / f"frame_{i}.data").read_bytes()[8:])
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")
    frames, seconds = ff.count_frames_and_secs(str(dest))
    assert frames == count and abs(seconds - count / fps) < 0.1, (frames, seconds)
    print(dest, frames, seconds, dest.stat().st_size)
    checkpoint(dest)


if __name__ == "__main__":
    movie(
        "zoom" if "--zoom" in sys.argv else "preview", "cpu", "--existing" in sys.argv
    )
