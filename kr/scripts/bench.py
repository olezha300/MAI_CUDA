import csv
import platform
import statistics

from common import *


def points(full, gpu):
    sizes = ["160x120", "320x240", "640x480", "1280x720", "1920x1080"]
    launches = [
        "1x32",
        "8x64",
        "32x128",
        "64x256",
        "128x256",
        "256x256",
        "512x512",
        "1024x512",
        "1024x1024",
    ]
    factors = {
        "size": sizes,
        "depth": [0, 1, 2, 3, 5, 7, 10],
        "ssaa": [1, 2, 3, 4, 8],
        "lamps": [0, 1, 2, 5, 10, 15],
        "bounds": ["off", "on"],
    }
    if gpu:
        factors["launch"] = launches
    for key, values in factors.items():
        for value in values if full else values[:2]:
            a = config("benchmark")
            a[0] = "4"
            # Four identical frames in one process, first is warm-up.
            for j in (3, 4):
                a[j] = " ".join(a[j].split()[:3] + ["0"] * 7)
            if key == "size":
                a[2] = value.replace("x", " ") + " 52"
            elif key == "launch":
                a[2] = "64 48 52"
            else:
                a[2] = "96 72 52"
            if key == "depth":
                a[-1] = f"{value} 1"
            if key == "ssaa":
                a[-1] = f"3 {value}"
            if key == "lamps":
                for j in (5, 6, 7):
                    a[j] = a[j].rsplit(" ", 1)[0] + f" {value}"
            yield key, str(value), a


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    checkpoint(path)


def measure(full=True, gpu=True):
    raw = []
    summary = []
    binary = "./kp_bench" if gpu else "./kp_profile"
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                x.split(":")[-1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if "model name" in x
            ),
            cpu,
        )
    elif platform.system() == "Darwin":
        cpu = "Apple " + platform.machine()
    for key, value, a in points(full, gpu):
        env = os.environ.copy()
        for v in ["BLOCKS", "THREADS", "BRUTE"]:
            env.pop(v, None)
        if key == "launch":
            env["BLOCKS"], env["THREADS"] = value.split("x")
        if value == "off":
            env["BRUTE"] = "1"
        med = {}
        batch = []
        for mode in ["cpu", "gpu"] if gpu else ["cpu"]:
            folder = "work/" + mode
            info = {
                "factor": key,
                "value": value,
                "mode": mode,
                "device": cpu if mode == "cpu" else "CUDA",
                "build": binary + " -O3 C++17",
                "size": a[2],
                "depth_n": a[-1],
                "lamps": "/".join(x.split()[-1] for x in a[5:8]),
                "grid": value if key == "launch" else "256x128",
            }
            try:
                rows, log = render(a, folder, mode, binary, env)
            except RuntimeError as err:
                if (
                    mode != "gpu"
                    or key != "launch"
                    or not any(
                        x in str(err).lower()
                        for x in ["resources", "invalid configuration"]
                    )
                ):
                    raise
                batch.append(
                    dict(
                        **info,
                        repeat=0,
                        ms="",
                        rays="",
                        loop_ms="",
                        io_ms="",
                        kernel_ms="",
                        status=str(err),
                    )
                )
                print(value, err)
                continue
            if mode == "gpu":
                device = next(line for line in log if line.startswith("DEVICE"))
                info["device"] = device.split(" CC")[0][7:]
                (root / "device.txt").write_text(device)
                checkpoint(root / "device.txt")
            profiles = [x.split()[1:] for x in log if x.startswith("PROFILE ")]
            assert len(profiles) == 4
            if key == "bounds":
                data = (root / folder / "frame_0.data").read_bytes()
                if value == "off":
                    (root / f"{mode}_baseline.data").write_bytes(data)
                else:
                    assert data == (root / f"{mode}_baseline.data").read_bytes(), (
                        "bounds changed pixels"
                    )
            for i, row in enumerate(rows):
                _, ms, rays = row.split()
                loop, io, kernel = profiles[i]
                batch.append(
                    dict(
                        **info,
                        repeat=i,
                        ms=float(ms),
                        rays=int(rays),
                        loop_ms=float(loop),
                        io_ms=float(io),
                        kernel_ms=float(kernel) if mode == "gpu" else "",
                        status="ok" if i else "warmup",
                    )
                )
            runs = batch[-3:]
            times = [r["ms"] for r in runs]
            med[mode] = statistics.median(times)
            summary.append(
                {
                    "factor": key,
                    "value": value,
                    "mode": mode,
                    "ms": med[mode],
                    "min_ms": min(times),
                    "max_ms": max(times),
                    "rays": runs[0]["rays"],
                    "kernel_ms": statistics.median(r["kernel_ms"] for r in runs)
                    if mode == "gpu"
                    else "",
                    "alpha": statistics.median(
                        r["loop_ms"] / (r["ms"] + r["io_ms"]) for r in runs
                    )
                    if mode == "cpu"
                    else "",
                    "speedup": "",
                }
            )
        speed = med["cpu"] / med["gpu"] if "gpu" in med else ""
        for r in batch + summary[-len(med) :]:
            r["speedup"] = speed
        raw.extend(batch)
        table(root / "raw.csv", raw)
        table(root / "summary.csv", summary)
        print(key, value, med, flush=True)
    plot(summary)


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "size": "Разрешение",
        "depth": "Глубина",
        "ssaa": "SSAA, n",
        "lamps": "Ламп на ребро",
        "bounds": "Ограничивающие сферы",
        "launch": "Блоки × потоки",
    }
    for key, label in labels.items():
        data = [r for r in rows if r["factor"] == key]
        if not data:
            continue
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for mode, color in [("cpu", "#206184"), ("gpu", "#cb5729")]:
            group = [r for r in data if r["mode"] == mode]
            if not group:
                continue
            x = [r["value"] for r in group]
            ax.errorbar(
                x,
                [r["ms"] for r in group],
                yerr=[
                    [abs(r[j] - r["ms"]) for r in group] for j in ("min_ms", "max_ms")
                ],
                fmt="o-",
                capsize=4,
                color=color,
                label=mode.upper(),
            )
            if mode == "gpu":
                ax.plot(
                    x,
                    [r["kernel_ms"] for r in group],
                    "s--",
                    color="#258658",
                    label="Ядро",
                )
        ax.set(xlabel=label, ylabel="Медиана, мс (min–max)", yscale="log")
        ax.grid(alpha=0.22)
        ax.tick_params(axis="x", rotation=22)
        ax.legend()
        path = root / (key + ".png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        checkpoint(path)


if __name__ == "__main__":
    measure(gpu=False)
