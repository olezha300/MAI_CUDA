import csv

import numpy as np
from common import *


def compare(a, b, name, writer):
    x = np.asarray(image(a), dtype=np.int16)
    y = np.asarray(image(b), dtype=np.int16)
    diff = np.abs(x - y)
    fraction = (diff.max(axis=2) > 3).mean()
    Image.fromarray(np.minimum(255, 8 * diff).astype("uint8")).save(
        root / (name + "_diff.png")
    )
    writer.writerow([name, int(diff.max()), float(diff.mean()), float(fraction)])
    if diff.mean() > 1 or fraction > 0.02:
        raise AssertionError(f"{name}: RGB MAE {diff.mean()}, fraction {fraction}")


def verify():
    a = config("test")
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scene", "max_rgb", "mae", "fraction_gt_3"])
        for name in ("test", "tilted", "deep"):
            b = a.copy()
            if name == "tilted":
                b[8] = b[8].replace("9 -9 0", "9 -9 -2")
                b[-1] = "2 2"
            elif name == "deep":
                b = config("closeup")
                b[2] = "80 44 36"
            for mode in ("cpu", "gpu"):
                render(b, name + "/" + mode, mode)
            for i in range(int(b[0])):
                path = root / name
                compare(
                    path / "cpu" / f"frame_{i}.data",
                    path / "gpu" / f"frame_{i}.data",
                    name + str(i),
                    writer,
                )
        render(a, "implicit", "")
        for i in range(int(a[0])):
            assert (root / "implicit" / f"frame_{i}.data").read_bytes() == (
                root / "test/gpu" / f"frame_{i}.data"
            ).read_bytes()
    checkpoint(root / "comparison.csv")
    print((root / "comparison.csv").read_text())


def gallery(mode):
    for name in ("depth1", "depth10", "ssaa1", "ssaa3", "scene"):
        a = config("closeup" if name.startswith("depth") else "default")
        a[0] = "1"
        if name.startswith("depth"):
            a[-1] = name[5:] + " 2"
        elif name.startswith("ssaa"):
            a[2] = "240 136 52"
            a[-1] = "4 " + name[-1]
        render(a, name, mode, "./kp_cpu" if mode == "cpu" else "./kp")
        path = root / (name + ".png")
        image(root / name / "frame_0.data").save(path)
        checkpoint(path)


if __name__ == "__main__":
    import sys

    if "--cpu" in sys.argv:
        gallery("cpu")
    else:
        verify()
