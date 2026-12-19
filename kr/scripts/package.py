import tarfile
import zipfile
from pathlib import Path

base = [Path("Makefile"), Path("textures/floor.data")]
for pattern in ("src/*.cpp", "src/*.cu", "include/*.hpp", "configs/*.txt"):
    base.extend(sorted(Path().glob(pattern)))
with tarfile.open("kp.tar", "w") as archive:
    for file in base:
        archive.add(file, arcname="kp/" + str(file))
with zipfile.ZipFile("KR_Colab.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    files = base + [Path("requirements.txt")]
    for pattern in (
        "README.md",
        "docs/*.md",
        "colab/*.ipynb",
        "tests/*.cpp",
        "tests/*.py",
        "scripts/*.py",
        "scripts/*.sh",
    ):
        files.extend(sorted(Path().glob(pattern)))
    for file in files:
        archive.write(file, "kr/" + str(file))
