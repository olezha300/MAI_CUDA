# Конвертер PNG/JPG <-> .data
#   python3 conv.py to_data  img.png  img.data
#   python3 conv.py to_image img.data img.png
import struct
import sys

from PIL import Image


def to_data(src, dst):
    img = Image.open(src).convert("RGBA")
    w, h = img.size
    with open(dst, "wb") as f:
        f.write(struct.pack("<ii", w, h))
        f.write(img.tobytes())


def to_image(src, dst):
    with open(src, "rb") as f:
        w, h = struct.unpack("<ii", f.read(8))
        raw = f.read(w * h * 4)
    Image.frombytes("RGBA", (w, h), raw).convert("RGB").save(dst)


if __name__ == "__main__":
    {"to_data": to_data, "to_image": to_image}[sys.argv[1]](sys.argv[2], sys.argv[3])
