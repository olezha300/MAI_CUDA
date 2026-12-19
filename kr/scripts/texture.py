"""Procedural slate tiles, top row first."""

import math
import struct
from pathlib import Path

size = 512
buf = bytearray(struct.pack("<ii", size, size))
for j in range(size):
    for i in range(size):
        x, y = i % 64, j % 64
        grain = 8 * math.sin(i / 15 + math.sin(j / 9)) + 4 * math.cos(j / 4 + i / 7)
        level = 54 + 18 * ((i // 64 + j // 64) % 2) + grain
        if min(x, y) == 0:
            level = 14
        elif min(x, y) == 1:
            level = 97
        buf.extend([int(level), int(level * 1.08), int(level * 1.23), 255])
Path("textures/floor.data").write_bytes(buf)
