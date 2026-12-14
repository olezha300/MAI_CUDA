# Прогон примеров из задания: python3 test.py ./lab2
import struct
import subprocess
import sys

TESTS = [
    (3, 3,
     "01020300 04050600 07080900 09080700 06050400 03020100 00000000 14141400 00000000",
     "14141400 0C0C0C00 11111100 13131300 15151500 18181800 39393900 14141400 3F3F3F00"),
    (3, 3,
     "00000000 00000000 00000000 00000000 80808000 00000000 00000000 00000000 00000000",
     "B5B5B500 FFFFFF00 B5B5B500 FFFFFF00 00000000 FFFFFF00 B5B5B500 FFFFFF00 B5B5B500"),
]


def to_bytes(w, h, pixels):
    return struct.pack("<ii", w, h) + bytes.fromhex(pixels.replace(" ", ""))


# в Jupyter sys.argv содержит служебные флаги ядра (-f ...), их пропускаем
args = [a for a in sys.argv[1:] if not a.startswith("-") and not a.endswith(".json")]
binary = args[0] if args else "./lab2"
ok = True
for i, (w, h, inp, exp) in enumerate(TESTS, 1):
    with open("in.data", "wb") as f:
        f.write(to_bytes(w, h, inp))
    subprocess.run([binary], input=b"in.data\nout.data\n", check=True)
    got = open("out.data", "rb").read()
    want = to_bytes(w, h, exp)
    diff = len(got) != len(want) or max(
        (abs(a - b) for k, (a, b) in enumerate(zip(got[8:], want[8:])) if k % 4 != 3),
        default=0) > 1
    print(f"test {i}: {'FAIL' if diff else 'OK'}")
    if diff:
        ok = False
        print("  got: ", got[8:].hex(" ", 4))
        print("  want:", want[8:].hex(" ", 4))
if not ok:
    sys.exit(1)
