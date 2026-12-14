import struct, subprocess, sys

# в Jupyter sys.argv содержит служебные флаги ядра, их пропускаем
args = [a for a in sys.argv[1:] if not a.startswith("-") and not a.endswith(".json")]
BIN = args[0] if args else "./lab3"

T=[(3,3,"A2DF4C00 F7C9FE00 9ED84500 B4E85300 99D14D00 92DD5600 A9E04C00 F7D1FA00 D4D0E900","2\n4 1 2 1 0 2 2 2 1\n4 0 0 0 1 1 1 2 0\n",
"A2DF4C01 F7C9FE00 9ED84501 B4E85301 99D14D01 92DD5600 A9E04C01 F7D1FA00 D4D0E900")]
e2="D2E27502 CFF65201 D3ED5701 D6E76902 C8F35B01 8E168200 CFF45001 AE977604 D3DC7102 7D1E7B00 AB9A8004 D9E58602 AB967E04 AE9D8004 87058200 D0F95B01 74148000 D0F55901 86136C00 85077400 D6E27702 D3609F03 D1609F03 CC5EA103 CC739D03 7C127F00 AA988804 AFA07D04 D0E37702 7D117A00 D6EB5901 D6E37C02 C9F85701 D655A103 D7EA7402 93127D00 D35BA403 D4DD7902 B0A18404 D6DE7502 D765A900 AD928404 D0D87C02 D7E97F02 CD509E00 CAF85201 CFF75601 CEF45E01 D0E86902 D1D17F02 AD928104 AFA18304 D4DB5C02 88077D00 C6F75701 7D127D00 A99A8E04 C8609E03 D15DA503 AB957E04 AE9A8004 79218100 D065A103 A99E9A04"
i2=" ".join(s[:6]+"00" for s in e2.split())
T.append((8,8,i2,"5\n4 5 0 0 2 6 1 1 1\n6 2 0 7 1 1 0 1 2 6 0 4 0\n4 3 0 3 1 0 1 0 0\n4 0 3 6 2 5 2 7 2\n9 6 4 5 1 7 0 2 1 2 3 4 1 1 5 3 3 2 6\n",e2))
b=lambda w,h,p:struct.pack("<ii",w,h)+bytes.fromhex(p.replace(" ",""))
for k,(w,h,i,c,e) in enumerate(T,1):
    open("in.data","wb").write(b(w,h,i))
    subprocess.run([BIN],input=("in.data\nout.data\n"+c).encode(),check=True)
    got = open("out.data","rb").read()
    print(f"test {k}:", "OK" if got == b(w,h,e) else "FAIL", "|", got[8:].hex(" ", 4).upper())
