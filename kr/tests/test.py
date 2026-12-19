import re
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

def call(mode, data='', error=False):
    p = subprocess.run(['./kp_cpu', mode], text=True, input=data, capture_output=True, check=True)
    if error:
        assert p.stderr.startswith('ERROR: ') and not p.stdout, (mode, data, p)
    else:
        assert not p.stderr, p
    return p.stdout

default = call('--default')
assert default == Path('configs/default.txt').read_text()
call('--bad', error=True)
call('--cpu', '1', True)
with TemporaryDirectory() as tmp:
    path = tmp + '/f%d.data'
    a = default.splitlines()
    a[:3] = ['2', path, '24 16 60']
    a[-1] = '3 1'
    def run(lines, error=False):
        return call('--cpu', '\n'.join(lines), error)
    rows = run(a).splitlines()
    assert len(rows) == 2
    frames = []
    for i, row in enumerate(rows):
        assert re.fullmatch(str(i)+r'\t\d+\.\d+\t[1-9]\d*', row)
        frame = Path(path % i).read_bytes()
        assert frame[:8] == struct.pack('<ii',24,16)
        assert len(frame)==8+24*16*4 and set(frame[11::4])=={255}
        frames.append(frame)
    assert frames[0] != frames[1]
    bad = Path(tmp)/'broken.data'
    bad.write_bytes(struct.pack('<ii',4,4)+b'x')
    for i,val in [(0,'0'),(1,'x%d%d'),(1,tmp+'/missing/%d'),(2,'1 2 180'),
                  (2,'2147483647 100 90'),(3,a[4]),(9,'5'),(-1,'33 1'),(-1,'2 0'),
                  (5,a[5].replace('0.48','0.99')),(8,a[8].replace('textures/floor.data',str(bad))),
                  (8,a[8].replace('9 -9 0','9 -9 1',1))]:
        b=a.copy()
        b[i]=val
        run(b,True)
    for lights in (0,1,4):
        b=a[:9]+[str(lights)]+[a[10]]*lights+['1 1']
        run(b)
    a[:3]=['1',path,'3 2 60']
    a[-1]='10 16'
    run(a)
print('CLI, RGBA, lights, SSAA, errors OK')
