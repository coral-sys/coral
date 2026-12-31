#!/usr/bin/env python3
"""planted.py COPIES SIZE GPUS: does copies.py, beside this file, refuse in THIS run what it has to? It gets the copies of SIZE as they are (it has to pass them), then with one changed
byte in the graph's copy (K, V, the step's own storage) and with one changed word of the host, each alone. Exit 0 only if each of the four ends as it must, by name."""
import glob,os,shutil,subprocess,sys,tempfile
D,size,gpus=sys.argv[1:]; H=os.path.dirname(os.path.abspath(__file__)); idx=sorted(glob.glob(f'{D}/{size}.*.idx')); bad=0
def ask(change=None):
    with tempfile.TemporaryDirectory(dir=D,prefix='plant-') as d:
        for p in glob.glob(f'{D}/{size}.*'): os.symlink(p,f'{d}/{os.path.basename(p)}')
        if change:
            name,at=change; q=f'{d}/{name}'; os.remove(q); shutil.copyfile(f'{D}/{name}',q)
            with open(q,'r+b') as f: f.seek(at); b=f.read(1); f.seek(at); f.write(bytes([b[0]^1]))
        r=subprocess.run([sys.executable,H+'/copies.py',d,size,gpus],capture_output=True,text=True); return r.returncode,r.stdout
def tell(what,ok):
    global bad; bad+=not ok; print(f'planted for the second judge: {what}: {"as it has to be" if ok else "NOT as it has to be"}')
if not idx: print('no copies of',size); sys.exit(1)
c,o=ask(); tell('nothing changed',c==0)
for kind in ('own','K','V'):
    at=[(i,int(l.split()[3])) for i in idx for l in open(i) if l.split()[4]==kind and int(l.split()[2])>0]
    if not at: tell(f'a byte of {kind}: none is there',False); continue
    i,o_=at[-1]; c,o=ask((os.path.basename(i)[:-4]+'.graph.bin',o_)); tell(f'a changed byte of {kind}',c==1 and 'the graph left other bytes' in o)
w=[p for p in sorted(glob.glob(f'{D}/{size}.*.graph.words')) if os.path.getsize(p)]
if w: c,o=ask((os.path.basename(w[0]),0)); tell('a changed word on the host',c==1 and 'other words on the host' in o)
else: tell('a changed word: none is there',False)
sys.exit(bool(bad))
