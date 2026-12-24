"""Teach five drawn objects, then search 100 cluttered scenes, half of them without the object.

    uv run python scripts/teach_simulation.py
A check on the method, not on real-world accuracy: the objects are drawings.
"""
import asyncio, sys, time, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import lumen.teach as T
from lumen.config import Config
from lumen.find import Detector, Embedder
from lumen.memory import Memory

rng=np.random.default_rng(0); M=ROOT/"data"/"models"; cats=cv2.imread(str(M/"coco-000000039769.jpg"))
def obj(k):
    o=np.zeros((160,160,3),np.uint8); a=np.zeros((160,160),np.uint8); f=cv2.FONT_HERSHEY_DUPLEX
    if k=="insulin pen": cv2.rectangle(a,(68,8),(92,152),255,-1); o[:]=(200,120,40); o[100:115]=(40,200,240); o[8:40]=(230,230,230)
    if k=="wallet": cv2.rectangle(a,(20,40),(140,120),255,-1); o[:]=(30,50,90); cv2.rectangle(o,(26,46),(134,114),(60,90,150),2); cv2.putText(o,"LV",(60,92),f,1.2,(70,150,200),2)
    if k=="keys":
        cv2.circle(a,(50,50),34,255,10); cv2.rectangle(a,(74,60),(150,76),255,-1); cv2.rectangle(a,(120,76),(130,96),255,-1); cv2.rectangle(a,(138,76),(148,92),255,-1); cv2.rectangle(a,(40,80),(56,150),255,-1); o[:]=(150,170,180); o[80:150,40:56]=(80,190,220)
    if k=="medicine box": cv2.rectangle(a,(16,46),(144,114),255,-1); o[:]=(245,245,245); o[46:66]=(60,60,210); cv2.putText(o,"PANADOL",(22,98),f,.85,(150,60,20),2)
    if k=="glasses case": cv2.ellipse(a,(80,80),(70,32),0,0,360,255,-1); o[:]=(90,30,90); cv2.line(o,(14,80),(146,80),(200,160,210),3)
    return o,a
def scene(kind):
    if kind=="cats": b=cats[:, ::(1 if rng.random()<.5 else -1)].copy()
    else:
        b=np.full((480,640,3),rng.integers(90,210,3),np.uint8); b[330:]=rng.integers(60,170,3)
        for _ in range(rng.integers(4,9)):
            p=tuple(int(v) for v in rng.integers(0,[600,440])); q=(p[0]+int(rng.integers(40,170)),p[1]+int(rng.integers(30,140))); c=tuple(int(v) for v in rng.integers(0,255,3)); (cv2.rectangle if rng.random()<.6 else lambda i,p,q,c,t: cv2.circle(i,p,int((q[0]-p[0])/2),c,t))(b,p,q,c,-1)
    return b
def paste(b,k,cx,cy,size,ang):
    o,a=obj(k); R=cv2.getRotationMatrix2D((80,80),ang,size/160); R[:,2]+=(cx*640-80,cy*480-80)
    w=cv2.warpAffine(o,R,(640,480)); m=cv2.GaussianBlur(cv2.warpAffine(a,R,(640,480)),(3,3),0)[...,None]/255; return (b*(1-m)+w*m)
def finish(x,g=1.): return np.clip(x*g+rng.normal(0,4,x.shape),0,255).astype(np.uint8)
NAMES=["insulin pen","wallet","keys","medicine box","glasses case"]
class Cam:
    async def frame(s): return s.f()
async def go():
    mem=Memory(Path(tempfile.mkdtemp())/"m.db","0"*64); cam=Cam(); F=T.Finder(cam,Detector(M),Embedder(M),mem,None,"",Config())
    room=scene("room")
    for k in NAMES:
        i=iter(range(99)); cam.f=lambda: finish(paste(room.copy(),k,.5+rng.normal(0,.03),.5+rng.normal(0,.03),240+rng.integers(-30,30),next(i)*18+rng.integers(-8,8)),rng.uniform(.85,1.1))
        async for s in F.teach(k,wait=0,fps=1e6): last=s
        assert "Got it" in last,last
    S=[]; ts=[]
    for k in NAMES:
        for j in range(20):
            present=j%2==0; b=scene("cats" if j%4<2 else "room"); cx,cy=rng.uniform(.15,.85),rng.uniform(.2,.8)
            others=[n for n in NAMES if n!=k]; b=paste(b,others[rng.integers(4)],rng.uniform(.1,.9),rng.uniform(.15,.85),rng.integers(90,170),rng.integers(360))
            if present: b=paste(b,k,cx,cy,rng.integers(100,200),rng.integers(360))
            img=finish(b,rng.uniform(.7,1.15)); t=time.perf_counter()
            r=await F.locate_taught(k,img,await F.detector.boxes(img,.02)); ts.append(1000*(time.perf_counter()-t))
            S.append((k,present,r is not None,r is not None and present and abs(r.cx-cx)<.12 and abs(r.cy-cy)<.12))
    for k in NAMES: print(f"{k:13s} found {sum(s[3] for s in S if s[0]==k)}/10 false {sum(s[2] for s in S if s[0]==k and not s[1])}/10")
    print("TOTAL found",sum(s[3] for s in S),"/50, false alarms",sum(s[2] for s in S if not s[1]),"/50, search ms p50",round(np.median(ts)))
if __name__ == "__main__":
    asyncio.run(go())
