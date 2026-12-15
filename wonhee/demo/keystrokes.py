import math, random
from dataclasses import dataclass
@dataclass(frozen=True)
class Key:
    t: float; key: str
ROWS=["qwertyuiop","asdfghjkl","zxcvbnm"]; OFF=[0,0.3,0.8]
_p={c:(r,i+OFF[r]) for r,row in enumerate(ROWS) for i,c in enumerate(row)}
NEIGHBORS={a:"".join(sorted(b for b,(rb,xb) in _p.items() if b!=a and ((ra==rb and abs(xa-xb)<=1) or (abs(ra-rb)==1 and abs(xa-xb)<1)))) for a,(ra,xa) in _p.items()}
def replay(keys):
    s=""
    for k in keys:
        s = s[:-1] if k.key=="Backspace" else s+("\n" if k.key=="Enter" else k.key)
    return s
def typing_duration(keys):
    return keys[-1].t-keys[0].t if len(keys)>1 else 0
def plan_typing(text,*,wpm=70.0,seed=0,typo_rate=0.03,start=0.0):
    r=random.Random(seed); base=60/(wpm*5); out=[]; t=start
    def gap(prev,cur):
        g=base*math.exp(r.gauss(0,0.3))*0.82
        if prev==" ": g*=1.5
        if prev and prev in ".!?\n": g*=1.3
        return max(g,0.03)
    def emit(k):
        out.append(Key(t,k))
    i=0; prev=None
    while i<len(text):
        c=text[i]
        if out:
            g=gap(prev,c)
            if prev==" " and i>=2 and text[i-2] in ".!?": g=max(g,0.3+r.uniform(0,0.3))
            t+=g
        if c.isascii() and c.isalpha() and r.random()<typo_rate:
            w=r.choice(NEIGHBORS[c.lower()]); w=w.upper() if c.isupper() else w
            emit(w); extra=0; n=r.randint(0,3)
            while extra<n and i+1+extra<len(text) and text[i+1+extra]!="\n":
                t+=gap(None,None); emit(text[i+1+extra]); extra+=1
            t+=0.25+r.uniform(0.05,0.4)
            for b in range(extra+1):
                if b: t+=r.uniform(0.06,0.15)
                emit("Backspace")
            t+=gap(None,None)
        emit("Enter" if c=="\n" else c); prev=c; i+=1
    return out
