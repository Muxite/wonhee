import math, random
def fitts_duration(distance, width, a=0.10, b=0.12):
    if width <= 0: raise ValueError
    return a if distance <= 0 else a + b*math.log2(distance/width+1)
mj = lambda t: 10*t**3-15*t**4+6*t**5
class Move:
    def __init__(s, start, end, dur, A, o, split, bounds):
        s.start=(float(start[0]),float(start[1])); s.end=(float(end[0]),float(end[1])); s.duration=dur
        s.A, s.o, s.split, s.bounds = A, o, split, bounds
        dx,dy=s.end[0]-s.start[0], s.end[1]-s.start[1]; s.d=math.hypot(dx,dy)
        s.u=(dx/s.d,dy/s.d) if s.d else (1,0)
    def at(s,t):
        if s.duration==0 or t>=s.duration: return s.end
        if t<=0: return s.start
        T1=s.duration*s.split
        if t<=T1:
            p=mj(t/T1); al=(s.d+s.o)*p; dv=s.A*math.sin(math.pi*p)
        else:
            p=mj((t-T1)/(s.duration-T1)); al=s.d+s.o*(1-p); dv=0
        x=s.start[0]+al*s.u[0]-dv*s.u[1]; y=s.start[1]+al*s.u[1]+dv*s.u[0]
        if s.bounds: x=min(max(x,0),s.bounds[0]); y=min(max(y,0),s.bounds[1])
        return (x,y)
    def sample(s,fps):
        if s.duration==0: return [(0.0,*s.end)]
        out=[];i=0
        while True:
            t=i/fps
            if t>s.duration-1e-9: break
            out.append((t,*s.at(t))); i+=1
        out.append((s.duration,*s.end)); return out
def plan_move(start,end,*,target_width=40.0,seed=0,duration=None,overshoot=True,bounds=None):
    r=random.Random(seed); d=math.dist(start,end)
    k=r.uniform(0.9,1.1); A=r.uniform(0.04,0.1)*d*r.choice((-1,1))
    if d<2: return Move(start,end,0,0,0,1,bounds)
    dur=duration if duration is not None else fitts_duration(d,target_width)*k
    o=min(0.04*d,25)*r.uniform(0.6,1) if overshoot and d>=150 else 0
    if overshoot and d>=300: o=max(o,1.5)
    return Move(start,end,dur,A,o,0.85 if o else 1.0,bounds)
