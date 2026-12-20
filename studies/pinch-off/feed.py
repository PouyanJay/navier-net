"""Who feeds the neck: liquid flux through fixed sections, Q(x,t) = Q_in - D(x,t), D = -d/dt (vapour volume upstream of x)."""
import json, sys
import numpy as np
from scipy.interpolate import CubicSpline
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L=300.0; H=150.0; W=300.0
UM3_MS = 1e-18/1e-3/(1e-6/3600)
axis=float(arc["axis_star"])
S=np.stack([arc["stations"][...,0]*L,(arc["stations"][...,1]-axis)*L],-1)
T=arc["t_star"]*1.5
spl=CubicSpline(T,S,axis=0)
XG=np.arange(200.0,1760.0,1.0)
ROOT=225.0
def width(P):
    up=P[:321]; x,y=up[::-1,0],np.abs(up[::-1,1])
    keep=np.r_[True,np.diff(x)>0]
    return 2*np.interp(XG,x[keep],y[keep],left=0,right=0)
def area(w,kind):
    if kind=="full": return w*H
    flat=H*(w-H)+np.pi*H*H/4
    return np.where(w>=H,flat,np.pi*w*w/4)
def D_profile(t,kind,h=0.02):
    a1=area(width(spl(t+h)),kind); a0=area(width(spl(t-h)),kind)
    dA=(a1-a0)/(2*h)                  # um^2/ms
    return -np.cumsum(dA)*UM3_MS      # mL/h, D(x) = vapour loss rate upstream of x
def neck(w):
    """interior minimum between the root bulge and the shoulder, if any"""
    j=int(np.argmax(w)); i0=int(np.searchsorted(XG,ROOT+150))
    seg=w[i0:j]; k=i0+int(np.argmin(seg))
    bulge=w[i0:k+1].max() if k>i0 else w[k]
    return XG[k],w[k],bulge-w[k],XG[j]
kind=sys.argv[1] if len(sys.argv)>1 else "full"
out=[]
print(f"cross-section: {kind}")
print("frame  t   neck_x-root neck_w depth_of_neck  shoulder  D(neck) D(shoulder) Dmax  x(Dmax)-root | growth dV/dt")
for i,t in enumerate(T):
    tt=min(max(t,T[0]+0.02),T[-1]-0.02)
    w=width(spl(tt)); xn,wn,dep,xs=neck(w)
    D=D_profile(tt,kind)
    kD=int(np.argmax(D))
    grow=-D[-1]
    r=dict(frame=i+1,t=float(t),neck_x=float(xn-ROOT),neck_w=float(wn),neck_depth=float(dep),shoulder=float(xs-ROOT),
           D_neck=float(np.interp(xn,XG,D)),D_sh=float(np.interp(xs,XG,D)),D_max=float(D[kD]),x_Dmax=float(XG[kD]-ROOT),growth=float(grow))
    out.append(r)
    print(f"{i+1:3d} {t:4.1f} {r['neck_x']:8.0f} {wn:8.1f} {dep:8.1f} {r['shoulder']:10.0f} {r['D_neck']:8.1f} {r['D_sh']:9.1f} {r['D_max']:6.1f} {r['x_Dmax']:7.0f}   | {grow:6.1f}")
print()
print("stagnation section x_stag - root (um) where Q_liq = 0 (first crossing from upstream), and Q_liq at the neck (mL/h, negative = toward the root)")
for Qin in (10,14,15,16,18,20,25):
    row=[]
    for i,t in enumerate(T):
        tt=min(max(t,T[0]+0.02),T[-1]-0.02)
        D=D_profile(tt,kind); w=width(spl(tt)); xn,wn,dep,xs=neck(w)
        idx=np.nonzero(D>Qin)[0]
        xst=XG[idx[0]]-ROOT if len(idx) else np.nan
        qn=Qin-np.interp(xn,XG,D)
        row.append(f"{xst:5.0f}/{qn:5.1f}" if len(idx) else f"   - /{qn:5.1f}")
    print(f"Qin={Qin:3d}: "+" ".join(row))
json.dump(out,open(f"./studies/pinch-off/feed_{kind}.json","w"),indent=1)
