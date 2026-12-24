"""Neck kinetics, the capillary trigger of van Steijn et al. (2009), and the liquid budget of the thinning body against the inlet flow."""
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
arc = np.load("./data/processed/Series-1-w300/outline.npz")
L=300.0; H=150.0; W=300.0; SIGMA=8.35e-3
UM3_MS = 1e-18/1e-3/(1e-6/3600); NL = 1e-18*1e12   # um^3 -> nL
axis=float(arc["axis_star"])
S=np.stack([arc["stations"][...,0]*L,(arc["stations"][...,1]-axis)*L],-1)
T=arc["t_star"]*1.5
spl=CubicSpline(T,S,axis=0)
XG=np.arange(200.0,1760.0,1.0); ROOT=225.0
def width(P):
    up=P[:321]; x,y=up[::-1,0],np.abs(up[::-1,1])
    keep=np.r_[True,np.diff(x)>0]
    return 2*np.interp(XG,x[keep],y[keep],left=0,right=0)
def neck(w):
    """interior minimum of the body: lowest width between the root bulge (local max) and the shoulder"""
    j=int(np.argmax(w)); i0=int(np.searchsorted(XG,ROOT+150)); i1=int(np.searchsorted(XG,ROOT+330))
    b=i0+int(np.argmax(w[i0:i1]))            # root bulge
    k=b+int(np.argmin(w[b:j]))
    return XG[k],w[k],XG[b],w[b],XG[j],w[j]
def nose_radius(P):
    """in-plane radius of the nose cap from a circle through the apex region (within 40 um of the apex)"""
    m=P[:,0]>P[:,0].max()-40
    x,y=P[m,0],P[m,1]
    A=np.c_[2*x,2*y,np.ones_like(x)]; c=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0]
    return float(np.sqrt(c[2]+c[0]**2+c[1]**2))
print("frame t  neck_w  neck_x  bulge_w  head_w  R_nose | R_ax(neck) | cap. pressure of the liquid, Pa: neck-flank, neck-tip (negative = neck is lower)")
rows=[]
for i,t in enumerate(T):
    P=S[i]; w=width(P); xn,wn,xb,wb,xs,wh=neck(w)
    Rn=nose_radius(P)
    k=int(np.searchsorted(XG,xn)); half=w/2
    sl=slice(k-60,k+61); c=np.polyfit(XG[sl]-xn,half[sl],2); ypp=2*c[0]      # 1/um
    kap_neck=(2/wn - ypp) if wn<H else (2/H - ypp)                            # round free thread below the depth
    kap_flank=2/H; kap_tip=2/H+1/Rn
    dp_flank=-SIGMA*(kap_neck-kap_flank)*1e6; dp_tip=-SIGMA*(kap_neck-kap_tip)*1e6
    rows.append((i+1,t,wn,xn-ROOT,wb,wh,Rn,1/ypp if ypp>0 else np.inf,dp_flank,dp_tip))
    print(f"{i+1:3d} {t:4.1f} {wn:7.1f} {xn-ROOT:7.0f} {wb:7.1f} {wh:7.1f} {Rn:7.1f} | {1/ypp if ypp>1e-9 else np.inf:9.0f} | {dp_flank:8.1f} {dp_tip:8.1f}")
# continuous neck width
def wn_t(t):
    return neck(width(spl(t)))[1]
tt=np.arange(2.0,5.0001,0.05); ww=np.array([wn_t(t) for t in tt])
for target in (150.0,100.0,150*233/(150+233)):
    idx=np.nonzero(ww<target)[0]
    print(f"neck width below {target:.0f} um at t = {tt[idx[0]]:.2f} ms" if len(idx) else f"never below {target}")
r=np.array(rows)
m=(r[:,0]>=6)&(r[:,0]<=10); p=np.polyfit(r[m,1],r[m,2],1); print(f"linear stage frames 6-10: {p[0]:.1f} um/ms, rms dev {np.std(r[m,2]-np.polyval(p,r[m,1])):.1f} um; frame 11 lies {r[10,2]-np.polyval(p,5.0):.1f} um below the line; line reaches zero at {-p[1]/p[0]:.1f} ms")
print(f"last interval: {(r[10,2]-r[9,2])/0.5:.0f} um/ms; pinch before 5.5 ms needs at least {r[10,2]/0.5:.0f} um/ms")
# inertial-capillary and viscous-capillary times
rho=1601.6; mu=4.46e-4
for d in (150e-6,100e-6,70e-6):
    print(f"d={d*1e6:.0f} um: inertial-capillary time sqrt(rho r^3/sigma) = {np.sqrt(rho*(d/2)**3/SIGMA)*1e3:.3f} ms; viscous-capillary mu r/sigma = {mu*(d/2)/SIGMA*1e6:.2f} us; Oh = {mu/np.sqrt(rho*SIGMA*d/2):.4f}")

# liquid budget of the thinning body (full depth, as in the article)
def Dprof(t,h=0.02):
    a1=width(spl(t+h))*H; a0=width(spl(t-h))*H
    return -np.cumsum((a1-a0)/(2*h))*UM3_MS
ts=np.arange(0.02,4.981,0.02)
Dsh=[];Dnk=[]
for t in ts:
    w=width(spl(t)); xn,wn,xb,wb,xs,wh=neck(w); D=Dprof(t)
    Dsh.append(np.interp(xs,XG,D)); Dnk.append(np.interp(xb,XG,D))
Dsh=np.array(Dsh); Dnk=np.array(Dnk); dem=Dsh-Dnk     # liquid taken up between the root bulge and the shoulder
conv=1e-6/3600*1e-3*1e12   # mL/h * ms -> nL
print()
print("Q_in  onset(ms)  backward volume through the gaps (nL) to 4.25 ms / to 5.0 ms | share of the body's liquid uptake after onset fed from downstream | at frame 10, 11: backflow share of uptake")
for Q in (10,12,14,15,16,18,20,22,25,30):
    back=np.clip(Dsh-Q,0,None)
    idx=np.nonzero(Dsh>Q)[0]; on=ts[idx[0]] if len(idx) else np.nan
    v1=np.trapezoid(back[ts<=4.25],ts[ts<=4.25])*conv; v2=np.trapezoid(back,ts)*conv
    m=ts>=(on if len(idx) else 9); share=np.trapezoid(back[m],ts[m])/np.trapezoid(dem[m],ts[m]) if len(idx) else 0
    s10=max(np.interp(4.5,ts,Dsh)-Q,0)/np.interp(4.5,ts,dem); s11=max(Dsh[-1]-Q,0)/dem[-1]
    print(f"{Q:4d} {on:8.2f} {v1:10.2f} {v2:8.2f}   | {share:5.2f} | {s10:5.2f} {s11:5.2f}")
m=ts>=2.5
print(f"\nliquid taken up by the thinning body, 2.5 to 5.0 ms: {np.trapezoid(dem[m],ts[m])*conv:.1f} nL; whole event 0 to 5 ms: {np.trapezoid(dem,ts)*conv:.1f} nL")
for Q in (14,15,16,20): print(f"  inlet delivers {Q*2.5*conv:.1f} nL in 2.5 ms at {Q} mL/h")
print("uptake rate (mL/h) at frames 1..11:",np.round(np.interp(np.clip(T,0.02,4.98),ts,dem),1))
print("D at shoulder:",np.round(np.interp(np.clip(T,0.02,4.98),ts,Dsh),1))
np.savez("./studies/pinch-off/pinch.npz",ts=ts,Dsh=Dsh,Dnk=Dnk,rows=r,tt=tt,ww=ww)
