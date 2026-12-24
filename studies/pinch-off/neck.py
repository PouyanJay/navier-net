import numpy as np
from scipy.interpolate import CubicSpline
arc = np.load("./data/processed/Series-1-w300/outline.npz")
print({k: arc[k].shape for k in arc.files})
L=300.0; H=150.0
axis=float(arc["axis_star"])
S=np.stack([arc["stations"][...,0]*L,(arc["stations"][...,1]-axis)*L],-1)
T=arc["t_star"]*1.5
print("t_ms",np.round(T,3))
XG=np.arange(200.0,1760.0,1.0)
def width(P):
    up=P[:321]; x,y=up[::-1,0],np.abs(up[::-1,1])
    keep=np.r_[True,np.diff(x)>0]
    return 2*np.interp(XG,x[keep],y[keep],left=0,right=0)
for i,P in enumerate(S):
    w=width(P)
    j=int(np.argmax(w)); xs=XG[j]; nose=P[:,0].max(); root=P[:,0].min()
    # neck = min width between root+100 and shoulder
    m=(XG>root+100)&(XG<xs)
    k=np.argmin(np.where(m,w,1e9))
    # is it a true local minimum (interior)?
    print(f"frame {i+1} t={T[i]:.2f} root={root:.0f} nose={nose:.0f} len={nose-root:.0f} head w={w[j]:.0f} at {xs:.0f} | min body w={w[k]:.1f} at x-root={XG[k]-root:.0f} | w@root+100={np.interp(root+100,XG,w):.0f} w@root+60={np.interp(root+60,XG,w):.0f}")
print()
xs_rel=np.arange(50,1500,50)
print("x-root:"+"".join(f"{x:5d}" for x in xs_rel))
for i,P in enumerate(S):
    w=width(P); root=225.0
    print(f"f{i+1:2d}    "+"".join(f"{np.interp(root+x,XG,w):5.0f}" for x in xs_rel))
