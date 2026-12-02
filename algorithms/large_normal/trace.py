"""Trace from the operating point in rectangular coordinates and save a
prefold operating point for the final MATPOWER CPF continuation."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.io import loadmat,savemat
from scipy.sparse import bmat,csc_matrix
from scipy.sparse.linalg import splu
from benchmark import Model


def trace(m,d,step):
    n=m.n
    u=np.r_[np.zeros(n),0.]
    t=np.r_[m.lu.solve(d),1.]
    t/=np.max(abs(t))
    col=csc_matrix(-d[:,None])
    axis=int(np.argmax(abs(t)))
    recent=[u.copy()]
    for count in range(12000):
        ds=step
        axis=int(np.argmax(abs(t)))
        last=csc_matrix(([1.],([0],[axis])),shape=(1,n+1))
        for retry in range(20):
            pred=u+ds*t
            v=pred.copy()
            for it in range(9):
                y=v[:-1]
                R=m.cross(y)
                res=m.J@y+R@y-v[-1]*d
                mat=bmat([[m.J+2*R,col],[last[:,:n],last[:,n:]]],format='csc')
                lu=splu(mat)
                if np.max(abs(res))<4e-10: break
                v-=lu.solve(np.r_[res,v[axis]-pred[axis]])
            else:
                ds/=2
                continue
            nt=lu.solve(np.r_[np.zeros(n),np.sign(t[axis])])
            nt/=np.max(abs(nt))
            if (np.max(abs(v-pred))<0.22*ds and np.max(abs(nt-t))<0.5):
                break
            ds/=2
        else:
            raise RuntimeError('corrector exhausted retries')
        if nt[-1]<=0:
            # Return a point on the increasing side, back from the turning point.
            anchor=recent[max(0,len(recent)-2)]
            return anchor, max(v[-1],u[-1]), count+1
        recent=(recent+[v.copy()])[-3:]
        u,t=v,nt
    raise RuntimeError('step budget exhausted')


def export(file,folder):
    data=loadmat(file)
    m=Model(data)
    bus=data['bus']; free=bus[:,1]!=3
    v=bus[:,7]*np.exp(1j*np.deg2rad(bus[:,8]))
    for j in range(3):
        d=m.rhs[:,j]
        out=folder/f'{file.stem}_{j}.mat'
        if out.exists(): continue
        tic=perf_counter()
        a,near,steps=trace(m,d,0.025)
        dv=a[:-1]
        volts=v.copy(); volts[free]+=dv[:len(dv)//2]+1j*dv[len(dv)//2:]
        temp=out.with_suffix('.partial.mat')
        savemat(temp,dict(anchor=a[-1],volts=volts,near=near,steps=steps,trace_s=perf_counter()-tic))
        temp.replace(out)
        print(file.stem,j,steps,a[-1],near,flush=True)


if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
