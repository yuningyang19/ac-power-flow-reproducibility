"""Evaluate the letter's symmetric unfolding without allocating an n^3 tensor."""
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix, diags, bmat, eye
from scipy.sparse.linalg import splu, eigsh, LinearOperator


def top(multiply, n):
    op = LinearOperator((n, n), matvec=multiply, dtype=float)
    v0 = np.random.default_rng(712).normal(size=n)
    val, vec = eigsh(op, k=1, which="LA", v0=v0, tol=2e-11)
    return val[0], vec[:, 0]


class Model:
    def __init__(self, data):
        bus, br = data['bus'], data['branch']
        base = data['baseMVA'].item()
        ids = dict(zip(bus[:, 0], range(len(bus))))
        br = br[br[:, 10] != 0]
        i = np.array([ids[t] for t in br[:, 0]])
        j = np.array([ids[t] for t in br[:, 1]])
        y = 1/(br[:, 2]+1j*br[:, 3])
        tap = np.where(br[:, 8], br[:, 8], 1)*np.exp(1j*np.deg2rad(br[:, 9]))
        sh = y+0.5j*br[:, 4]
        Y = coo_matrix((np.r_[sh/abs(tap)**2, sh, -y/tap.conj(), -y/tap],
                            (np.r_[i,j,i,j],np.r_[i,j,j,i])), shape=(len(bus),)*2).tocsr()
        Y += diags((bus[:,4]+1j*bus[:,5])/base)
        free = bus[:,1] != 3
        assert sum(~free)==1 and np.all(np.isin(bus[:,1],[1,2,3]))
        v = bus[:,7]*np.exp(1j*np.deg2rad(bus[:,8]))
        pq = bus[free,1]==1
        rhs = -np.vstack([data['dp'][free],data['dq'][free]*pq[:,None]])/base
        self.initialize(Y[free][:, free], v[free], (Y @ v)[free], pq, rhs)

    @classmethod
    def from_reduced(cls, Y, voltage, current, pq, rhs):
        model = cls.__new__(cls)
        model.initialize(Y, voltage, current, pq, rhs)
        return model

    def initialize(self, Y, voltage, current, pq, rhs):
        self.Y = Y.tocsr()
        self.voltage, self.current, self.pq = voltage, current, pq
        self.rhs = rhs
        self.J = self.jacobian(np.zeros(len(voltage), dtype=complex))
        self.lu = splu(self.J)
        local = self.Y.conj().tocoo()
        # Each raw quadratic coefficient multiplies a pair of voltage entries.
        i,j,y = local.row,local.col,local.data
        m = len(pq)
        a = np.tile(i,4)
        u = np.r_[i,i,m+i,m+i]
        w = np.r_[j,m+j,j,m+j]
        val = np.r_[y,-1j*y,1j*y,y]
        keep = pq[a]
        pv = np.where(~pq)[0]
        a,u,w,val = (np.r_[a,m+a[keep],m+pv,m+pv],
                      np.r_[u,u[keep],pv,m+pv],np.r_[w,w[keep],pv,m+pv],
                      np.r_[val.real,val.imag[keep],np.ones(2*len(pv))])
        n = self.n = 2*m
        A = coo_matrix((np.tile(val/2,2),(np.tile(a,2),np.r_[u*n+w,w*n+u])),
                       shape=(n,n*n)).tocsr().tocoo()
        A.eliminate_zeros()
        self.a,self.u,self.w,self.val = A.row,A.col//n,A.col%n,A.data

    def jacobian(self, increment):
        voltage = self.voltage + increment
        current = diags((self.current + self.Y @ increment).conj())
        term = diags(voltage) @ self.Y.conj()
        de, df = current + term, 1j * (current - term)
        mask = diags(self.pq.astype(float))
        return bmat([[de.real, df.real],
                     [mask @ de.imag + diags(2 * voltage.real * ~self.pq),
                      mask @ df.imag + diags(2 * voltage.imag * ~self.pq)]], format='csc')

    def cross(self,x):
        return coo_matrix((self.val*x[self.w],(self.a,self.u)),shape=(self.n,)*2).tocsc()

    def quadratic(self,x):
        return self.lu.solve(self.sum(self.a,self.val*x[self.u]*x[self.w]))

    def sum(self,idx,values):
        return np.bincount(idx,weights=values,minlength=self.n)

    def grad(self,x,y):
        return self.sum(self.u,self.val*x[self.w]*self.lu.solve(y,'T')[self.a])

    def gram(self,x):
        # M=S_(1)^T x, reshaped as a symmetric matrix.
        C = self.lu.solve(self.cross(x).toarray(order='F'))
        M = C+C.T
        np.add.at(M,(self.u,self.w), self.val*self.lu.solve(x,'T')[self.a])
        M /= 3
        first = self.lu.solve(self.sum(self.a,self.val*M[self.u,self.w]))
        dual = self.lu.solve(np.asfortranarray(M),'T')
        return (first+2*self.sum(self.u,self.val*dual[self.a,self.w]))/3

    def normal(self,rhs,K):
        J, lu, n = self.J,self.lu,self.n
        b = lu.solve(rhs)
        R = self.cross(b)
        rawq = R@b
        q = lu.solve(rawq)
        if not np.any(q):
            return np.inf,b
        def apply(x):
            return -(lu.solve(R@x)+R.T@lu.solve(x,'T'))
        high,_ = top(apply,n)
        scale = np.sqrt(K*np.linalg.norm(q))
        # All shifts use the same Krylov space. Bound the error in the
        # inverse quadratic form by its full residual squared over delta.
        if not os.environ.get('DIRECT_SHIFT'):
            basis=np.empty((n,min(64,n)),order='F')
            alphas=[]; betas=[]; normq=np.linalg.norm(q)
            v=q/normq
            for k in range(basis.shape[1]):
                basis[:,k]=v
                y=apply(v)
                alpha=v@y; alphas.append(alpha)
                y-=alpha*v
                if k: y-=betas[-1]*basis[:,k-1]
                W=basis[:,:k+1]
                y-=W@(W.T@y)
                beta=np.linalg.norm(y)
                if k+1 in (8,16,32,64,n) or beta==0:
                    T=np.diag(alphas)
                    if k: T+=np.diag(betas,1)+np.diag(betas,-1)
                    ew,V=np.linalg.eigh(T); z=(normq*V[0])**2
                    def projected(logdelta):
                        delta=scale*np.exp(logdelta)
                        h=np.sum(z/(np.maximum(0.,high-ew)+delta))/4
                        return high+delta+1.5*K*np.cbrt(2*h/K)
                    opt=minimize_scalar(projected,bounds=(-30,8),method='bounded')
                    logdelta=min((opt.x,np.log(.5)),key=projected)
                    delta=scale*np.exp(logdelta); t=high+delta
                    x=W@(V@(normq*V[0]/(np.maximum(0.,high-ew)+delta)))
                    residual=q-t*x+apply(x)
                    h=(q@x+x@residual+residual@residual/delta)/4
                    upper=t+1.5*K*np.cbrt(2*h/K)
                    if h>0 and abs(upper-projected(logdelta))<1e-10*abs(upper):
                        return (1/upper if upper>0 else np.inf),b
                if beta==0: break
                betas.append(beta);v=y/beta
        # Sparse block elimination evaluates q'(tI-B)^(-1)q, using the same B.
        ident = eye(n,format='csc')
        def objective(z):
            t = high+scale*np.exp(z)
            mat = bmat([[t*ident,R.T,ident],[-ident,J.T,None],[-R,None,J]],format='csc')
            x = splu(mat).solve(np.r_[q,np.zeros(2*n)])[:n]
            h = q@x/4
            return t+1.5*K*np.cbrt(2*h/K) if h>0 else np.inf
        opt = minimize_scalar(objective,bounds=(-30,8),method='bounded')
        return 1/min(opt.fun,objective(np.log(0.5))),b

    def ceiling(self,b):
        # Retain the strongest equation (9) witness visited along the two
        # shifted-image gradient trajectories. Only b and Q enter this search.
        q = self.quadratic(b)
        w = b/np.linalg.norm(b)
        best = 0.
        for direction in (w,-w):
            wtrial = direction.copy()
            for _ in range(24):
                qw = self.quadratic(wtrial)
                cross = self.lu.solve(self.cross(b)@wtrial)
                # Equalize the two pure quadratic terms at this trial scale.
                s = np.sqrt(np.linalg.norm(q)/max(np.linalg.norm(qw),1e-300))
                x = b+s*wtrial
                a = self.quadratic(x)
                a /= max(np.linalg.norm(a),1e-300)
                p,c = a@qw,a@q
                if min(p,c)>0:
                    best=max(best,2*(np.sqrt(p*c)+abs(a@cross)))
                g=self.grad(x,a)
                if not np.linalg.norm(g): break
                wtrial=g/np.linalg.norm(g)
        return 1/best if best else np.inf


def run(path,output):
    data=loadmat(path,variable_names=['bus','branch','baseMVA','dp','dq'])
    start=perf_counter()
    model=Model(data)
    if os.environ.get('SELECTED_LIB'):
        from selected import SelectedGram
        gram=SelectedGram(model)
    elif os.environ.get('TRIANGULAR_LIB'):
        from blocks import BlockGram
        gram=BlockGram(model)
    else:
        gram=model.gram
    val,_=top(gram,model.n)
    K=np.sqrt(val)*(1+1e-12)
    setup=perf_counter()-start
    print(path.stem,'K',K,'setup',setup,flush=True)
    with output.open('w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('direction K setup_s margin online_s ceiling witness_s'.split())
        for j,rhs in enumerate(model.rhs.T):
            times=[]
            for _ in range(3):
                start=perf_counter()
                margin,b=model.normal(rhs,K)
                times.append(perf_counter()-start)
            start=perf_counter()
            ceiling=model.ceiling(b)
            writer.writerow([j,K,setup,margin,np.median(times),ceiling,perf_counter()-start])
            stream.flush()


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
