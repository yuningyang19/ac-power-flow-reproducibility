"""Replay limit boxes against unsplit complex AC injections and branch flows."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from operating_limits import Grid, OperatingLimits, mva_upper


def check(path, rng):
    data = loadmat(path)
    grid = Grid(data)
    limits = OperatingLimits(data,grid)
    empty_angle = np.zeros(grid.edges)
    base = limits.slacks(grid.mag,grid.mag,empty_angle,empty_angle,limits.qd,limits.qd)
    branch = data['branch'][data['branch'][:,10]>0]
    flow = np.r_[np.hypot(branch[:,13],branch[:,14]),np.hypot(branch[:,15],branch[:,16])]
    flow_ref = (limits.rate-flow/limits.base)[limits.rated]
    flow_error = np.max(np.abs(base['thermal']-flow_ref))
    assert flow_error<1e-7
    gen = data['gen'][data['gen'][:,7]>0]
    outputs = np.zeros(grid.buses,dtype=complex)
    np.add.at(outputs,gen[:,0].astype(int)-1,(gen[:,1]+1j*gen[:,2])/limits.base)
    demands = (data['bus'][:,2]+1j*data['bus'][:,3])/limits.base
    injection = grid.voltage*(grid.Y@grid.voltage).conj()
    base_residual = np.max(np.abs(grid.pack(injection-outputs+demands)))
    assert base_residual<1e-8
    q = limits.gen_bus
    q_ref = np.r_[(outputs.imag-limits.qmin)[q],(limits.qmax-outputs.imag)[q]]
    q_error = np.max(np.abs(base['reactive']-q_ref))
    assert q_error<1e-7

    checks = 0
    excursion = 0.
    for length in (.0001,.015,.06,1.1):
        for _ in range(20):
            a,b = (rng.random(grid.buses)*length for _ in range(2))
            lower = grid.mag*np.exp(-a)
            upper = grid.mag*np.exp(b)
            phi_lo,phi_up = -a[grid.f]-b[grid.t],b[grid.f]+a[grid.t]
            j = int(rng.integers(3))
            growth = .02*limits.dq[:,j]
            interval = limits.slacks(lower,upper,phi_lo,phi_up,limits.qd+np.minimum(growth,0),
                                     limits.qd+np.maximum(growth,0))
            for _ in range(10):
                state = np.r_[rng.uniform(-a[grid.ns],b[grid.ns]),
                              rng.uniform(-a[grid.pq],b[grid.pq])]
                point = limits.point_slacks(state,rng.uniform(0,.02),j)
                for kind in point:
                    excursion = max(excursion,np.max(interval[kind]-point[kind]))
                    checks += len(point[kind])
    assert excursion<1e-9
    print(path.stem, 'component checks', checks, 'maximum excursion', f'{excursion:.3g}',
          'MATPOWER base errors (p.u.)', f'AC {base_residual:.3g}',
          f'Q {q_error:.3g}', f'MVA {flow_error:.3g}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='+',type=Path)
    args = parser.parse_args()
    one = np.ones(1)
    # Sending magnitude 0.5 is the interior maximum, whereas checking just
    # the endpoints 0.3 and 0.7 gives 0.21 instead of 0.25.
    assert np.allclose(mva_upper(.3*one,.7*one,one,one,one,one,0*one),.25)
    random = np.random.default_rng(20261125)
    for path in args.inputs:
        check(path,random)
