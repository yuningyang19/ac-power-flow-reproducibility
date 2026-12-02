"""Match directional AC solvability certificates under common operating limits."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from lee_local import build_method
from mixed import Grid
from polar_reference import PolarPath


METHODS = ('nguyen', 'lee_exact_polar', 'lee_exact_polar_moving',
           'absorb_slope', 'predictor_center')
TARGET_FRACTIONS = (.25, .50, .75)


def contains_cosine_peak(left, right):
    period = 2*np.pi
    return np.ceil(left/period) <= np.floor(right/period)


def cos_upper(left, right):
    return np.where(contains_cosine_peak(left,right),1.,np.maximum(np.cos(left),np.cos(right)))


def mva_upper(source_lo, source_up, sink_lo, sink_up, a, b, one_plus_cosine):
    """Exact scalar branch maximum on the independent magnitude/angle box."""
    upper = np.zeros_like(source_lo)
    for sink in (sink_lo, sink_up):
        # The squared flow is convex in the receiving magnitude. For each
        # receiving endpoint its derivative in the sending magnitude is a
        # positive magnitude times a quadratic. Only the smaller root can be
        # an interior maximum. Use the non-cancelling form of that root.
        amplitude = b*sink
        linear = 6*a*amplitude*(one_plus_cosine-1)
        constant = 2*amplitude**2
        discriminant = linear**2-16*a**2*constant
        interior = (linear < 0) & (discriminant > 0)
        denominator = -linear+np.sqrt(np.maximum(0.,discriminant))
        root = np.divide(2*constant,denominator,out=source_lo.copy(),where=interior)
        for sending in (source_lo,source_up,np.clip(root,source_lo,source_up)):
            x = a*sending
            squared = sending**2*((x-amplitude)**2+2*one_plus_cosine*x*amplitude)
            np.maximum(upper,squared,out=upper)
    return np.sqrt(upper)


class OperatingLimits:
    def __init__(self, data, grid):
        self.grid = grid
        bus, gen, branch = data['bus'], data['gen'], data['branch']
        self.base = data['baseMVA'].item()
        self.vm_min, self.vm_max = bus[:, 12], bus[:, 11]
        self.qd, self.dq = bus[:, 3]/self.base, data['dq']/self.base
        gen = gen[gen[:, 7] > 0]
        index = {int(bus_id): i for i, bus_id in enumerate(bus[:, 0])}
        gen_bus = np.array([index[i] for i in gen[:, 0]])
        self.gen_bus = np.unique(gen_bus)
        if not np.all(np.isin(np.flatnonzero(bus[:,1] != 1),self.gen_bus)):
            raise ValueError('each reference and PV bus must have an online generator')
        self.qmin, self.qmax = np.zeros(grid.buses), np.zeros(grid.buses)
        np.add.at(self.qmin, gen_bus, gen[:, 4]/self.base)
        np.add.at(self.qmax, gen_bus, gen[:, 3]/self.base)
        branch = branch[branch[:, 10] > 0]
        tap = np.where(branch[:, 8] != 0, branch[:, 8], 1.)
        diagonal = (1/(branch[:, 2]+1j*branch[:, 3])+.5j*branch[:, 4]).conj()
        self.a = np.r_[diagonal/tap**2, diagonal]
        self.b = np.r_[grid.yft.conj()*grid.phase, grid.ytf.conj()*grid.phase.conj()]
        self.source, self.sink = np.r_[grid.f, grid.t], np.r_[grid.t, grid.f]
        self.diagonal = grid.diag.conj().imag
        self.rate = np.tile(branch[:, 5]/self.base, 2)
        self.rated = self.rate > 0
        assert np.any(self.rated) and len(self.gen_bus)

    def slacks(self, vm_lo, vm_up, angle_lo, angle_up, load_lo, load_up):
        """Common per-unit lower slacks for every physical constraint on a box."""
        f, t = self.source, self.sink
        left = np.r_[angle_lo, -angle_up]
        right = np.r_[angle_up, -angle_lo]

        # Im(b exp(i angle)) = |b| cos(angle + arg(b) - pi/2).
        phase = np.angle(self.b)-np.pi/2
        tr_lo = -np.abs(self.b)*cos_upper(left+phase+np.pi, right+phase+np.pi)
        tr_up = np.abs(self.b)*cos_upper(left+phase, right+phase)
        prod_lo, prod_up = vm_lo[f]*vm_lo[t], vm_up[f]*vm_up[t]
        qlo = np.minimum(self.diagonal*vm_lo**2, self.diagonal*vm_up**2)
        qup = np.maximum(self.diagonal*vm_lo**2, self.diagonal*vm_up**2)
        np.add.at(qlo, f, np.minimum(tr_lo*prod_lo, tr_lo*prod_up))
        np.add.at(qup, f, np.maximum(tr_up*prod_lo, tr_up*prod_up))
        q = self.gen_bus

        # |S_ij|^2 = V_i^2 |a V_i + b V_j exp(i angle)|^2.
        cross = self.a.conj()*self.b
        arg = np.angle(cross)
        angle_lo,angle_up = left+arg,right+arg
        # The half-angle form avoids cancellation near opposing phasors.
        one_plus_cosine = 2*np.where(contains_cosine_peak(angle_lo,angle_up),1.,
                                    np.maximum(np.cos(angle_lo/2)**2,np.cos(angle_up/2)**2))
        maximum = mva_upper(vm_lo[f],vm_up[f],vm_lo[t],vm_up[t],np.abs(self.a),np.abs(self.b),one_plus_cosine)
        mva = self.rate-maximum
        return dict(voltage=np.r_[vm_lo-self.vm_min,self.vm_max-vm_up],
                    reactive=np.r_[(qlo+load_lo-self.qmin)[q], (self.qmax-qup-load_up)[q]],
                    thermal=mva[self.rated])

    def point_slacks(self, state, loading, direction):
        g = self.grid
        phase = np.zeros(g.buses)
        phase[g.ns] = state[:len(g.ns)]
        magnitude = g.mag.copy()
        magnitude[g.pq] *= np.exp(state[len(g.ns):])
        v = magnitude*(g.voltage/g.mag)*np.exp(1j*phase)
        net = v*(g.Y@v).conj()
        q = self.gen_bus
        qgen = (net.imag+self.qd+loading*self.dq[:,direction])[q]
        f,t = self.source,self.sink
        flow = self.a*abs(v[f])**2 + (self.b/np.r_[g.phase,g.phase.conj()])*v[f]*v[t].conj()
        return dict(voltage=np.r_[magnitude-self.vm_min,self.vm_max-magnitude],
                    reactive=np.r_[qgen-self.qmin[q], self.qmax[q]-qgen],
                    thermal=(self.rate-np.abs(flow))[self.rated])

    def candidate(self, method, name, lo, up, ends, loading, direction):
        g = self.grid
        m = g.edges
        polar = method.method == 'lee'
        if name in ('predictor_center', 'lee_exact_polar_moving'):
            pred = ends if polar else method.A@method.lu.solve(
                (ends-g.injection)/method.denominator)
            lo, up = np.minimum(0., pred+lo), np.maximum(0., pred+up)
        v_lo, v_up = g.mag.copy(), g.mag.copy()
        if polar:
            v_lo[g.pq] += lo[m:]
            v_up[g.pq] += up[m:]
        else:
            v_lo[g.pq] *= np.exp(lo[2*m:])
            v_up[g.pq] *= np.exp(up[2*m:])
        delta = loading*self.dq[:,direction]
        return self.slacks(v_lo, v_up, lo[:m], up[:m], self.qd+np.minimum(0.,delta),
                           self.qd+np.maximum(0.,delta))


def minima(slacks):
    return {key: float(value.min()) for key,value in slacks.items()}


def reference(grid, limits, direction, step):
    """Find the first sampled limit crossing or fold on the numerical base branch."""
    path = PolarPath(grid, direction)
    point = np.zeros(len(path.direction)+1)
    _, jacobian = path.mismatch(point[:-1], 0.)
    tangent = np.r_[splu(jacobian).solve(-path.direction),1.]
    tangent /= np.linalg.norm(tangent)

    def event(current, slope):
        if slope[-1] <= 0:
            return 'fold'
        slack = minima(limits.point_slacks(current[:-1], current[-1], direction))
        kind = min(slack, key=slack.get)
        return kind if slack[kind] <= 0 else ''

    assert not event(point, tangent), 'base point must be strictly inside the common limits'
    for _ in range(2000):
        try:
            new, next_tangent = path.correct(point+step*tangent,tangent)
        except RuntimeError:
            step /= 2
            if step < 1e-7:
                raise
            continue
        kind = event(new,next_tangent)
        if kind:
            left, right = point,new
            for _ in range(40):
                chord = right-left
                width = np.linalg.norm(chord)
                if width <= 1e-9:
                    return float((left[-1]+right[-1])/2),kind
                mid,mid_tangent = path.correct((left+right)/2,chord/width)
                cause = event(mid,mid_tangent)
                if cause:
                    right,kind = mid,cause
                else:
                    left = mid
            raise RuntimeError('reference event bracket did not shrink')
        point,tangent = new,next_tangent
    raise RuntimeError('no numerical reference event within the continuation budget')


def verify_fixed_targets(method, grid, indices, loadings, steps, seconds, check):
    """Check preassigned loads, with one online budget for the whole batch."""
    directions = grid.change[:, indices]
    start = perf_counter()
    outcomes, iterations = [], []
    for trials in loadings:
        changes = directions*trials
        ends = method.A@method.lu.solve(changes) if method.method == 'lee' else grid.injection[:,None]+changes

        def check_target(lo, up, active):
            return check(lo, up, ends[:,active], trials[active], indices[active])

        states, counts = method.verify_batch(ends, steps, start+seconds, check_target)
        outcomes.append(states)
        iterations.append(counts)
    return np.stack(outcomes,axis=1), np.stack(iterations,axis=1), perf_counter()-start


def compare(name, method, grid, limits, seconds, reference_values):
    closest = {}

    def check(lo, up, ends, trials, directions):
        states = []
        for a,b,end,trial,j in zip(lo.T,up.T,ends.T,trials,directions,strict=True):
            slack = minima(limits.candidate(method,name,a,b,end,trial,j))
            rejects = '+'.join(key for key,value in slack.items() if value < 0)
            states.append(rejects or 'verified')
            if rejects and (j not in closest or trial < closest[j][0]):
                closest[j] = (trial, rejects)
        return np.array(states, dtype=object)

    directions = grid.change[:,:3]
    results = method.search_batch(directions,150,seconds,11,constraints=check)
    search_rejections = closest.copy()
    loadings = np.array(TARGET_FRACTIONS)[:,None]*reference_values
    states, _, elapsed = verify_fixed_targets(method,grid,np.arange(3),loadings,150,seconds,check)
    return results,search_rejections,states,elapsed


def main(args):
    data = loadmat(args.input)
    grid = Grid(data)
    limits = OperatingLimits(data,grid)
    start_slacks = minima(limits.point_slacks(np.zeros(len(grid.ns)+len(grid.pq)),0.,0))
    assert min(start_slacks.values()) > 0, start_slacks
    references = []
    for j in range(3):
        coarse,kind_a = reference(grid,limits,j,.04)
        fine,kind = reference(grid,limits,j,.02)
        assert kind == kind_a and np.isclose(coarse,fine,rtol=2e-6,atol=3e-9), (coarse,fine,kind_a,kind)
        references.append((coarse,fine,kind))
    print(args.input.stem, 'base reserve',start_slacks,'reference events',references,flush=True)
    start = perf_counter()
    method = build_method(grid,args.method)
    setup = perf_counter()-start
    ref_values = np.array([ref[1] for ref in references])
    results,closest,target_states,target_time = compare(args.method,method,grid,limits,args.seconds,ref_values)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=='darwin' else 2**20)
    with args.input.open('rb') as f:
        fingerprint = file_digest(f,'sha256').hexdigest()
    with args.output.open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('case buses seed direction method reference_coarse reference reference_event margin state '
                        'setup_s online_s peak_rss_gib steps rejected limit_rejection_at limit_rejection '
                        'base_v_slack_pu base_q_slack_pu base_mva_slack_pu budget_s input_sha256 '
                        'target_25_state target_50_state target_75_state targets_batch_s mw_per_lambda'.split())
        for j,((coarse,ref,event),(margin,online,state,steps,rejected)) in enumerate(zip(references,results,strict=True)):
            writer.writerow((args.input.stem,grid.buses,data['seed'].item(),j,args.method,coarse,ref,event,
                             margin,state,setup,online,rss,steps,rejected,*closest.get(j,('','')),
                             *start_slacks.values(),args.seconds,fingerprint,*target_states[j],target_time,
                             float(data['dp'][:,j].sum())))
    print(args.input.stem,args.method,results,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('method',choices=METHODS)
    parser.add_argument('--seconds',type=float,default=360.)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
