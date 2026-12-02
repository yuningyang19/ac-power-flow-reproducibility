"""Replay published and load-aware certificates on the same mixed PQ/PV rays."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / 'load_coupling'))
from compare_load import Grid, Restriction, build


def methods(grid, method, threads):
    if method in ('lee', 'nguyen'):
        return Restriction(grid, method, memory_gib=150,
                           coefficient_threads=threads, implicit_abs=True)
    return build(grid, method, threads)


def main(args):
    with args.reference.open() as stream:
        refs = {(r['case'], int(r.get('level', '0')), int(r['direction'])): float(r['cpf'])
                for r in csv.DictReader(stream) if r.get('method', 'lee') == 'lee'}
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        for level in args.levels:
            folder = args.stressed if level else args.nominal
            source = folder / f'{case}_dir{level}.mat'
            if not source.exists():
                print(case, level, 'missing operating point', flush=True)
                continue
            grid = Grid(loadmat(source))
            for method in args.methods:
                output = args.output / f'{case}-{level}-{method}.csv'
                if output.exists():
                    continue
                start = perf_counter()
                try:
                    certificate = methods(grid, method, args.coefficient_threads)
                except (MemoryError, RuntimeError) as exc:
                    print(case, level, method, exc, flush=True)
                    setup = perf_counter() - start
                    outcomes = [(np.nan, 0., 'setup_failed', 0, str(exc))] * args.directions
                else:
                    setup = perf_counter() - start
                    outcomes = certificate.search_batch(
                        grid.change[:, :args.directions], args.steps, args.seconds, 11)
                    del certificate
                cpf = [refs.get((case, level, j), np.nan) for j in range(args.directions)]
                with output.with_suffix('.tmp').open('w', newline='') as stream:
                    writer = csv.writer(stream, lineterminator='\n')
                    writer.writerow('case buses level direction method cpf margin setup_s online_s '
                                    'state steps detail cap_s batch_size'.split())
                    for j, (margin, online, state, steps, detail) in enumerate(outcomes):
                        writer.writerow((case, grid.buses, level, j, method, cpf[j], margin, setup,
                                         online, state, steps, detail, args.seconds, len(outcomes)))
                output.with_suffix('.tmp').replace(output)
                values = [100 * r[0] / c for r, c in zip(outcomes, cpf)]
                print(case, level, method, np.median(values), setup,
                      max(r[1] for r in outcomes), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('nominal', 'stressed', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--levels', nargs='+', type=int, default=[0, 1])
    available = ('lee', 'nguyen', 'absorb_slope', 'predictor_center')
    parser.add_argument('--methods', nargs='+', choices=available, default=available)
    parser.add_argument('--reference', type=Path,
                        required=True)
    parser.add_argument('--seconds', type=float, default=25.)
    parser.add_argument('--directions', type=int, default=22)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--coefficient-threads', type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        main(args)
