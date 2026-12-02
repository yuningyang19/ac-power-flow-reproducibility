"""Export one archived PQ/PV loading direction to the author's tracking software."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'algorithms/certificate_benchmark'))
from mixed import Grid
from rectangular_baselines import Rectangular


def rational(value):
    """Preserve the exact value of the binary64 coefficient in algpath."""
    return str(Fraction(float(value)))


def equations(model, variables, parameter, stop, direction, coefficient, square):
    """Write Jx + Q(x,x) - stop * parameter * d = 0, row by row."""
    jacobian = model.jacobian.tocsr()
    quadratic = model.quadratic.tocsr()
    for row in range(len(variables)):
        terms = []
        for col, value in zip(jacobian[row].indices, jacobian[row].data):
            terms.append(f"({coefficient(value)})*{variables[col]}")
        for col, value in zip(quadratic[row].indices, quadratic[row].data):
            left = variables[model.left[col]]
            right = variables[model.right[col]]
            term = f"{left}{square}" if left == right else f"{left}*{right}"
            terms.append(f"({coefficient(value)})*{term}")
        load = model.directions[row, direction]
        if load:
            terms.append(f"({coefficient(-load)})*({coefficient(stop)})*({parameter})")
        yield " + ".join(terms)


def algpath_input(model, stop, direction):
    variables = [f"x{i}" for i in range(len(model.state))]
    return json.dumps({
        "system": list(equations(model, variables, "t", stop, direction, rational, "^2")),
        "variables": variables,
        "parameters": ["t"],
        "path": [["0"], ["1"]],
        "fiber": [["0"] * len(variables)],
    }, indent=2) + "\n"


def duff_lee_input(model, stop, direction, source, step):
    # Keep the definitions, discard the interactive examples and their restarts.
    text = source.read_text().removeprefix("restart\n")
    definitions, marker, _ = text.partition("\nend--")
    if not marker:
        raise ValueError("unexpected Duff–Lee source layout")
    # The original code corrects a final point without testing its whole segment.
    # Report only endpoints explicitly accepted by its interval Krawczyk test.
    accepted = "if     intervalKrawczykTestCC(F, X, y) then \n    \t("
    complex_start = definitions.index("krawczykHomotopyCC(Matrix,Point,Number)")
    complex_end = definitions.index("krawczykHomotopyCC2 = method", complex_start)
    tracker = definitions[complex_start:complex_end]
    if tracker.count(accepted) != 1:
        raise ValueError("could not locate the accepted segment in krawczykHomotopyCC")
    tracker = tracker.replace(
        accepted, accepted + '\n        print ("PF_ACCEPT " | toString(1-t1));'
    )
    definitions = definitions[:complex_start] + tracker + definitions[complex_end:]
    variables = [f"x{i}" for i in range(len(model.state))]
    rows = ",\n".join(equations(model, variables, "1-t", stop, direction, rational, "^2"))
    zeros = ",".join("0" for _ in variables)
    return definitions + f"""
C = RR[i];
S = C[{','.join(variables)}];
R = S[t];
H = matrix{{{{
{rows}
}}}};
p = point{{{{{zeros}}}}};
krawczykHomotopyCC(H,p,{step}, CorrectorStrategy => "relative");
"""


def kisun_lee_input(model, stop, direction):
    variables = [f"x[{i + 1}]" for i in range(len(model.state))]
    rows = ",\n".join(equations(
        model, variables, "t", stop, direction, lambda value: repr(float(value)), "^2"
    ))
    return f"""include(abspath(only(ARGS)))
field = AcbField(128)
ring, x = field[["x_$i" for i in 1:{len(variables)}]...]
time_ring, t = ring["t"]
H = time_ring.([
{rows}
])
_, stats = tracking_constant_apriori(H, [field(0) for _ in x], 0.1;
                                    show_display=false, iterations_count=true)
println("PF_KL_SUCCESS ", stats.iterations)
"""


def lee_fixed_input(data, grid, stop, direction):
    def julia_matrix(array):
        return "[" + ";\n".join(" ".join(str(float(value)) for value in row)
                                for row in array) + "]"

    power = grid.voltage * (grid.Y @ grid.voltage).conj()
    change = np.zeros(grid.buses, dtype=complex)
    change[grid.ns] = grid.change[:len(grid.ns), direction]
    change[grid.pq] += 1j * grid.change[len(grid.ns):, direction]
    columns = np.column_stack((power.real, power.imag, change.real, change.imag))
    return (
        f"bus = {julia_matrix(data['bus'])}\n"
        f"branch = {julia_matrix(data['branch'][data['branch'][:, 10] > 0])}\n"
        f"power = {julia_matrix(columns)}\n"
        f"base_mva = {float(data['baseMVA'].item())}\n"
        f"target = {stop}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("algpath", "duff-lee", "kl-apriori", "lee-fixed"))
    parser.add_argument("input", type=Path, help="MATPOWER archive .mat file")
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", required=True, type=float, help="load increment")
    parser.add_argument("--direction", type=int, choices=range(3), default=0)
    parser.add_argument("--duff-source", type=Path, help="path to krawczykHomotopy.m2")
    parser.add_argument("--duff-step", default="1/30", type=Fraction)
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("--target must be finite and positive")
    if args.format == "duff-lee" and (args.duff_source is None or not 0 < args.duff_step < 1):
        parser.error("Duff–Lee needs --duff-source and an initial step in (0,1)")
    with threadpool_limits(limits=1):
        data = loadmat(args.input)
        grid = Grid(data)
        if args.format == "lee-fixed":
            args.output.write_text(lee_fixed_input(data, grid, args.target, args.direction),
                                   encoding="utf-8")
            return
        model = Rectangular(grid)
        model.check_equations()
        if args.format == "duff-lee":
            output = duff_lee_input(model, args.target, args.direction,
                                    args.duff_source, Fraction(args.duff_step))
        elif args.format == "algpath":
            output = algpath_input(model, args.target, args.direction)
        else:
            output = kisun_lee_input(model, args.target, args.direction)
    args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
