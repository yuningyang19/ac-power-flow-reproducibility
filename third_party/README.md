# Author-Code Adaptations

Use the nominal `_dir0.mat` from the quick start or another run. For the three tracking adapters, the input is the fixed PQ/PV quadratic power-flow mismatch `Jx + Q(x,x) - tLd = 0`, where `x = 0` is the base point, `L` is the requested load increment, and `t` moves along the segment. The exporter checks its equations against the original sparse AC equations.

| Adapter | Upstream revision | Runtime and role |
| --- | --- | --- |
| `duff-lee` | [d56d149](https://github.com/klee669/krawczykHomotopy/tree/d56d149084da3df1931cc4886642c64a646698cb) | Macaulay2 1.26.11. Substitutes `1 - t` for the upstream parameter and records each prefix accepted by its tilted-box test. |
| `algpath` | [af0f7d8](https://gitlab.inria.fr/numag/algpath/-/tree/af0f7d891710f9ac097fefc7138b34198f4365a9) | Rust release build on x86-64 with AVX2. Binary64 coefficients are written as exact integer ratios in the native JSON format. |
| `kl-apriori` | [2103690](https://github.com/klee669/CertifiedHomotopyTracking.jl/tree/2103690ec27b1cd185a3b61c83fabfb3e0b57ec6) | Julia 1.12 and the upstream project. Calls `tracking_constant_apriori`. |
| `lee-fixed` | [7f5bb65](https://github.com/dclee131/PowerFlowCVXRS/tree/7f5bb658d6d648ec88e6d7fac1467c20fd86eb75) | Julia 1.12, JuMP 1.32.1, and Clarabel 0.11.1. Uses the author’s network assembly and convex envelope formulation to verify both ends of a fixed loading interval with a common region. |

From the repository root, fetch the source and set up the methods you want to run.

```sh
./third_party/fetch.sh
julia --project=third_party/upstream/certified-tracking -e 'using Pkg; Pkg.instantiate()'
julia --project=third_party -e 'using Pkg; Pkg.instantiate()'
(cd third_party/upstream/algpath && RUSTFLAGS="-Ctarget-cpu=native" cargo build --locked --release)
```

The Rust build needs the upstream FLINT build dependencies, including GMP and MPFR. Consult the [upstream build instructions](https://gitlab.inria.fr/numag/algpath/-/tree/af0f7d891710f9ac097fefc7138b34198f4365a9). On Apple silicon an x86-64 build and its x86-64 libraries can run via Rosetta. Use `--algpath` to point at a build outside the checkout.

```sh
point=results/smoke/inputs/case9_dir0.mat
for method in duff-lee algpath kl-apriori lee-fixed; do
  python third_party/run_adapter.py "$method" "$point" results/author-checks \
    --target 0.05 --direction 0 --seconds 120
done
```

Directions 0, 1, and 2 are proportional, local, and seeded random. The launcher writes each native input and log to the output directory. For Duff–Lee, the last `PF_ACCEPT` gives the fraction of the target whose segment the interval routine verified. It can report a prefix at the process deadline. For algpath, inspect `failures` in the final statistics. The Julia interfaces report `PF_KL_SUCCESS` and `PF_LEE` respectively. The latter includes the solver status and a primal feasibility check. The adapter process budgets include program startup and source formulation. The benchmark’s online budgets are measured after its separate setup phase.

## Recreate the paired checks

Use the nominal proportional direction on cases 9, 57, and 118. The tracking adapters have a 120 s process budget. For the fixed-target comparisons, use 99% of the numerical CPF increment for Kisun Lee, and extend Duff–Lee's requested path to 99.95% of the CPF increment so the accepted prefixes can be compared against the common 99% target. For GL, check 99% and use the additional targets of 99.9% and 99.99% when probing near the fold (90%, 99%, and 99.9% on case 118). For Dongchan Lee, obtain the local global-envelope margin and test 50%, 95%, and 105% of that margin using the upstream adapter with the same model and base point.

For example, the following commands generate local comparison rows for case 9. For the other two cases change the file names and run the same commands.

```sh
point=results/smoke/inputs/case9_dir0.mat
reference=results/smoke/inputs/case9.csv
mkdir -p results/author-checks/local
for method in duff_lee_tilted2024 guillemot_lairez2024 kisun2025 lee; do
  python algorithms/certificate_benchmark/large_tracking_panel.py \
    "$point" "$reference" "results/author-checks/local/case9-${method}.csv" "$method" --seconds 120
done
```

Use direction 0 from these CSVs. Tracker margins are the largest accepted prefixes within their online budget. The largest observed margin for a fixed-target adapter is the highest accepted target or tracked prefix. Process-time budgets and online budgets describe different timing scopes.
