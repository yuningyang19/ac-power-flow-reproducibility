# Software and Code Provenance

The benchmark runs the implementations under [algorithms](algorithms). For the fixed-type PQ/PV model, these reproduce or adapt the referenced mathematical tests below. They share the case, base point, loading directions, and the search budget specified for each group in the paper.

| Paper label | Implementation | Source |
| --- | --- | --- |
| Nguyen | Admittance-box test | [Nguyen, Dvijotham, and Turitsyn, solvability regions](https://arxiv.org/abs/1708.06845) |
| Lee-G/L/E and Moving Lee | Global, local, and exact branch bounds in polar coordinates, and the moving-region extension | [Lee et al., convex restriction](https://arxiv.org/abs/1803.00818) |
| Ours-Fixed and Ours-Moving | Full-Jacobian endpoint tests with fixed and moving regions | The accompanying paper |
| Zhu | Fixed-type equality adaptation of the rectangular error-box test | [Ziqing Zhu, safe AC dispatch](https://arxiv.org/abs/2610.26634v2) |
| DKLR | Equality adaptation of the topology-degree boundary LP | [Dvijotham et al., robust feasibility via topological degree](https://doi.org/10.1007/s11590-023-02015-7) |
| Box-F/M | Fixed and moving box trackers with sparse triangular kernels | Earlier implementations from this project |
| DL-F/T | Fixed and tilted interval trackers | [Duff and Lee](https://doi.org/10.1145/3666000.3669699) |
| GL | Certified-continuation formulation adapted to the quadratic power-flow equations | [Guillemot and Lairez](https://doi.org/10.1145/3666000.3669673) |
| KL | A priori step-size tracker | [Kisun Lee](https://arxiv.org/abs/2512.01355v1) |
| DNT | Base-centered, unweighted infinity-norm quadratic certificate and sampled upper limit on its best achievable margin | [Dvijotham, Nguyen, and Turitsyn, quadratic systems](https://arxiv.org/abs/1703.08881) |

## Upstream author implementations

The author-code checks use separate interfaces in [third_party/adapters](third_party/adapters). [The launcher and setup instructions](third_party/README.md) describe the four pinned upstream versions. The adapters export a matched power-flow problem and call the upstream programs. The additional code in the Dongchan Lee interface changes the test objective and model inputs from the upstream OPF use case to the fixed-region verification used here.

Upstream source is fetched at its pinned commit and retains its original terms. The included notices cover PowerFlowCVXRS (MIT), CertifiedHomotopyTracking.jl (MIT), and algpath (GPLv3). The pinned Duff–Lee checkout has no standalone license file. Its adapter reads from the upstream checkout when invoked. See [data provenance](data/README.md) for MATPOWER and PGLib-OPF.
