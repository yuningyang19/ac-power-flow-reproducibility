# Data Sources

The case lists and numerical protocols are in [config](../config). All inputs come from public test-case libraries. The experiment commands generate operating points, directions, and numerical CPF references under the selected output directory.

| Source | Version and files | Use |
| --- | --- | --- |
| [MATPOWER](https://github.com/MATPOWER/matpower/tree/1a828c7af590714499284e36ee9c81273388c594) | Release 8.1, revision `1a828c7af590714499284e36ee9c81273388c594`. The named cases come from its [data directory](https://github.com/MATPOWER/matpower/tree/1a828c7af590714499284e36ee9c81273388c594/data). | MATPOWER networks in the solvability panels, case loading, base-point PF/OPF, CPF, and independent checks of operating-limit references. |
| [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3) | Release v23.07, revision `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`. The [included subset](pglib-opf) comprises the three large-panel grids and the candidates for the operating-limit panels. | Large mixed-grid comparisons and fixed-type operating-limit experiments, including the three API candidates. |

Run `./data/download_matpower.sh` to fetch MATPOWER and verify the pinned revision. The case files retain their original attribution and usage notices in that checkout. See the [MATPOWER notice](MATPOWER-LICENSE.txt) for code and case-file terms. For PGLib-OPF, the original case headers, [data license](pglib-opf/LICENSE), and [SHA-256 checksums](pglib-opf/SHA256SUMS) accompany the unmodified sources. Run `python tests/check_inputs.py` to check the data dependencies.

The MATPOWER case headers credit the original case contributors, including the PEGASE, RTE, and ACTIVSg networks. PGLib-OPF attribution is provided in its case headers and library citation.

## Prepared input for the 30,000-bus benchmark

[The MAT file](benchmark_inputs/pglib_opf_case30000_goc_dir0.mat) contains the verified AC base point and the three loading directions derived from [`pglib_opf_case30000_goc.m`](pglib-opf/pglib_opf_case30000_goc.m). The original data credit A. B. Birchfield, H. Li, J. Wert, J. Yeo, T. Xu, and T. J. Overbye and are distributed under the [PGLib-OPF data license](pglib-opf/LICENSE). PowerModels.jl 0.21.7 with Ipopt.jl 1.17.0 was used for the AC OPF initialization, and MATPOWER 8.1 verified the resulting fixed-type operating point. The runner uses this input to recompute both numerical fold estimates and the per-method margins. Its SHA-256 is `a21cc11f4ebb5ed59a6a291948018eb884f0ad2ca773d62986052aff77bc4333`.
