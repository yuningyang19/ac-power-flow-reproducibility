# Data Sources

The case lists and numerical protocols are in [config](../config). All inputs come from public test-case libraries. The experiment commands generate operating points, directions, and numerical CPF references under the selected output directory.

| Source | Version and files | Use |
| --- | --- | --- |
| [MATPOWER](https://github.com/MATPOWER/matpower/tree/1a828c7af590714499284e36ee9c81273388c594) | Release 8.1, revision `1a828c7af590714499284e36ee9c81273388c594`. The named cases come from its [data directory](https://github.com/MATPOWER/matpower/tree/1a828c7af590714499284e36ee9c81273388c594/data). | MATPOWER networks in the solvability panels, case loading, base-point PF/OPF, CPF, and independent checks of operating-limit references. |
| [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3) | Release v23.07, revision `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`. The [included subset](pglib-opf) comprises the two large-panel grids and the candidates for the operating-limit panels. | Large mixed-grid comparisons and fixed-type operating-limit experiments, including the three API candidates. |

Run `./data/download_matpower.sh` to fetch MATPOWER and verify the pinned revision. The case files retain their original attribution and usage notices in that checkout. See the [MATPOWER notice](MATPOWER-LICENSE.txt) for code and case-file terms. For PGLib-OPF, the original case headers, [data license](pglib-opf/LICENSE), and [SHA-256 checksums](pglib-opf/SHA256SUMS) accompany the unmodified sources. Run `python tests/check_inputs.py` to check the data dependencies.

The MATPOWER case headers credit the original case contributors, including the PEGASE, RTE, and ACTIVSg networks. PGLib-OPF attribution is provided in its case headers and library citation.
