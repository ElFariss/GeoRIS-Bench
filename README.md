# GeoRIS-Bench: A Geospatially Grounded, Mutual-Coupling-Aware Benchmark for 1-bit RIS Control in Real Cities

**Dataset:** GeoRIS-Bench 1.0, Mendeley Data, DOI [10.17632/td3w4cwbg5.1](https://doi.org/10.17632/td3w4cwbg5.1) · **Code:** this repository (working name in code and records: *CoupledRIS-Bench*)

<p align="center">
  <img src="assets/pipeline-overview.gif" alt="GeoRIS-Bench 1.0 Urban EM Digital Twin Pipeline Overview" width="100%">
</p>

<p align="center">
  <img src="docs/figures/georis-city.gif" width="49%" alt="Rotterdam scene: LoD2 buildings, terrain, base station, RIS and moving users">
  <img src="docs/figures/georis-nec-field.gif" width="49%" alt="NEC-2 scattered near field of the 64-wire 1-bit RIS">
</p>

<p align="center"><b>Figure 1.</b> <i>Left:</i> a Rotterdam scene rendered in ParaView (<code>scripts/export_case_paraview.py</code>): 3DBAG LoD2 buildings, AHN terrain, the base station (BS), the RIS, and a crowd walking on street centrelines, coloured by BS link class. It shows the v1.1 generator on a release map. Released trajectories use the RIS-relevant placement of Section 3.2, with the RIS 5–20 m from the BS. <i>Right:</i> the NEC-2 scattered near field of the 64-wire RIS model used for every channel, under a broadside plane wave. With all bits OFF it reflects specularly. The 1-bit pattern <code>0 0 1 1 0 0 1 1</code> splits the reflection into beams near ±29°, as expected for a 0/π gradient.</p>

---

## Abstract

Reconfigurable intelligent surfaces (RIS) are usually studied on channels that are either geometric abstractions or ray-traced scenes in which every RIS element is an independent, uncoupled scatterer. Neither captures the two effects that decide whether a real 1-bit RIS helps a real user: **urban blockage** and **mutual coupling between elements**. GeoRIS-Bench combines both. We build scenes from open LoD2 3D city models and LiDAR terrain, place base stations, facade-mounted RISs and walking users under geometry-only, pre-declared rules, ray-trace every frame with Sionna RT using probes at each RIS element, and model the RIS as an array of thin wires whose full impedance matrix is computed with NEC-2. A ray-to-wire conversion, validated without any fitted scale or phase, joins the two. Version 1.0 contains **216 trajectories × 16 frames in three Dutch cities (Rotterdam, Maastricht, Utrecht) at 64, 128 and 256 RIS elements**, with exact multiuser channels, single- and pair-flip labels, leave-city-out splits and full provenance. Every release city passes a pre-declared leverage check: the best 1-bit configuration improves the worst-user spectral efficiency over all-OFF by a median of 0.13–0.78 bit/s/Hz. We provide a loader, reference solvers (greedy, pair, pair-plus, ME-GA, NSGA-II) and their results under hard CPU deadlines.

## 1. Introduction

A 1-bit RIS is controlled by choosing one of two loads for each element. Choosing well is a combinatorial search whose value depends on the physical channel:

- **Blockage decides whether the RIS matters.** If every user already has a strong direct or reflected path, the RIS changes little. We found this in our own first build (Section 6.1) and redesigned the user-selection rule around it.
- **Coupling decides what a bit flip does.** With elements spaced about half a wavelength apart, flipping one element changes the currents on its neighbours. The response is therefore not a sum of independent element contributions, and single-flip search can stall where pair moves succeed.

Existing RIS datasets typically give up one of these two. GeoRIS-Bench keeps both and makes the benchmark reproducible end to end.

**Contributions.**
1. A pipeline from open city data (LoD2 buildings, LiDAR terrain, OSM streets) to coupled multiuser RIS channels, with every stage seeded, hashed and validated against criteria declared before it ran.
2. A full-wave RIS model: the NEC-2 impedance matrix `Z_RIS` of the actual wire lattice at 64, 128 and 256 elements, with mesh-convergence, reciprocity and passivity checks.
3. A ray-to-port conversion validated with no fitted parameters (relative complex error < 0.05% on the registered references).
4. A released dataset of 216 trajectories in three cities, with leave-city-out splits and a sealed test portion.
5. A benchmark task (worst-user rate under a CPU deadline) with reference solvers and results.

## 2. Dataset at a glance

| Item | Value |
|---|---|
| Cities | Rotterdam (train / validation / test); Maastricht and Utrecht (held-out cities: check + sealed test) |
| Trajectories | 216: Rotterdam 120, Maastricht 48, Utrecht 48 |
| Frames | 16 per trajectory, sampled from walks at 20 ms resolution |
| RIS sizes | 64 (8×8), 128 (8×16), 256 (16×16) elements, 28 mm × 30 mm pitch |
| Carrier | 5.53 GHz |
| Base station | 4-port horizontal array, building mounted |
| Users | 2–4 served users per frame, inside a crowd; pedestrian and elevated height classes |
| Channels per frame | `H_direct`, `C_in`, `C_out`, `Z_effective`, OFF/ON loads, precoder, noise |
| Labels | single-flip and pair-flip rate gains at sampled parent configurations |
| Formats | HDF5 (channels, labels), Parquet (per-frame trajectory records), JSON (metadata, splits, provenance) |
| Splits | Rotterdam 84 / 18 / 18 (train / validation / test); Maastricht and Utrecht 12 check / 36 test each |

The public files are `GeoRIS-Bench-1.0-{rotterdam,maastricht,utrecht}.zip` on Mendeley Data. The release record, with every file hash and the mapping between public and internal identifiers, is [`docs/dataset-release-20261115.md`](docs/dataset-release-20261115.md).

## 3. Construction

### 3.1 City geometry

- **Buildings:** 3DBAG LoD2 (Netherlands) and Bavarian LoD2 (Munich, development only), with measured roof shapes and heights.
- **Terrain:** AHN4 0.5 m DTM and Bavarian DGM1. A flagged ground layer fills cells under building footprints, used only for the base height of building-mounted sites and rooftop users. The gap-filling protocol and its held-out reconstruction error are in [`docs/dataset-card/README.md`](docs/dataset-card/README.md).
- **Streets:** OSM centrelines with water, bridge, tunnel and covered-way masks.

### 3.2 Sites and users

- **Sites.** The BS is building mounted. The RIS sits on a facade 5–20 m from the BS (median 13.7 m in Rotterdam), with a clear BS–RIS segment.
- **Crowds.** Clustered, heavy-tailed groups walk continuous street paths at pedestrian speeds, on terrain with a 15° slope cap. Every placement, rejection and seed is recorded.
- **RIS-relevant users.** A served user must, at all 16 frames, be blocked from the BS, have line of sight to the RIS, be within 40 m of it, and lie within 80° of the panel normal. These rules use geometry only, never rates. They came from two failed pilots (Section 6.1).

### 3.3 Ray tracing

Sionna RT 2.0.1 at 5.53 GHz: line of sight, specular reflection and diffraction, maximum depth 2, 10⁶ samples per source (convergence-tested), with a receiver probe at the centre of every RIS element. The BS↔user direct channel is traced once per frame with external receivers only, so it is identical for all three array sizes.

### 3.4 RIS physics with NEC-2

<p align="center"><img src="docs/figures/zris-structure.png" width="85%" alt="NEC-2 impedance matrices for 64, 128 and 256 wires"></p>

<p align="center"><b>Figure 2.</b> The NEC-2 RIS impedance matrix <code>Z_RIS</code>. Columns: 64, 128 and 256 elements. Rows: coupling of each wire to the centre wire; <code>log10|Z|</code>; mutual coupling against distance (side-by-side pairs decay slowly, end-to-end pairs about ten times faster); and the 81- vs 161-segment mesh check (at most 0.3% of the largest entry).</p>

Each element is a 24 mm PEC thin wire (radius 50 µm) along +z, loaded at its centre segment. NEC-2 (PyNEC 2.3.4, extended thin-wire kernel) gives the RIS-only port impedance matrix `Z_RIS`:
- 64 and 128 elements: 161 segments per wire (production), with 81 as a mesh check;
- 256 elements: 81 segments.

The two 1-bit states are the loads `Z_OFF = 1 − 10.8j Ω` and `Z_ON = 1 + 129.2j Ω`. Reciprocity, passivity and conditioning are checked for every matrix (`bench/CoupledRIS-Bench/physics/array_*/`).

### 3.5 Joining rays and wires

Ray-traced polarized fields at each element centre are converted to NEC-2 open-circuit port voltages, and an independently predicted open-gap term is carried into the direct channel. Gate P4 requires a relative complex error ≤ 1%, a phase error ≤ 0.01 rad, a co-polar ratio of 0.99–1.01 and cross-polar leakage ≤ 1%, **with no fitted scale or phase**. Measured: 0.043% (64-element LOS port voltages), 0.018% (open-gap-corrected direct channel), and 0.039% (controlled one-bounce reflection) ([closure record](docs/p4-closure-20261109.md)).

### 3.6 Channel model and objective

For a configuration `b ∈ {0,1}^N`,

```
H(b) = H_direct + C_out (Z_RIS + Z_L(b))^-1 C_in,     Z_L(b) = diag(Z_OFF or Z_ON per element)
```

The objective is the **minimum user spectral efficiency** under a fixed regularized zero-forcing precoder ([`channels/precoding.py`](src/atomwise_ris/channels/precoding.py)). `HybridCoupledNetwork` ([`hybrid/operator.py`](src/atomwise_ris/hybrid/operator.py)) evaluates it exactly, with rank-1 and rank-2 updates for single and pair flips. `H_direct` includes the load-independent structural scattering of the RIS aperture; `H_direct_uncorrected` is stored separately.

## 4. Data format and loading

Each city package holds:
- `channel_realizations.h5`: one group per trajectory / array / frame, with `H_direct`, `C_in`, `C_out`, `Z_effective`, `loads`, `precoder` and the `noise` attribute;
- the flip-gain labels in HDF5;
- `trajectories.parquet`: per frame, positions, velocities, height classes and ray-derived link classes;
- `splits.json`, `metadata.json` and `provenance.json` (source, code and data hashes; tool versions).

```python
import sys
import numpy as np

sys.path.insert(0, "bench/CoupledRIS-Bench/examples")   # needs atomwise_ris on the path (pip install -e .)
from load_dataset import load_network

net = load_network("channel_realizations.h5", "<group key>")
rate = net.score(net.state(np.zeros(net.n, dtype=np.int8)).field)   # worst-user SE, all OFF
```

The reference loader is [`bench/CoupledRIS-Bench/examples/load_dataset.py`](bench/CoupledRIS-Bench/examples/load_dataset.py). It reproduces stored rates within 1e-10 (measured maximum error 1.8e-15).

## 5. Validation

| Check | Criterion (declared before the run) | Result |
|---|---|---|
| Ray→port conversion (P4) | ≤ 1% complex error, no fitting | 0.018–0.043% |
| NEC mesh, 81 vs 161 segments | reported for 64 / 128 | ≤ 0.33% of max \|Z\| |
| Geometry agreement (labels vs ray paths) | ≥ 75% | Rotterdam 99.28%, Maastricht 99.95%, Utrecht 99.56% |
| Pathless served user-frames (L1a) | ≤ 2% | 0.0% in all cities and sizes |
| Flagged frames (L1b) | ≤ 5% | 0.0% in all cities and sizes |
| Dense-loader consistency | ≤ 1e-10 | ≤ 1.8e-15 |
| Leverage L2: median (best − all OFF) | ≥ 0.05 / 0.07 / 0.14 bit/s/Hz at N = 64 / 128 / 256 | see below |

| L2 (bit/s/Hz) | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|
| Rotterdam (validation) | 0.302 | 0.418 | 0.782 |
| Maastricht (check) | 0.266 | 0.241 | 0.347 |
| Utrecht (check) | 0.130 | 0.417 | 0.293 |

## 6. Benchmark and reference results

**Task.** Given one frame, return a configuration `b` within a CPU deadline (5, 10, 50 or 100 ms) that maximises the worst-user spectral efficiency. Metrics: rate, search latency (mean / p95), evaluation count, and the deadline-miss rate. Timing is on a pinned CPU core.

**Rotterdam sealed test, 50 ms deadline** (18 trajectories × 16 frames, 10 seeds; worst-user SE in bit/s/Hz):

| Method | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|
| Greedy single flip | 8.162 | 7.659 | 8.907† |
| Exact pair | 8.216 | 7.778 | 8.982† |
| Pair-plus b35 | **8.216** | **7.778** | 9.005† |
| ME-GA | 7.990 | 7.012 | 7.735 |
| NSGA-II | 8.158 | 7.332 | 8.059 |

† Over the declared miss-rate limit at N = 256 and 50 ms (1.5%, 3.8% and 55% of frames missed the deadline), so these values are excluded from the confirmatory comparison. All budgets, the learned pair-selector heads and the statistical intervals are in the companion neural-pair-search study.

### 6.1 What did not work (kept on record)

- **Natural placement (v1.1).** With a small facade RIS about 110 m from the BS and users drawn from the whole street network, the RIS changed the worst-user rate by a median of under 0.05 bit/s/Hz, and about half of the frames had a served user with no traced path. That data is not released.
- **RIS-relevant pilots v1 and v2** failed their leverage checks. They were followed by the converged tracer and the front-half-space rule of v3, which this release uses. Their sealed tests were never opened.
- **Munich and Berlin** were built under the release rules but failed the leverage check at one or more sizes. They are held back for a future version with a pre-declared rule that also requires a weak reflected BS link.

## 7. Limitations

- The RF validation is of the conversion and of numerical integrity, not of measured city-scale propagation. Materials are Sionna defaults; there is no vegetation, there are no vehicles, and there is no street furniture.
- The RIS is an idealised wire lattice with two lumped loads, not a measured meta-atom.
- The 256-element `Z_RIS` uses only the 81-segment mesh; 64 and 128 show the mesh trend but do not prove convergence at 256.
- Placement diversity is limited: Rotterdam uses 4 sites, and validation comes from 3 of them.
- Users are outdoors only; channel estimates are perfect.

## 8. Reproducing the pipeline

| Stage | Entry point |
|---|---|
| Map audit | `scripts/fetch_bench_map_audit.py`, `scripts/audit_bench_area_coverage.py` |
| Geometry and ground fill | `scripts/prepare_bench_users_geometry.py`, `src/atomwise_ris/bench/ground_fill.py` |
| Users and sites | `scripts/generate_bench_users_preview.py` (`bench/users.py`, frozen at v1.1) |
| Validation and figures | `scripts/validate_bench_users_preview.py`, `scripts/render_bench_users_preview.py`, `scripts/export_case_paraview.py` |
| RIS impedance | `scripts/run_bench_zris_extract.py`, `scripts/compare_bench_zris_mesh.py`, `scripts/validate_bench_zris_bundle.py` |
| Ray→wire calibration | `scripts/p4_*.py`, `scripts/evaluate_hybrid_p4.py`, `src/atomwise_ris/hybrid/` |
| Trace, channels, package | `scripts/run_bench_production_trace.py`, `scripts/build_bench_production_channels.py`, `scripts/package_bench_production.py`, `scripts/verify_bench_production_gate.py` |
| README figures | `scripts/figures/` (see its README) |

```bash
uv venv && uv pip install -e ".[dataset,gis]"
PYTHONPATH=src:scripts python -m unittest discover -s tests
```

- Ray tracing needs the `simulation` extra (Sionna RT 2.0.1, GPU recommended); NEC-2 extraction needs PyNEC 2.3.4.
- Tests that need packaged data skip when it is absent.
- The shell wrappers `scripts/run_bench_*.sh` take `PYTHON`, `BENCH_REQUIRE_HOST` and `BENCH_HIGHMEM_LOCK` from the environment. Their `taskset` CPU lists keep the lab's timing cores (5 and 11) free; adapt them to your machine. `run_bench_phase0_rt.sh`, `run_bench_phase0b_scene.sh` and `run_bench_munich_smoke.sh` name the lab interpreter path: edit a copy, not the original.

**Provenance-locked files** are byte-identical to what produced the release, and their SHA-256 hashes are recorded in its provenance and in the v1.1 freeze lock: the v1.1 user generator, `hybrid/operator.py`, `scripts/package_bench_production.py`, the phase-0 audit scripts and wrappers, `bench/CoupledRIS-Bench/physics/`, and the two hash-locked records `docs/bench-users-v1-design-20261108.md` and `docs/bench-tracks-ground-v1.1-20261108.md`. Do not edit or move them.

**Exactness.** Every stage is seeded and hashes its inputs. Regeneration is exact up to floating-point rounding (about 1e-14 between machines), and Parquet layout can differ between `pyarrow` versions, so compare regenerated values with a tolerance, not file hashes. The released files and the hashes in their `provenance.json` are the reference.

**Code layout.** The `atomwise_ris` namespace package (no top-level `__init__.py`): `bench/` (users, ground fill, cases, channels, freeze check), `hybrid/` (operator, embedded-element model, ray coupling, P1–P4 gates), `physics/` (NEC-2 interface), `channels/` (precoder), `optimization/` and `evaluation/` (reference solvers, limits from `configs/experiments/matched_v1.json`).

**Records.** `docs/` holds dated design and protocol records; the criteria in each were declared before its run.

## 9. Licenses and attribution

- **3DBAG** (Rotterdam, Maastricht, Utrecht): CC BY 4.0, *3DBAG by the 3D geoinformation research group and 3DGI*.
- **AHN4 DTM:** CC0 1.0, via PDOK.
- **OpenStreetMap:** ODbL 1.0, *© OpenStreetMap contributors*.
- **Bavarian LoD2 / DGM1** (development maps only): see [`docs/dataset-card/LICENSES/`](docs/dataset-card/LICENSES/).
- **PyNEC / NEC++** (GPL): only numeric `Z_RIS` arrays are distributed, never solver code.
- **This code:** license not yet chosen.

## Citation

```bibtex
@misc{georisbench2026,
  title     = {{GeoRIS-Bench}: A Geospatially Grounded, Mutual-Coupling-Aware Benchmark for 1-bit RIS Control in Real Cities},
  author    = {{GeoRIS-Bench authors}},
  year      = {2026},
  publisher = {Mendeley Data},
  version   = {1.0},
  doi       = {10.17632/td3w4cwbg5.1}
}
```
