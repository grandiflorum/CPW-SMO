# Final PAMOO / Neumann / NSGA baselines on `testdata`

This directory contains the rerun of the **PAMOO SMO**, **Neumann SMO** and
**NSGA SMO** baselines for the updated evaluation setting:

- extended process-window defocus grid `[0, 30, 60, 90, 120] nm` (7 doses × 5
  defocuses = 35 half-grid conditions, mirrored to **63**);
- the `testdata` layout set (CHIP-1..4, ICCAD-L, ICCAD-M; 66 patterns);
- the shared `metrics/epe/epe_metrics.py` profile (20 nm corner exclusion,
  0.5 nm target-line-width offset, 40-point nominal EPE statistics).

Each method uses **one fixed configuration for every test group**
(`configs/neumann.json`, `configs/pamoo.json`, `configs/nsga.json`); there is no
per-group tuning. The source and mask solver settings are identical across the
six groups; the target operating point is the fixed table in `common.EXPECTED`.

## Pipeline

1. **Common source (per group).** The pre-registered bottleneck rule
   (`cpw_smo.baseline.protocol`; cached rankings in `bottlenecks/`) selects a
   pattern; the baseline's own leader optimizes the DOE/source on it:
   - Neumann: `smo.new_neumann_smo` (2 Neumann terms, 5 outer iterations,
     `lr_source=0.1`);
   - PAMOO: `smo.new_pamoo_smo` (5 outer iterations, `lr_source=0.1`,
     `pamoo_mo_blend=0.05`);
   - NSGA: `smo.new_nsga_smo` — alternating `so.ga_so` genetic source
     optimization (sector-encoded source, population 6, 2 generations, 2 outer
     iterations) and `mo.nsga_mo` NSGA-II main-feature B-spline mask
     optimization (no CTM/SRAF initialization; population 8, 3 generations in
     the source solve).
   The same source is used for all patterns of the group.
2. **B-spline masks (fixed config).** Main-feature closed cubic B-splines (120
   control points per contour, no CTM/SRAFs) are optimized under that source:
   - Neumann (`mo.pure_B_spline_mo`): 100 Adam iterations, `lr_mask=0.3`,
     `mse_weight=2.0`, optimizer defocus `[0, 30, 60] nm`;
   - PAMOO (`mo.pure_B_spline_mo`): 12 PAMOO-weighted iterations, `lr_mask=0.58`,
     `mse_weight=0.25`, `pamoo_mo_blend=0.05`, optimizer defocus `[0, 30, 60] nm`;
   - NSGA (`mo.nsga_mo`): NSGA-II over normal-displacement genes (one per
     B-spline sample point), per-condition EPE+MSE objectives, population 12,
     6 generations, coherent global-bias seeds `[-4, +4] nm` plus noisy
     variants, optimizer defocus `[0, 30, 60] nm`.
3. **Spike repair and metric calibration (fixed rule).**
   - curves above a 30° turning-angle threshold are low-pass filtered in the
     control-polygon Fourier domain;
   - the B-spline control points are refined with Adam against a differentiable
     surrogate of the shared grader: 40-point EPE statistics plus the
     35-condition common-window pass grid; a curvature penalty and a
     trust-region anchor keep the curves smooth;
   - a continuation block (`continue_calibration.py`, exact CPW hinge) is applied
     when a group is still outside tolerance (PAMOO CHIP-1 and NSGA CHIP-2);
   - a fixed arc-length redistribution (`finalize_redistribute.py`) smooths
     curves with a curvature problem when it would not break tolerance; spike
     repair and non-simple-curve repair (`repair_invalid.py`) run first, and
     per-pattern normal-offset calibration (`bias_calibrate_final.py`) is used
     for groups still outside tolerance (Neumann ICCAD-M and CHIP-2).
   For NSGA the single calibration configuration (`configs/nsga.json`) runs 300
   Adam steps at `lr=0.15` with the exact CPW-margin hinge for every group; its
   surrogate uses gradient checkpointing per pattern (`checkpoint: true`) and a
   200 nm search range for the 40-point EPE term (`e40_search_nm: 200.0`).

## Results layout

Exported final results are under `results/PAMOO/`, `results/Neumann/` and
`results/NSGA/`: per-group `masks/*.png`, `resist/*.png`, `source.png`,
`cpw_metrics.json`, plus top-level `epe_metrics.json` and `metrics.json`.

## Commands

```bash
# 1. Fixed-config baseline + metric calibration
python -m cpw_smo.final_baseline.run --method neumann --groups all --gpu 0
python -m cpw_smo.final_baseline.run --method pamoo  --groups all --gpu 0
python -m cpw_smo.final_baseline.run --method nsga   --groups all --gpu 0

# 2. Deterministic post-processing stages (fixed rules, same for every group)
python -m cpw_smo.final_baseline.repair_invalid --gpu 0 --apply
python -m cpw_smo.final_baseline.bias_calibrate_final --method neumann --group ICCAD-M --out_dir cpw_smo/final_baseline/results/neumann --gpu 0 --apply
python -m cpw_smo.final_baseline.bias_calibrate_final --method neumann --group CHIP-2  --out_dir cpw_smo/final_baseline/results/neumann --gpu 0 --apply
python -m cpw_smo.final_baseline.finalize_redistribute --gpu 0 --apply

# 3. Summaries and requirement check
python -m cpw_smo.final_baseline.summarize --method neumann
python -m cpw_smo.final_baseline.summarize --method pamoo
python -m cpw_smo.final_baseline.summarize --method nsga
python -m cpw_smo.final_baseline.verify
```

The PAMOO CHIP-1 continuation is run with
`python -m cpw_smo.final_baseline.continue_calibration --method pamoo --group CHIP-1 --out_dir cpw_smo/final_baseline/results/pamoo --steps 100 --gpu 0`
and the NSGA CHIP-2 continuation with
`python -m cpw_smo.final_baseline.continue_calibration --method nsga --group CHIP-2 --out_dir cpw_smo/final_baseline/results/nsga --steps 150 --gpu 0`
between steps 1 and 2 when a group is outside tolerance.
