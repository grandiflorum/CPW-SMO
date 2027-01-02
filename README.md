# CPW-SMO

Generative Common-Process-Window Source-Mask Optimization (CPW-SMO): a feed-forward model
that maps a set of layouts and an initial source to one common source and one mask per
layout in a single inference pass.

The model consists of a target-set transformer encoder (Block 1), a curve transformer decoder (Block 2),
a common-source transformer decoder conditioned on the target set (Block 3).

## Layouts and Models

[Updated] Visit HF [Model Page](https://huggingface.co/grandiflorum/CPW-SMO) and download newest model using HF CLI.

Layouts are in `testdata`.

## Results

Test results are as follows. Mask sets, common source, and metrics of spec methods are in `results`.

| Group | EPE_mean_worst | EPE_std_worst | EPE_mean_norm | EPE_std_norm | CPW |
|---|---|---|---|---|---:|
| ICCAD-M | 1.925 | 1.100 | 1.350 | 0.875 | 43 |
| ICCAD-L | 2.025 | 1.275 | 1.350 | 0.950 | 41 |
| CHIP-1 | 2.375 | 1.375 | 1.400 | 0.875 | 39 |
| CHIP-2 | 2.475 | 1.400 | 1.575 | 1.025 | 37 |
| CHIP-3 | 2.225 | 1.225 | 1.575 | 1.000 | 39 |
| CHIP-4 | 2.400 | 1.275 | 1.475 | 0.825 | 39 |

Including baselines:

| Group | Neumann Worst | Neumann Norm | Neumann CPW | PAMOO Worst | PAMOO Norm | PAMOO CPW | NSGA Worst | NSGA Norm | NSGA CPW | CPW-SMO Worst | CPW-SMO Norm | CPW-SMO CPW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ICCAD-M | 4.550 <sub>±1.750</sub> | 3.225 <sub>±1.375</sub> | 27 | 4.175 <sub>±1.675</sub> | 3.000 <sub>±1.275</sub> | 25 | 5.325 <sub>±2.225</sub> | 3.600 <sub>±1.675</sub> | 20 | 1.925 <sub>±1.100</sub> | 1.350 <sub>±0.875</sub> | 43 |
| ICCAD-L | 4.950 <sub>±1.975</sub> | 3.525 <sub>±1.600</sub> | 25 | 4.575 <sub>±1.900</sub> | 3.200 <sub>±1.300</sub> | 25 | 5.675 <sub>±2.300</sub> | 3.850 <sub>±1.825</sub> | 19 | 2.025 <sub>±1.275</sub> | 1.350 <sub>±0.950</sub> | 41 |
| CHIP-1 | 5.325 <sub>±2.200</sub> | 3.525 <sub>±1.850</sub> | 22 | 4.800 <sub>±2.000</sub> | 3.150 <sub>±1.650</sub> | 22 | 5.875 <sub>±2.600</sub> | 3.925 <sub>±2.025</sub> | 16 | 2.375 <sub>±1.375</sub> | 1.400 <sub>±0.875</sub> | 39 |
| CHIP-2 | 5.225 <sub>±2.275</sub> | 3.500 <sub>±1.800</sub> | 22 | 4.725 <sub>±2.150</sub> | 3.275 <sub>±1.700</sub> | 21 | 5.925 <sub>±2.725</sub> | 3.950 <sub>±2.075</sub> | 17 | 2.475 <sub>±1.400</sub> | 1.575 <sub>±1.025</sub> | 37 |
| CHIP-3 | 5.200 <sub>±2.275</sub> | 3.550 <sub>±1.850</sub> | 23 | 4.850 <sub>±2.050</sub> | 3.250 <sub>±1.525</sub> | 24 | 5.825 <sub>±2.500</sub> | 3.875 <sub>±1.950</sub> | 18 | 2.225 <sub>±1.225</sub> | 1.575 <sub>±1.000</sub> | 39 |
| CHIP-4 | 5.100 <sub>±2.350</sub> | 3.450 <sub>±1.825</sub> | 24 | 4.675 <sub>±2.125</sub> | 3.350 <sub>±1.775</sub> | 22 | 5.975 <sub>±2.750</sub> | 3.975 <sub>±2.000</sub> | 16 | 2.400 <sub>±1.275</sub> | 1.475 <sub>±0.825</sub> | 39 |

- Due to different sampling positions of eval 40 points, EPE values may vary within ±0.25nm.
- CPW is within ±1 diff. Since CPW is an indicator of the bucket effect, its growth is, in most cases, determined by the layout that is the most difficult to optimize.

## Repository layout

```
init_source.npy          initial source
testdata                 eval layouts
cpw_smo/generative_cpw_smo/   generative model and inference pass
metrics/cpw/             CPW eval
lithosim/gen_litho/      transformer-based simulator surrogate (inference + checkpoint)
mo/, ret_loss/, so/, batch_mo/, smo/   supporting modules used by inference/evaluation
scripts/generative_cpw_smo/eval_fixed_groups.py   one-pass inference and CPW eval
```

## Usage

```bash
pip install -r requirements.txt

python scripts/generative_cpw_smo/eval_fixed_groups.py \
  --checkpoint checkpoint/CPW-SMO.pt \
  --target_root testdata \
  --gpu 0
```

Add `--socs_backend gen_litho` to use the GenLitho transformer surrogate
(`lithosim/gen_litho/genlitho_final.pt`) instead of the physical simulator
(default `--socs_backend full`).