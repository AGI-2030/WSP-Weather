# Physics-Guided Mechanistic Weight Editing (`wsp-anneal`)

Code, synthesized candidate modules, baseline implementations, and archived held-out 2020 evaluation results for *Physics-Guided Mechanistic Weight Editing: Resolving Dynamical Mismatches in AI Weather Models with LLMs*.

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| `anneal/` | Teacher–Student–Controller harness (`controller.py`), clean-room sandbox reconstruction & constant-twin checks (`kit.py`, `model_base.py`), permutation rank-sum rules (`rules.py`), system prompts (`prompts/`), and GPU-free unit tests (`tests/`). |
| `scorecard/` | ERA5 physical & climate verification suite (190 items for SFNO and FourCastNet v0, 171 for Pangu-Weather): statistics (`stats.py`, `spectra.py`, `dist_year.py`, `regrid.py`), the full ERA5-only threshold calibration (v1 `a2_finalize.py`/`gate1_calib.py`/`null_model.py`, v2 `gate3_v2.py`, v3 `tails_year.py`/`gate1_v3.py`/`gate3_v3.py`/`freeze_v3.py`/`targets_v3.py`/`gate1_targets.py`/`monthly_refs.py`, v4 `gate3_v4.py`/`gate1_mask_impact.py`), and the model-side scorer and public criteria package (`modelside/`). |
| `data/` | ERA5 downloaders: 1.5° scorecard years (`fetch_year.py`, `fetch_1p5.py`), 13-level initial conditions for Pangu-Weather and SFNO (`fetch_ic13_sets.py`, `fetch_w100.py`), FourCastNet v0 frames (`fetch_frames.py`, `ic13_to_frames.py`), the WeatherBench 2 climatology (`fetch_clim.py`), and the transfer helpers. See `docs/DATA-PREPARATION.md`. |
| `models/` | Pretrained backbone adapters and loaders for **SFNO**, **Pangu-Weather 6h**, and **FourCastNet v0**. |
| `candidates/` | Winning backpropagation-free `make_candidate.py` build scripts and Teacher task cards across all three architectures (`sfno_Sb2_03/`, `pangu6_Sb2_02/` reported in the paper, `pangu6_Sa3_01/` the round-3 edit the controller froze, `fcn_v0_Sb5_01/`). |
| `baselines/` | Gradient fine-tuning of all editable interior weights (`gd_train_any.py`), Sinkhorn optimal-transport attractor fine-tuning (`ot_train.py`, `sinkhorn.py`), four-way SFNO `Struct-GD` / `Adapter-GD` ablations (`sfno_struct_gd_train.py`, `sfno_adapter_gd_train.py`, grid drivers `run_struct_gd_grid.py` / `run_adapter_gd_grid.py`, shared `common.py`, dev-only checkpoint choice `select_ckpt.py`, common readings `evaluate.py`, one-year kit readings `year_member.sh`; copy `paths.example.json` to `paths.json` first), and SFNO Block-B1 causal reversal & closed-form CLS control (`sfno_b1_causal.py`; the CLS candidate for the one-year readings is built by `build_cls.py`). |
| `results/` | Complete held-out 2020 evaluation JSONs across all models, baselines, and ablations (`ablations_2020/dev2016_2017/` keeps an earlier run of the SFNO ablations with 2016–2017 development years, cited as a sensitivity check), plus a standalone table reproduction script (`results/reproduce_paper_tables.py`). |
| `docs/` | `DATA-PREPARATION.md`: the ordered recipe for every data, threshold and checkpoint file the code reads. |
| `configs/` | Example machine and run configurations (`run-sfno.example.json`, `run-pangu6.example.json`, `run-fcn_v0.example.json`, `dry.example.json`). |

## Quick Verification (No GPU or ERA5 Data Required)

1. **Reproduce all held-out 2020 benchmark and ablation tables from archived JSONs:**
   ```bash
   python3 results/reproduce_paper_tables.py
   ```

2. **Run the unit tests (no GPU, no model, no data):**
   ```bash
   python3 anneal/tests/test_diag_budget.py
   python3 anneal/tests/test_release_fixes.py
   python3 anneal/tests/test_code_snapshot.py   # part 2 runs only if WSP_MEASURE_QUEUE names a queue script
   python3 anneal/tests/test_gate2_rounds.py    # needs numpy + scipy
   python3 anneal/tests/test_split_measure.py   # needs CPU PyTorch
   python3 anneal/tests/test_year_overlap.py    # needs CPU PyTorch
   ```

## Development Years

WSP runs, the GD native/drift baselines, the SFNO Struct-GD / Adapter-GD ablations and the closed-form CLS control use 2017–2018 development data; Sinkhorn OT uses 2016–2017, so the paper reports Sinkhorn OT in an appendix table. 2020 is the held-out test year for all. ERA5 1990–2018 is the calibration period of the scorecard.

## Running the Weight Programming Harness

0. Install the dependencies: `pip install -r requirements.txt` and `pip install git+https://github.com/Helmholtz-AI-Energy/pangu_weather` (needs CUDA GPUs, `curl` and `bwrap`).
1. Prepare ERA5 calibration/development/held-out trees following `docs/DATA-PREPARATION.md` and copy `configs/machine.example.json` to `configs/machine.json`.
2. Export the read-only sandbox tree and launch the controller:
   ```bash
   python3 anneal/export.py --machine configs/machine.json --model sfno
   python3 anneal/controller.py start --machine configs/machine.json --run-config configs/run-sfno.example.json --run-id sfno-run
   ```

## Citation

```bibtex
@article{zheng2026physics,
  title={Physics-Guided Mechanistic Weight Editing: Resolving Dynamical Mismatches in AI Weather Models with LLMs},
  author={Zheng, Xiang and Xu, Ning},
  year={2026}
}
```

See `LICENSE` and `requirements.txt` for licensing and Python dependencies.
