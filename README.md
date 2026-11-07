# Leakage-Guided Timestep Sampling for Private Tabular Diffusion Models

Code, raw results and figures for our ECE 285 course project (UC San Diego).

Tabular diffusion models can memorize training rows. A membership inference attacker can exploit this at some noise levels (timesteps) more than at others. We measure how much a TabDDPM-style model leaks at each timestep, separately for numerical and categorical columns. We then train with a sampling distribution over timesteps that favors the timesteps that leak less, and we compare this against controls and early stopping.

The full write-up is in `docs/report.pdf`. The earlier proposal is in `docs/proposal.pdf`.

## Main ideas

- A per-timestep leakage curve g(t) is measured with a single-step attack. The attack score is the (negative) denoising loss, averaged over 8 noise draws.
- Timesteps are sampled with p(t) proportional to exp(-lambda * g(t)). This is the distribution closest to uniform in KL divergence under a leakage budget. Uniform sampling is lambda = 0, and the fixed interval rule is a crude special case.
- Variants we test: an offline curve, an online version that re-estimates g(t) on a small audit split during training, and separate weights for numerical and categorical losses.
- Privacy is measured by a multi-timestep joint attack (logistic regression on log per-timestep losses). Utility is measured by TSTR (GBDT trained on synthetic rows, tested on real rows) and per-column marginal errors (Wasserstein for numerical, total variation for categorical).

## Repository layout

| Path | Content |
|---|---|
| `experiment.py` | Model, losses, attacks, metrics. Running it does the main experiment (uniform baseline, early-stopping checkpoints, fixed interval rule and controls, U-shaped sampler). |
| `experiment2.py` | Exponential tilt sweep (lambda = 1, 2, 4, 8) with checkpoints. Needs `results/` first. |
| `experiment3.py` | Online adaptive tilt and per-component weighting. Needs `results/` first. |
| `experiment4.py` | Robustness to training set size and training length. |
| `experiment5.py` | Validation with g(t) from a separate model on disjoint rows, plus a distance attack on generated rows. Uses the corrected timestep index. |
| `analyze.py` to `analyze5.py` | Aggregate the JSON results into figures and markdown tables. |
| `run_all.sh` to `run_all5.sh` | Run the full grids and log to `logs/`. A failed run stops the script. `run_all3.sh` and `run_all4.sh` wait for the earlier grid's `.done` file for up to 24 hours. |
| `results/` to `results5/` | Raw JSON output of each run, one file per dataset and seed. |
| `figures/` | All generated figures. |
| `summaries/` | The markdown tables written by the analysis scripts. |
| `logs/` | Console logs of the full runs. |
| `legacy/` | Our first small prototype, kept for reference. |
| `docs/` | Proposal and final report (PDF). |

## Reproduce

Requirements are a CUDA GPU (the code uses `cuda`), Python 3.12 and the packages in `requirements.txt`. Datasets are downloaded from OpenML on first use, so an internet connection is needed.

```bash
pip install -r requirements.txt

# main grid, 2 datasets x 3 seeds (about 1 hour per run on an RTX 4070 laptop GPU)
bash run_all.sh

# tilt sweep, then online and per-component variants, then robustness grid
bash run_all2.sh
bash run_all3.sh
bash run_all4.sh

# aggregate
python analyze.py
python analyze2.py
python analyze3.py
python analyze4.py

# validation
bash run_all5.sh
python analyze5.py
```

Run every command from the repository root. A single run can be started with `python experiment.py adult 0 2000 15000`, where the arguments are dataset (`adult` or `default`), seed, number of member rows and training steps.

## Notes and limitations

- The main grids use 3 seeds. The robustness grid uses 2 seeds.
- The model is a small MLP and the datasets are small, so the results describe a heavily overfitted regime.
- TSTR alone hides some damage to the marginal distributions. Please look at the WD and TV columns as well.
- The online variant measures g(t) as the relative gap in mean joint loss on an audit split. The offline version uses the AUC of the single-step attack. The two are different quantities.
- The categorical loss is a cross entropy on the clean category. This is a simplification of the TabDDPM multinomial loss. The categorical sampler is also simplified, since it ignores the current noisy category.
- The code now uses the corrected timestep index. The stored `results2/` to `results4/` were produced before this fix, with g(t) shifted by one step (at most 0.15% of the sampling distribution in total variation), and were not rerun. `analyze2.py` and `analyze3.py` plot them on the old axis.
- In `results/` to `results4/`, g(t) comes from the rows used for evaluation. `results5/` takes it from separate rows and found no visible selection bias. The quantile transform is still fitted on the evaluation members.
- The distance attack is weak on every model, so it cannot separate the tilt from early stopping. On this evidence the tilt does not clearly beat early stopping at matched utility.
- The stored results use WD and TV against the training members, TSTR with test values clipped by the quantile transform, and online runs whose audit members overlap the attack test half (252 of 500). The code now also reports `wd_test` and `tv_test`, passes raw test values to TSTR and keeps audit members out of the online attack test half. These changes take effect only on a rerun, so the stored results and the report do not reflect them.
- TPR at 1% FPR rests on about 10 test rows and is noisy.
