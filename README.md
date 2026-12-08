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
| `experiment6.py` | **Final pipeline used in the report.** One run per dataset, seed, member count and training length. g(t) and the intervals come from a separate dev model on disjoint rows, audit members are kept out of every attack test half, and every model also faces a distance attack. Mode `full` runs all methods, mode `robust` runs the robustness subset. Resumes from stored runs. |
| `experiment7.py` | Supplementary checks on top of `experiment6.py`, reusing its g(t) and intervals from `nrp/data/g6.json`. Equal-width narrow intervals at the categorical peak, the joint peak and a random place, a dev model with its own quantile transform, pairwise dependence errors and TSTR with logistic regression, loss scale of the per-component weights, and wall-clock cost. |
| `analyze7.py` | Aggregates `results7/` into `summaries/summary7.md`. |
| `results7/` | Raw JSON of the supplementary runs (6 runs). |
| `analyze6.py` | Aggregates `results6/` into `summaries/summary6.md` and the figures in `figures/`. |
| `nrp/` | Kubernetes job files and generator for running the `experiment6.py` grid on the NRP Nautilus cluster. |
| `results6/` | Raw JSON of the final grid (18 runs). |
| `experiment.py` | Model, losses, attacks, metrics. Running it does the main experiment (uniform baseline, early-stopping checkpoints, fixed interval rule and controls, U-shaped sampler). |
| `experiment2.py` | Exponential tilt sweep (lambda = 1, 2, 4, 8) with checkpoints. Needs `results/` first. |
| `experiment3.py` | Online adaptive tilt and per-component weighting. Needs `results/` first. |
| `experiment4.py` | Robustness to training set size and training length. |
| `experiment5.py` | Validation with g(t) from a separate model on disjoint rows, plus a distance attack on generated rows. Uses the corrected timestep index. |
| `analyze.py` to `analyze5.py` | Aggregate the JSON results into figures and markdown tables. |
| `run_all.sh` to `run_all5.sh` | Run the full grids and log to `logs/`. A failed run stops the script. `run_all3.sh` and `run_all4.sh` wait for the earlier grid's `.done` file for up to 24 hours. |
| `results/` to `results5/` | Raw JSON of the earlier runs, before the fixes listed below. Kept for reference. |
| `figures/` | All generated figures. |
| `summaries/` | The markdown tables written by the analysis scripts. |
| `logs/` | Console logs of the full runs. |
| `legacy/` | Our first small prototype, kept for reference. |
| `docs/` | Proposal and final report (PDF). |

## Reproduce

Requirements are a CUDA GPU (the code uses `cuda`), Python 3.12 and the packages in `requirements.txt`. Datasets are downloaded from OpenML on first use, so an internet connection is needed.

```bash
pip install -r requirements.txt

# final grid used in the report: main runs (3 seeds, mode full) and robustness (2 seeds, mode robust)
python experiment6.py adult 0 2000 15000 full      # repeat for seeds 0-2 and for default
python experiment6.py adult 0 1000 15000 robust    # also 4000 15000 and 2000 30000, seeds 0-1
python analyze6.py

# supplementary checks (needs results6 for g; seeds 0-2, both datasets)
python experiment7.py adult 0
python analyze7.py

# on NRP: python nrp/gen_jobs.py (or python nrp/gen_jobs.py exp7), then kubectl apply -f nrp/jobs/ (needs the ConfigMap ece285-code and the PVC ece285-tab)

# earlier pipeline, kept for reference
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

- The report uses `results6/` only. Those runs use the exact multinomial posterior in the categorical sampler, g(t) and intervals from a separate dev model on disjoint rows, WD and TV against the real test rows, TSTR on raw test values, and audit members kept out of the attack test half. The earlier `results/` to `results5/` lack some of these fixes, and running the older analysis scripts overwrites the figures in `figures/`.
- The main grids use 3 seeds. The robustness grid uses 2 seeds.
- The model is a small MLP and the datasets are small, so the results describe a heavily overfitted regime.
- TSTR changes little for any method, so comparisons at matched TSTR are a weak test. Please look at the WD and TV columns as well. The tilt roughly doubles the numerical WD at lambda = 8.
- The online variant measures g(t) as the relative gap in mean joint loss on an audit split. The offline version uses the AUC of the single-step attack. The two are different quantities.
- The categorical loss is a cross entropy on the clean category, a simplification of the TabDDPM multinomial loss.
- The dev model of `results6` shares the quantile transform fitted on the evaluation members. `results7` repeats it with its own transform and gets the same curve and attack AUC.
- `results7` shows that the tilt at lambda = 8 distorts pairwise dependence more than early stopping, most on Default.
- The distance attack is weak on every model, so it cannot separate the tilt from early stopping.
- TPR at 1% FPR rests on about 10 test rows and is noisy.
