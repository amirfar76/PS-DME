# Post-Selection Distributional Model Evaluation (PS-DME)

Official code for the paper:

> **Post-Selection Distributional Model Evaluation**  
> Amirmohammad Farzaneh and Osvaldo Simeone  
> King's College London / Northeastern University London  
> [arXiv preprint](https://arxiv.org/abs/2603.23055)

---

## Overview

PS-DME is a framework for statistically valid distributional evaluation of pre-selected models under **full data reuse**.  
Given a pool of *K* candidate model configurations, a user-defined selection rule identifies a promising subset 𝒦 ⊆ {1, …, K}, and PS-DME constructs post-selection confidence bands for the CDF of the key performance indicator (KPI) of each selected configuration. The bands satisfy a guaranteed **false coverage rate (FCR)** bound, enabling reliable comparison of performance–reliability trade-offs without committing to a single KPI threshold.


---

## Repository Structure

```
ps-dme/
│
├── experiments/
│   ├── synthetic/
│   │   ├── run_synthetic.py           # Fig. 4 – PS-DME vs SS-DME on synthetic ridge regression
│   │   └── run_synthetic_bj.py        # App. D – PS-DME (DKW) vs PS-DME (Berk–Jones)
│   │
│   ├── llm/                           # All scripts in this folder run from this directory
│   │   ├── download_data.py           # Step 0 – download Spider dataset from HuggingFace
│   │   ├── generate.py                # Step 1 – run LLM on GPU, produce materialized_results.jsonl
│   │   ├── analyze.py                 # Step 2 – FCR check + CDF band plots
│   │   ├── run_llm_best_guaranteed_kpi.py   # Fig. 5 – best guaranteed KPI vs target probability
│   │   ├── run_llm_selection_quality.py     # App. E.1 – best guaranteed KPI vs split ratio
│   │   ├── src/
│   │   │   ├── posthoc_bands.py       # PS-DME / SS-DME epsilon formulas
│   │   │   ├── spider_eval.py         # SQL execution + token F1 reward
│   │   │   ├── strategies.py          # Prompt builders (single / BoN / IAD)
│   │   │   ├── cache.py               # Disk-based generation cache
│   │   │   └── llm_client.py          # Local HuggingFace model wrapper
│   │   └── configs/
│   │       ├── spider_run.yaml        # Small config (30 examples, 4 strategies) – for testing
│   │       └── spider_run_more.yaml   # Full config (200 examples, 43 strategies) – paper results
│   │
│   ├── telecom/
│   │   ├── run_oran.py                # App. E.2 – main figure (two panels, two γ values)
│   │   └── run_oran_single_setting.py # App. E.2 – single (calib_fraction, γ) + band-width plot
│   │
│   └── server_logs/
│       ├── run_server_logs.py                   # App. E.3 – HTTP server-log latency CDF bands
│       └── run_server_logs_calibrator_compare.py # App. E.3 – comparing power e-calibrators
│
├── figures/
│   ├── fig3_cdf_band_search.py        # Fig. 3 – searches for a 3-panel band example
│   ├── fig3_cdf_band_fixed.py         # Fig. 3 – reproduces the exact saved paper example
│   ├── fig_bj_vs_dkw_bands.py         # App. D – BJ vs DKW band overlay (single example)
│   ├── fig_miscoverage_illustration.py # App. A – miscoverage event illustration
│   └── fig_width_analysis.py          # App. A / Lemma 3 – band-width comparison figure
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

### For all experiments except LLM generation

Clone the repo and install the core dependencies:

```bash
git clone https://github.com/<your-handle>/ps-dme.git
cd ps-dme
pip install numpy scipy matplotlib pandas scikit-learn pyyaml requests seaborn
```

### For the LLM generation step only (GPU machine)

On the GPU machine (e.g. RunPod), additionally install:

```bash
pip install torch transformers tqdm datasets sqlparse
```

---

## Reproducing the Experiments

### 1 · Synthetic experiment (Sec. 5.2, Fig. 4)

Run from the repo root.

```bash
# n = 20 calibration samples (Fig. 4a)
python experiments/synthetic/run_synthetic.py \
    --out_dir outputs/synthetic_n20 \
    --K 2000 --M 1000 \
    --d 10 --sigma 1.0 \
    --n_train 600 --n_eval 20 \
    --replications 100 \
    --delta 0.1 \
    --x_values "0.1,0.2,0.3"

# n = 100 calibration samples (Fig. 4b)
python experiments/synthetic/run_synthetic.py \
    --out_dir outputs/synthetic_n100 \
    --K 2000 --M 1000 \
    --d 10 --sigma 1.0 \
    --n_train 600 --n_eval 100 \
    --replications 100 \
    --delta 0.1 \
    --x_values "0.1,0.2,0.3"
```

| Argument | Description |
|---|---|
| `--K` | Number of candidate regularisation parameters |
| `--M` | Number of configurations to pre-select |
| `--n_eval` | Calibration dataset size *n* |
| `--x_values` | Comma-separated SS-DME selection fractions `n_sel/n` |
| `--delta` | Target FCR level δ |
| `--replications` | Number of random dataset splits (100 used in paper) |

**Outputs** (in `--out_dir`): `best_upper_quantile_bounds.pdf`, `best_lower_quantile_bounds.pdf`, `selection_summaries.json`

---

### 2 · BJ vs DKW comparison (App. D)

Run from the repo root.

```bash
python experiments/synthetic/run_synthetic_bj.py \
    --out_dir outputs/synthetic_bj \
    --K 2000 --M 1000 \
    --d 10 --sigma 1.0 \
    --n_train 600 --n_eval 100 \
    --replications 100 \
    --delta 0.1
```

**Outputs**: `best_upper_quantile_bounds.pdf`, `best_lower_quantile_bounds.pdf`

---

### 3 · LLM text-to-SQL experiment (Sec. 5.3, Fig. 5)

All scripts in `experiments/llm/` import from the local `src/` package, so **run all of them from that directory**:

```bash
cd experiments/llm
```

**Step 0 – Download the Spider dataset**

```bash
python download_data.py --data_dir data/spider
```

This downloads the Spider train/validation splits from HuggingFace (`xlangai/spider`). The SQLite databases required by `generate.py` must be downloaded separately from the [official Spider release](https://yale-lily.github.io/spider) and placed at `data/spider/database/<db_id>/<db_id>.sqlite`.

**Step 1 – Generate LLM outputs (GPU required)**

```bash
python generate.py --config configs/spider_run_more.yaml
```

- `spider_run_more.yaml` runs 43 strategies (greedy + BoN ×18 + IAD ×18) over 200 examples as in the paper.
- `spider_run.yaml` is a smaller config (30 examples, 4 strategies) for quick testing.
- Results are cached automatically to `runs_cache_v2/`; re-running skips already-computed examples.
- Outputs `materialized_results.jsonl` to `runs/<run_name>_Qwen__Qwen2.5-7B-Instruct/`.

**Step 2 – FCR check and CDF band plots**

```bash
python analyze.py --config configs/spider_run_more.yaml
```

**Outputs** (in `runs/<run_name>/plots/`): `fcp_hist.pdf`, `cdf_band_example_<strategy>.pdf`

**Step 3 – Best guaranteed KPI vs target probability (Fig. 5)**

```bash
python run_llm_best_guaranteed_kpi.py \
    --input runs/spider_decoding_temps_iad_bon_smallT_Qwen__Qwen2.5-7B-Instruct/materialized_results.jsonl \
    --out_dir outputs/llm_spider \
    --max_examples 50 \
    --replications 100 \
    --delta 0.1 \
    --x_values "0.1,0.2,0.3"
```

| Argument | Description |
|---|---|
| `--input` | Path to `materialized_results.jsonl` from Step 1 |
| `--max_examples` | Sub-sample to this many examples (50 used in paper) |
| `--x_values` | SS-DME selection fractions to compare |
| `--delta` | Target FCR level δ |
| `--replications` | Number of random splits (100 used in paper) |

**Outputs**: `best_upper_quantile_bounds.pdf`, `best_lower_quantile_bounds.pdf`

**Step 4 – Best guaranteed KPI vs split ratio (App. E.1)**

```bash
python run_llm_selection_quality.py \
    --input runs/spider_decoding_temps_iad_bon_smallT_Qwen__Qwen2.5-7B-Instruct/materialized_results.jsonl \
    --out_dir outputs/llm_spider_split \
    --num_trials 100 \
    --delta 0.1
```

**Outputs**: `llm_best_guaranteed_kpi_vs_split.pdf`, `llm_band_width_vs_split.pdf`

---

### 4 · O-RAN telecom experiment (App. E.2)

The [Colosseum O-RAN dataset](https://github.com/wineslab/colosseum-oran-commag-dataset) (Bonati et al., 2021) is **downloaded automatically** on first run. The KPI is the downlink buffer occupancy of the URLLC slice (negatively oriented). Run from the repo root.

**Main figure** — two panels, two calibration fractions, two target probabilities 1−γ:

```bash
python experiments/telecom/run_oran.py \
    --data_dir data/oran \
    --output_dir outputs/oran \
    --selection_top_m 6 \
    --delta 0.1 \
    --calib_fractions "0.15,0.30" \
    --gamma_targets "0.10,0.20" \
    --split_fracs "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9" \
    --num_trials 100
```

| Argument | Description |
|---|---|
| `--data_dir` | Directory where the dataset will be downloaded and cached |
| `--calib_fractions` | Two calibration fractions for the two panels |
| `--gamma_targets` | Two failure probabilities γ shown in each panel |
| `--selection_top_m` | Number of configurations to pre-select (6 in paper) |
| `--num_trials` | Number of random calibration splits (100 in paper) |

**Outputs**: `oran_best_guaranteed_kpi_two_calib_two_gamma.pdf`, `.csv`, `_summary.json`

**Single-setting variant** (also produces a band-width vs split-ratio plot):

```bash
python experiments/telecom/run_oran_single_setting.py \
    --data_dir data/oran \
    --output_dir outputs/oran_single \
    --calib_fraction 0.30 \
    --gamma_target 0.10 \
    --selection_top_m 6 \
    --delta 0.1 \
    --num_trials 100
```

**Outputs**: `oran_best_guaranteed_kpi_vs_split.pdf`, `oran_band_width_vs_split.pdf`

---

### 5 · HTTP Server-Log latency experiment (App. E.3)

Download the HTTP server log dataset from [Kaggle](https://www.kaggle.com/) (free account required) and place the file at `data/server_logs/logfiles.log`. Run from the repo root.

```bash
# Main CDF band figure
python experiments/server_logs/run_server_logs.py \
    --data_dir data/server_logs \
    --logfile logfiles.log \
    --out_dir outputs/server_logs \
    --K 30 --M 12 --delta 0.1 \
    --min_total 200 --cal_frac 0.3 --reps 300

# Calibrator comparison (τ = 1/100, 1/3, 1/2)
python experiments/server_logs/run_server_logs_calibrator_compare.py \
    --data_dir data/server_logs \
    --logfile logfiles.log \
    --out_dir outputs/server_logs_calibrators \
    --K 30 --M 12 --delta 0.1 \
    --min_total 200 --cal_frac 0.3 --reps 300
```

| Argument | Description |
|---|---|
| `--data_dir` | Directory containing the log file |
| `--logfile` | Log filename (default: `logfiles.log`) |
| `--K` | Number of (HTTP method, path) candidate configurations |
| `--M` | Number of configurations to select |
| `--cal_frac` | Fraction of data used as calibration |
| `--min_total` | Minimum log entries per config to be eligible |
| `--reps` | Number of random calibration/holdout splits |

**Outputs**: `cdf_band_representative.pdf`, `cdf_band_compare_calibrators.pdf`, `fcp_density.pdf`

---

### 6 · Paper figures

Run from the repo root.

**Fig. 3 – CDF band example (SS-DME / N-PS-DME / PS-DME)**

```bash
# Option A: search for a trial satisfying the paper's contrast pattern (slow)
python figures/fig3_cdf_band_search.py --out_dir outputs/fig3

# Option B: reproduce the exact saved example from the paper (fast)
python figures/fig3_cdf_band_fixed.py --out_dir outputs/fig3
```

**BJ vs DKW band overlay (App. D)**

```bash
python figures/fig_bj_vs_dkw_bands.py --out_dir outputs/fig_bj
```

**Miscoverage illustration (App. A)**

```bash
python figures/fig_miscoverage_illustration.py
# Saves figure_no_miscoverage.pdf and figure_miscoverage.pdf in the current directory
```

**Band-width analysis (App. A, Lemma 3)**

```bash
python figures/fig_width_analysis.py
# Saves width_analysis_zoomed_eval_ratio_multiple_tau.pdf in the current directory
```

---

## Method Summary

For each selected model *k* ∈ 𝒦, PS-DME constructs the confidence band

$$[L_k(x),\, U_k(x)] = \left[\widehat F_k(x) - \varepsilon_k,\; \widehat F_k(x) + \varepsilon_k\right]$$

with half-width

$$\varepsilon_k = \sqrt{\frac{1}{2n_k} \log\!\left(\frac{2}{f^{-1}\!\left(\frac{K}{\delta |\mathcal{K}|}\right)}\right)}$$

where $f_\tau(p) = (1-\tau)p^{-\tau}$ is the power e-calibrator, $\widehat F_k$ is the empirical CDF of the full calibration dataset $\mathcal{D}_k$, and $\delta$ is the target FCR level.

The optimal calibrator parameter is

$$\tau^\star = -\frac{1}{W_{-1}\!\left(-\frac{\delta|\mathcal{K}|}{eK}\right)}$$

where $W_{-1}$ is the lower branch of the Lambert $W$ function.

---

## Citation

```bibtex
@inproceedings{farzaneh2025psdme,
  title     = {Post-Selection Distributional Model Evaluation},
  author    = {Farzaneh, Amirmohammad and Simeone, Osvaldo},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

---

## Acknowledgements

This work was supported by the European Research Council (ERC) under the European Union's Horizon Europe Programme (grant No. 101198347), an EPSRC Open Fellowship (EP/W024101/1), and EPSRC project EP/X011852/1.
