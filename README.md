# Beyond Prediction

**Cross-Asset Generalisation, Execution Risk and Inventory Control in High-Frequency Market Making**

Aritra Majumdar and Deblina Chowdhury  
Heritage Institute of Technology, Kolkata, India

[Related SSRN preprint paper · 7490299](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7490299)

## Research question

When a market maker loses less after a model change, did it select better trades or simply trade less? RAMM separates three decisions that can change the answer. The forecaster estimates market conditions, the execution rule decides which quotes qualify, and the inventory policy sets order sizes.

We replay Binance USD-M perpetual futures on Bitcoin (BTC), Ether (ETH) and Solana (SOL) from **31 December 2023 through 30 March 2024**, inclusive. A route such as SOL → ETH uses parameters learned on Solana to trade Ether. Three sources, three targets and two model families (LSTM and LightGBM) give 18 policies per common setting.

**Start with the archived results** if you want to review the evidence. You can reproduce the statistical analysis on a CPU. A fresh execution replay also requires the market data, fitted models and GPU environment described below.

## Which runs support the paper?

| Experiment | Frozen run | Configurations | Wallet-days | Main QRD results |
|---|---|---:|---:|---|
| V2.1 · Component and risk comparisons | `v2_1_a0266904c7bc` | 726 | 66,066 | Section 4, Tables 1–3, Figures 1–2 |
| V2.2 · 50,000 USDT capital and depth study | `v22_50k_8783a3207d82` | 1,674 | 152,334 | Sections 5–7, Tables 4–7, Figures 3–5 |

One wallet-day is one simulated configuration on one date. The two experiments share the same 91 dates and fitted models. Their 218,400 records do not represent independent market observations.

**Keep the V1 references.** V2.1 checks its equal-fee baselines against 3,276 archived V1 wallet-days across 13 fields. V2.2 checks 364 overlapping wallet-days against V2.1 across eight fields. Neither check adds an independent test period. The original V1 notebooks need no rerun when the reference files are available.

## Main findings

- **Execution rules change transfer outcomes.** Replacing only the execution curve with the SOL curve turns losses into gains on BTC and ETH for both model families. Replacing only the forecast leaves all four totals negative. The design cannot separate the curve's shape from a stricter admission threshold.
- **Model comparisons depend on the benchmark.** None of 63 paired LSTM versus LightGBM comparisons rejects after Holm adjustment. This does not establish equivalence. The comparison covers the fitted policies, including their downstream components.
- **Loss reduction can come from lower turnover.** Depth limits reduce losses for all 12 BTC- and ETH-trained policies. Eleven earn less per unit traded. All 12 still lose money.
- **Fees affect order submission.** Holding the passive fee at 0.25 basis points (bp) and raising the immediate-or-cancel (IOC) fee from 0.25 to 5 bp reduces completed cycles from 45,147 to 29 across the 18 alternatives. IOC exits represent 7.89% of baseline turnover. The entry rule budgets for an aggressive exit on each potential fill.

## Repository guide

Paths below are relative to the project root. The standalone manuscript ZIP contains the LaTeX source and figures only.

| Path | Purpose |
|---|---|
| `Thesis/data/` | Frozen daily records, metrics, paired comparisons, manifests, protocol and timing profile |
| `Thesis/analysis.py` | Checks archived outputs and regenerates the statistical summaries, tables and plots |
| `Thesis/primary18.json`, `Thesis/paired18.json` | Main depth policies and matched sizing comparisons |
| `Thesis/SHA256SUMS` | Integrity checks for the archived analysis package |
| `RAMM_V2_1/` | Frozen-model replay, sample runs, component substitutions and reporting |
| `RAMM_V2_1/reference/` | Required protocol and V1 reference records |
| `RAMM_50K/` | V2.2 capital, depth, stop and fee experiments |
| `Thesis/code/` | Archived replay code and model creation script |
| `papers/data.py`, `papers/verify.py` | Additional paired tests and cross-run checks for the working paper |
| `manuscript/main.tex`, `manuscript/fig/` | QRD article and five vector figures |

## 1. Reproduce the archived analysis on CPU

Use Python 3.12 and a clean checkout. Run the commands from the project root in a Bash shell. Verify the original files first because the analysis regenerates outputs. To preserve the archive, the commands below run the analysis in a temporary copy.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Thesis/requirements.txt
(cd Thesis && sha256sum -c SHA256SUMS)
```

Continue only if the checks pass. On macOS, use `shasum -a 256 -c SHA256SUMS` inside `Thesis/`.

```bash
work=$(mktemp -d)
cp -R Thesis "$work/Thesis"
(cd "$work/Thesis" && python analysis.py)
printf 'Regenerated outputs in %s/Thesis\n' "$work"
```

Inspect the regenerated `primary18.json`, `paired18.json`, `tab/` and `fig/`. The archive analysis and the conference manuscript use different table layouts. In particular, QRD Table 7 reports counts of active and profitable policies. Active means at least one completed cycle. Profitable means net proceeds above zero.

For the additional paper checks, run the following from the project root. This writes table fragments under `papers/tab/`.

```bash
(cd papers && mkdir -p tab && python verify.py)
```

Expected checks include `Matched 1638` twice, once per family, and `Matched 364` for the cross-version comparison. Keep Python assertions enabled. A mismatch warrants checking the input hashes and configuration identifiers before interpreting the results.

### How to read the data

| File in `Thesis/data/` | Contents |
|---|---|
| `lstm_daily.parquet`, `tree_daily.parquet` | V2.1 daily records, 33,033 per family |
| `metrics.parquet`, `paired.parquet` | V2.1 configuration summaries and paired contrasts |
| `fixed_fill_stress.parquet` | Mechanical fee sensitivity with the original fills held fixed |
| `daily50.parquet`, `metrics50.parquet` | V2.2 daily records and configuration summaries |
| `benchmark50.parquet` | Timing subset already included in the full results. Do not append these rows |
| `manifest.json`, `manifest50.json` | Run metadata and recorded output checksums |

For the main V2.2 comparison, filter `daily50.parquet` to `inventory_ceiling=50000`, `limit=5`, `stop_loss_usdt=125` and `fee_bp=taker_bp=0.25`. Pair `depth` with `standard` by family, source, target and UTC date. Expect 1,638 pairs. Compare the two sizing rules within V2.2 so that capital and stops remain fixed.

## 2. Replay market events on two GPUs

Skip this section for statistical review. The launchers assume Linux, two visible CUDA GPUs, a CUDA-enabled PyTorch installation, Python 3.12 and a configured `rclone` remote named `gdrive:`. The reference runs used two RTX 3090s. The scripts use `/workspace/RAMM` for the dataset, caches and results.

**External inputs and costs.** The launchers read from `gdrive:RAMM` and upload results to Drive. They require access to the prepared dataset, frozen weights, protocol, latency profile and funding inputs. A public clone alone does not supply those files. The underlying [Binance public archive](https://data.binance.vision/) supplies market data. It does not supply fitted models. Check storage, bandwidth and rental charges before starting. Never commit Drive credentials or tokens.

From the project root, check the remote and run the sample first.

```bash
nvidia-smi
rclone lsd gdrive:RAMM
bash RAMM_V2_1/start.sh sample
```

The sample covers 31 December 2023 and 15 February 2024 across all three instruments. Expect 726 wallet-days **per model family** and a verified backup. The sample is part of the full period. The `check` mode can fetch the entire input set.

After `FINISHED sample`, run V2.1 on the same machine.

```bash
bash RAMM_V2_1/start.sh all
```

Wait for `FINISHED all` and verify the backup. Keep the local data, results and cache intact. V2.2 explicitly reads `/workspace/RAMM/reruns/v2_1_a0266904c7bc`. Changing hashed source files can change the run directory. Do not rename a different run to bypass this dependency.

```bash
bash RAMM_50K/launch.sh 165
```

The argument sets a 165-minute process timeout. It does not stop a rented machine. A pause or timeout leaves the experiment incomplete. Retain the local checkpoints for resumption. Confirm `FINISHED 50K`, 152,334 wallet-days and the remote backup before releasing the machine. Run only one launcher at a time.

## 3. Build the QRD manuscript

Use a full TeX Live installation or upload the LaTeX ZIP to Overleaf. In the standalone ZIP, `main.tex` is already at the project root. For the repository layout, run the following.

```bash
cd manuscript
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The manuscript includes the references and tables in the source. Rebuilding the PDF uses the supplied vector figures and does not rerun any market simulation.

## Statistical interpretation and limits

We pair policies on identical dates, sum daily differences into 13 seven-day blocks and enumerate all 8,192 weekly sign assignments. The two-sided test assumes independent, sign-symmetric weekly effects under the null. Holm adjustment applies within the reported comparison families. The 18 zero-profit tests and the 18 sizing tests answer separate questions. Pointwise intervals use 5,000 circular block bootstrap draws.

The main capital experiment resets each simulated wallet to 50,000 USDT daily. It uses five lots, a 125 USDT daily loss trigger and a fixed 10,000 USDT inventory-skew reference. Liquidation costs can carry losses beyond the trigger. Returns use allocated capital. Peak inventory measures exposure. Each policy represents a separate alternative, so summing their profits would misstate the return on one wallet.

The replay uses displayed best quotes, strict trade-through fills and a participation limit. It cannot reconstruct queue priority, market impact or how other participants would respond. Fees are experimental assumptions. Pilot runs and inspection of the same 91 days informed the hypotheses. A matched-admission-rate control, event-level forecast accuracy comparisons and an untouched evaluation period remain open tests.
