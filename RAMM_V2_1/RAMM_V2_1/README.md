# RAMM V2.1 | Frozen-model replay

Use a fresh Linux dual RTX 3090 image with CUDA PyTorch, Python 3.12, rclone configured as gdrive: and about 450–500 GB of allocated disk. Keep the ZIP contents together. The default dataset path is /workspace/RAMM. Configure the remote before launching. Check charges for disk and network separately.

```bash
cd /workspace
python -m zipfile -e RAMM_V2_1.zip .
rclone lsf gdrive:RAMM --max-depth 1
nohup bash /workspace/RAMM_V2_1/start.sh sample > /workspace/ramm_v2.log 2>&1 < /dev/null &
tail -f /workspace/ramm_v2.log
```

Ctrl+C leaves tail only. Wait for FINISHED all and the last verified backup. The launcher does not terminate a paid instance. Use the same command to resume locally after failure. Successful asset-days are validated and reused. The log is overwritten by > on restart, so preserve old logs if needed. No simultaneous replay. An interrupted family needs its local checkpoints to resume. A new machine needs the input transfer and recomputation unless you separately restore checkpoints.

Modes for start.sh

- check downloads all required inputs and performs preflight without replay.
- sample downloads frozen models, metadata, available funding and only 42 daily input files and runs all settings on 31 Dec and 15 Feb across the three assets in each family. The second date is in 2024. Sample results are uploaded in this mode.
- all runs preflight, LSTM sample then remaining dates, verified backup, LightGBM sample then remaining dates, verified backup, analysis and verified backup. Failed checks stop the process. For a cost check use sample first. A fresh sample includes compiler overhead. The first family builds shared grids. Large days can take much longer.
- lstm, tree and report are individual stages for the optional notebooks 03, 04 and 05. These notebooks call the packaged scripts. Use either the unattended command or the notebooks.
- To see fee arithmetic without renting a GPU, run python reprice.py with pandas and pyarrow on any machine.

## Scope and data

Only the two original daily result tables, clock and protocol are bundled as references. Frozen models, 273 asset-days of test features, book indices, metadata, raw bookTicker and individual trades with checksums come from gdrive:RAMM. The copy can update differing local inputs. Missing monthly funding is retrieved from Binance if allowed by the protocol. Training arrays and aggregate archives are excluded. No training or parameter search is needed to run. Two GPU workers split asset-days dynamically, sharing forecast caches across families. PyTorch uses GPU acceleration, LightGBM uses CPU inference and the event simulation uses compiled CPU threads. Reduce RAMM_SIM_THREADS from 6 if needed. Do not set PYTHONOPTIMIZE.

Every asset-day checks both original fee paths against archived V1 key metrics. If a mismatch occurs, investigate the log, software versions, archive and checkpoint identity before proceeding. No substitution of archived outcomes. Each configuration starts flat with a separate 10 million USDT wallet and must finish flat daily. Historical strict trade-through, 300 ms grid, profiled latency and 200 ms live window remain. Latency is 150 ms public delay + measured inference + 27 ms processing/network/exchange + simulated jitter of up to 2 ms. A live window is distinct from order transmission time.

## Experiments

Each family covers 3 sources by 3 targets. Each has 33,033 wallet-days. The inventory ceiling limits open entry cost. It is neither required deployment nor a bound on future marked value. The original clip is 10,000 USDT with five lots.

- standard repeats 0/0 and 0.25/0.25 then stresses 0.25/1.5, 0.25/3, 0.25/5, 1/5 and 2/5 bp per side (passive/IOC). Synthetic assumptions. The forecast gate conservatively assumes an aggressive exit. Realized fees use each actual fill type. Separately fixed_fill_stress holds the original 0.25 fills constant and changes only IOC accounting.
- At 0.25/0.25, fixed_gamma replaces the policy risk coefficient with 0.17 while retaining frozen learned inputs. relax_margin is an adversarial stress. For supported nonpositive margins it ranks by fill probability using 1e-14 times probability and floors the sizing edge at 1e-9. ungated removes the entry lookup, ladder selection and edge sizing together, retaining proposal eligibility. symmetric and as_reference use simplified entry widths with common eligibility, risk and execution constraints. They are stylized controls.
- Each off-diagonal pair has matched_full and five single-stage swaps on the target-native clock, compared with the target-native standard wallet. The columns from_* identify model provenance. The forecast swap retains target execution curves. The conditional swap is a negative control because wider does not act on that score. These comparisons isolate substitutions in frozen models. They cannot establish general causal effects after retraining.
- risk_v2 uses a 100k ceiling, ten lots and 10% participation under 0.25/5 for every pair. capacity varies 10k, 50k, 100k, 500k, 1M, 3M and 6M ceilings with 5, 10, 15, 20 and 25 lots and 1%, 5% and 10% participation only for SOL to BTC and ETH at 0.25/0.25. Both use ceiling divided by lot count for nominal sizing, inventory scaled to the ceiling and depth limits. No L2 queue or endogenous impact model. A simulation cannot demonstrate executable multi-million capacity.

## Results

Local reruns/v2_1_<hash>/results under RAMM and gdrive:RAMM/Backtests/v2_1_<hash> contain Parquet tables, figures.pdf and final manifest. Read using pandas.read_parquet. Metrics include all calendar days, zero risk-free rate, fixed capital, 91-day and annualized Sharpe, drawdown, tail losses, costs, IOC share, gate, utilization, activity and concentration. A fill can be partial. Cycles and submitted orders differ. In paired.parquet, the named row minus its reference is the contrast. Fees use the flat baseline. Controls and capacity use same-source flat standard. Risk uses same-source 0.25/5. Transfer uses native at identical fees. Architecture compares LSTM minus tree. Undefined statistics are left missing.

Intervals use 5,000 paired circular seven-day block draws. ci_low/high refer to mean daily net or net difference. Sharpe intervals use the period scale. Two-sided p_weekly sign flips assume 13 independent symmetric weekly sums under the null. Holm corrections apply globally within each table and by experiment type and comparison. Concentration reports the five best days' share of positive profits plus net excluding the five highest days. All results are exploratory. The 91 dates were already examined and the capacity pairs were selected after inspection. No fresh holdout, claim of profitability or guaranteed increase in activity follows from this rerun.

## V2.1 decisions

- Run sample first to limit the initial download. Use all on the same machine to resume. All stages except report compile and test the Numba replay kernel before market file downloads. A sample validates two dates only. Full mode still checks the entire calendar. The sample includes 156 BTC, 156 ETH and 51 SOL paths per date per model family. This is 363 per date compared with 18 originally. Timing depends on market activity, compiler startup, shared grids and CPU concurrency.
- One 10,000 USDT unit now controls inventory skew in every experiment before clipping. Learned gamma can still depend on the lot limit. The capacity grid also changes clip, lot count and participation. The risk comparison is a bundled policy change. It cannot isolate the effect of changing the ceiling alone.
- The daily loss trigger remains 10,000 USDT on a 10 million wallet across settings. It triggers liquidation and does not guarantee a maximum realized loss. The report shows stop days by setting.
- Use paired differences and intervals for mechanism analysis. The additional Holm family in paired.parquet covers 126 contrasts jointly across models (72 swaps including matched full, 18 each for fixed gamma, ungated and margin stress). Other contrasts are missing in that column by design. This choice was made after V1. It is exploratory. Preserve global and grouped adjustments. With 13 weeks, a two-sided exact sign flip cannot produce a p below 2/8192. The 726-row global floor is 0.177246 and even 306 tests imply 0.074707. The report gives group sizes and attainable lower bounds. Do not choose the correction after observing which passes.
