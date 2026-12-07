# WSN A1 — Stage 8: model verification and experimental evaluation

**Communication- and Conversion-Aware Dataflow Scheduling for Hybrid Photonic-Electronic LLM Inference**  
Mohammadmilad Sayyad — UNC Charlotte — Wireless Sensor Networks, Fall 2026

## Reproduce

Python 3.10+; tested with Python 3.13.5 and NumPy 2.3.5. The timing simulator uses the standard library. NumPy is only needed for ideal-arithmetic numerical tests. From this directory:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py --output reproduced
```

Do not run with `python -O`: the additional Stage 8 independent audit uses assertions. The original validator uses explicit exceptions. No GPU or real LLM weights are required. For a single scenario:

```bash
python experiments.py --context 8192 --output nominal_replay
```

All Stage 7 simulator modules are retained unchanged. `evaluate.py` adds reproducible parameter sweeps, a separate demand/concurrency/ownership audit, deterministic nominal replay, ten numerical attention checks, and an ablation that disables prefetch without changing physical buffer capacity.

## Experimental design

- E1: context 512, 1024, 2048, 4096, 8192.
- E2: external memory bandwidth 16, 32, 64, 128 GB/s.
- E3: encoding rate 4, 16, 64 GB/s per DCI.
- E4: programming service time 0.1, 0.5, 2 us per tile.
- E5: effective logical MVP service time 10, 40, 100 ns (includes DAC/PTC/ADC; not a separate converter-rate sweep).
- E6: digital service rate 0.25, 1, 4 Gupdates/s per DCI.
- E7: compare baseline, asynchronous CCALS with prefetch disabled, and normal CCALS for the five contexts. Disable prefetch by adding an edge from the previous tile update to the next tile fetch on each worker; retain two physical slots, all other constraints and priorities.
- E8: four joint stress scenarios isolating memory, encoding, PTC, and digital service demand. These are illustrative synthetic rate combinations, not calibrated device operating points.

E1–E6 vary one parameter at a time relative to the nominal setting. E1–E6 include 21 sweep points, sharing one nominal configuration across all six families; E8 adds four distinct configurations. Therefore there are 25 main comparison rows representing 20 unique configurations (40 distinct main schedule executions), plus five no-prefetch ablations (45 validated schedules, excluding redundant replays and unit-test executions).

## Results directory

- `paired_comparison.csv`: one row per main sweep point, including shared nominal duplicates, parameters, attention/layer latency, speedup, reductions, lower bound and demand bottleneck.
- `sweep_summary.csv`: per-method raw simulator metrics for every main comparison point, including utilization, counts and buffer occupancy.
- `prefetch_ablation.csv`: per-method metrics for five contexts, including no-prefetch variant. These ablation metrics are reproducible; task-level ablation traces are not included.
- `traces/case_XX/`: configuration JSON, both complete main task traces, per-resource detail and summary for every unique main configuration (20 cases). Case IDs are joined through `paired_comparison.csv`.
- `verification.csv`: audit status for all 45 distinct evaluated schedules.
- `online_softmax_checks.csv`: ideal-arithmetic max absolute error for ten deterministic seeds.
- `test_log.txt`, `evaluation_log.txt`, `manifest.json`: actual local logs and source SHA-256 hashes.

Times are in microseconds unless labeled otherwise; traces also include integer picosecond timestamps. Decimal GB/s, binary KiB/MiB. Resource utilization refers to the attention interval only. `demand_bottleneck` identifies the largest tile-processing resource-service demand, not a measured critical path. The analytical lower bound includes the global final-normalization barrier. The model is deterministic, so repeated identical inputs do not provide independent statistical samples.

## Findings (actual executed model outputs)

- Nominal 8K: attention 2531.328 -> 1057.940 us (58.206% reduction); modeled full layer 5181.056 -> 3707.668 us (28.438% reduction).
- Across all 20 distinct main configurations, attention reductions range from 14.14% to 67.85%; modeled layer reductions range from 3.03% to 36.60%. All are relative to the intentionally stage-barrier baseline, not an optimized production scheduler.
- At 8K, asynchronous no-prefetch latency is 1206.784 us; enabling prefetch reduces this further by 12.33%. Most of the nominal improvement versus the baseline already arises in the asynchronous no-prefetch variant; it is not solely a prefetch effect. The ablation isolates the effect of permitting earlier fetch, including downstream scheduling interactions.
- Nominal KV reads, code payload, logical MVPs, and logical conversion samples are identical between methods. Scheduling changes timing, not mandatory work.
- Memory/encoder service demands balance at nominal rates. Increasing only memory bandwidth above 32 GB/s produces diminishing returns because encoding becomes the largest service demand; increasing only encoding similarly shifts pressure to memory.

## Limitations and decisions

Refer to `STAGE7_README.md` for the underlying model contract. All effective rates are hypothetical. The warm-layer common term is analytical and not a detailed full-layer simulation. No inter-DCI communication, cold weight loads, physical conversion accuracy, energy, or actual hardware benchmarks. No separate physical DAC/ADC rate sweep: effective logical MVP time includes the conversion path. Prefill/batch extension remains deferred, as permitted by the conditional scope in the proposal; the model supports batch-1 decode and context lengths that are multiples of 128. A stronger production scheduler or exact solver has not been benchmarked. Nearness to a resource lower bound under a chosen configuration does not establish hardware validity or global optimality. Stage 9 will prepare final report figures from these results; Stage 10 will prepare the report.
