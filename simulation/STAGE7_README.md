# WSN A1 — Stage 7 implementation

**Communication- and Conversion-Aware Dataflow Scheduling for Hybrid Photonic-Electronic LLM Inference**  
Mohammadmilad Sayyad — UNC Charlotte — Wireless Sensor Networks, Fall 2026

## Purpose

A deterministic, non-preemptive discrete-event timing model for single-token decode of one Llama 3 8B-style Transformer layer, with the fixed, Lightmatter-inspired A1 mapping in the November 20 presentation. Both policies execute the same task graph, with identical GQA reuse and hardware capacity. The stage-barrier baseline allows parallel execution on distinct resources within a stage. CCALS dispatches ready tasks to free resources and permits two-slot KV prefetch and overlap. The proposed heuristic is not a global optimization solver.

This is a course-project model, not a hardware benchmark or a functional LLM inference implementation. The main comparison is against an explicitly synchronized baseline, not an optimized production scheduler or GPU.

## Reproduce (Python 3.10+)

Extract the ZIP, open a terminal in the directory containing `experiments.py`, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiments.py --context 8192 --output results/reproduced
```

The simulator itself uses only the Python standard library; NumPy is used for the ideal-arithmetic online Softmax reference test. Tested here on Python 3.13.5 and NumPy 2.3.5. No GPU or proprietary simulator is required.

Example alternate configuration:

```bash
python experiments.py --context 2048 --memory-gbs 64 --encoding-gbs 16 --output results/example
python experiments.py --context 8192 --slots 1 --output results/one_slot
```

Use `python experiments.py --help` for all options. Context must be a positive multiple of 128, no more than 8192. Batch size is fixed at one; prefill is not implemented. One-slot mode is available as a restricted-capacity ablation, not the primary comparison.

## Files

- `config.py`: workload, hypothetical rates, durations, counts, baseline equation and resource lower bound.
- `workload.py`: task DAG with fixed KV-group mapping and dependency edges for buffer reservations, weight residency, and online Softmax.
- `scheduler.py`: synchronized baseline and CCALS event queue with deterministic priority rules.
- `validation.py`: interval, operation mix, resource, buffer, weight residency, scratch space, dependency, normalization, analytical checks and numerical attention reference.
- `experiments.py`: run a paired scenario, validate it and export metrics and traces. It is an importable API for Stage 8 sweeps.
- `test_simulation.py`: eight unittest cases, including multiple smoke configurations, deterministic replay, negative validation cases and numerical equivalence.
- `results/nominal/summary.csv`: paired initial results, including counts and utilization.
- `results/nominal/trace_baseline.csv` and `trace_ccals.csv`: task-level intervals and predecessor IDs.
- `results/nominal/resource_detail.csv`: resource busy/idle times and utilization.
- `results/nominal/config.json`: input parameters for the run.
- `results/test_log.txt`, `nominal_run.txt`, `numerical_check.txt`: actual local execution logs.

## Model contract and limitations

- Two DCIs and four logical 128 x 128 PTC workers, two KV groups per worker; each group has four query heads. Group-major processing order is fixed. These are A1 modeling choices, not a claim of a measured A1 device.
- 128-position BF16 KV tiles: 64 KiB per K/V pair; two staging slots per worker (512 KiB total). Slots are reserved from fetch start to update completion; per-worker scratch reservations run from encoding start through programming completion.
- One shared external memory channel; one encoder and one NCE per DCI; one exclusive PTC resource per worker (programming and MVP cannot overlap on that PTC). Independence across different logical resources is an assumption; inter-DCI transport and extra port conflicts are omitted.
- Nominal effective rates are **assumed**, not measured: 32 GB/s shared external memory; 16 GB/s encoder per DCI; 0.5 us tile programming including transfer and settling; 40 ns per logical MVP including DAC/PTC/ADC service; 1 Gupdates/s per NCE. No double-counting of DAC/ADC time. Decimal GB/s; binary KiB/MiB.
- Times are rounded to nearest picosecond per task (minimum 1 ps). The nominal and intended sensitivity rates are exact at this resolution. The common analytical term is computed in floating-point microseconds.
- `PVW` means PROGRAM_V, distinct from `V` (PV product). Digital updates are abstract effective work units, not actual NCE instructions or physical FLOPs.
- Final normalization is a global barrier with two concurrent DCI tasks. No task-level modeling of the other layer operations; their common latency is a balanced, serialized analytical estimate under a warm-layer assumption (pre-encoded static weights already local). KV append is included in that term. No cold weight loads, additional metadata/scaling, explicit inter-DCI traffic, or independent synchronization cost modeled.
- The attention counts represent logical MVPs, logical conversion samples and raw packed 7-bit code payload, not measured physical conversion events or full ABFP traffic. Mandatory work and traffic remain identical between the two main methods.
- Resource utilization and idle time are measured over the attention makespan only; the PTC busy time includes programming and effective MVP service. Buffer occupancy includes slots reserved during transfer. `prefetched_pairs` counts non-first tiles per worker whose fetch starts before the previous tile's update completes.
- Numerical test uses float64 dense and online attention on synthetic data, not actual optical precision or end-to-end inference accuracy. Assumed digital-work service is not calibrated to measured hardware.
- Baseline stage barriers are intentionally the reference policy specified in Stages 5–6. Improvement relative to it does not establish improvement over optimized asynchronous implementations. No claims of global optimality.

## Stage 7 status

Nominal 8K run and software checks completed. Full context/bandwidth/converter/programming/digital-rate sensitivity sweeps and final report plots are Stage 8–9 work. The optional prefill/batch extension is deferred because it requires a different workload/task model. Results are model estimates only.
