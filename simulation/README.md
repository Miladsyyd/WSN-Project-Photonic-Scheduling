# WSN A1 — Stage 9: results analysis and visualization

**Communication- and Conversion-Aware Dataflow Scheduling for Hybrid Photonic-Electronic LLM Inference**  
Mohammadmilad Sayyad — UNC Charlotte — Wireless Sensor Networks, Fall 2026

This package retains the validated Stage 8 source, all 20 main case traces, and raw results. It adds reproducible plotting code, five vector PDF figures (plus 300 dpi PNG copies), the figure source tables, and the report-ready results discussion in `RESULTS_ANALYSIS.md`. No scheduling logic or experimental rates have been changed.

## Reproduction

From this directory, using Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-plots.txt
python -m unittest -v
python evaluate.py --output reproduced
python plots.py --results reproduced --output reproduced_figures
```

To regenerate plots directly from the shipped dataset: `python plots.py`. Avoid `python -O` because the audit uses assertions. No GPU is needed. See `STAGE7_README.md` and `STAGE8_README.md` for the simulator contract and experimental design.

## Outputs

- `figures/fig01_context_latency.pdf`: attention makespan and estimated full-layer latency versus context.
- `figures/fig02_bandwidth_sensitivity.pdf`: separate memory and runtime encoding bandwidth sweeps.
- `figures/fig03_resource_behavior.pdf`: per-resource idle time and utilization at nominal 8K.
- `figures/fig04_prefetch_ablation.pdf`: comparison of baseline, asynchronous no-prefetch and CCALS.
- `figures/fig05_communication_counts.pdf`: identical mandatory payload and logical conversion samples for both methods.
- `RESULTS_ANALYSIS.md`: English results discussion, figure captions and limits.
- `results/stage9_audit.txt`: source and result reproducibility checks.

Use the vector PDFs with `\includegraphics` in LaTeX. Figures use binary KiB/MiB, decimal GB/s, and milliseconds; resource statistics are attention-only. Context and bandwidth axes are log base 2. Every plotted data point comes from the shipped CSV files or per-resource trace summaries. No smoothing or extrapolation is applied. The line connecting points is a visual guide.

## Scope

Batch-1 decode of one Llama 3 8B-style layer, fixed A1, assumed effective rates, warm static weights. The non-attention common term is analytical; no physical device timing or accuracy is validated. Results are relative to a stage-barrier baseline, not an optimized production scheduler. See the analysis for the distinction between latency reduction and reduced data traffic.
