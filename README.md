# WSN A1 — Final course project

Communication- and Conversion-Aware Dataflow Scheduling for Hybrid Photonic-Electronic LLM Inference

Mohammadmilad Sayyad | UNC Charlotte | Wireless Sensor Networks | Fall 2026

## Deliverables

- `report/WSN_A1_Final_Report.pdf`: ten-page English report (11-point, single-column; revised to match instructor requirements).
- `report/main.tex` and `report/figures/`: editable LaTeX source and five vector figures. Upload these to Overleaf and select pdfLaTeX; compile twice for references. No external fonts or shell escape are required.
- `presentation/WSN_A1_Presentation.pptx`: editable slide deck, with English speaker notes (10 presentation slides including title, plus a references slide).
- `presentation/WSN_A1_Presentation.pdf`: presentation preview.
- `simulation/`: complete Python simulator, raw CSVs, primary execution traces, five vector figures and PNG versions, unit tests, and reproduction instructions. Stage 7–9 readmes describe model choices.

## Reproduce the study

From `simulation/`, using Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-plots.txt
python -m unittest -v
python evaluate.py --output reproduced
python plots.py --results reproduced --output reproduced_figures
```

Use a fresh output directory so the archived results remain intact. Do not use Python's `-O` flag because additional experimental audits use assertions. No LLM checkpoints, GPU or optical simulator are needed.

## Final verification

Stage 10 re-executed all eight unit tests (all passed) and the full experimental evaluation. The five primary CSVs and 100 archived primary trace files were byte-for-byte identical to Stage 9. All 45 distinct schedules passed validation, totaling 165,114 task executions. The report was compiled with pdfLaTeX twice and rendered for visual inspection. The PowerPoint was converted to PDF and rendered for visual inspection. The numerical tests validate the abstract schedule and ideal-arithmetic attention recurrence, not actual hardware performance.

## Scope and scientific limits

The model uses the November 20 A1 snapshot with fixed worker assignments and single-token decode of one Llama 3 8B-style layer. Effective service rates are hypothetical. The non-attention time is a shared analytical term under warm static-weight assumptions. The baseline is a stage-barrier policy, not an optimized industrial scheduler. Prefill and larger batches were not implemented. Mandatory traffic and logical conversion counts are identical in the main comparison. No physical accuracy, power, energy, GPU advantage, or global optimality claim is made. The report cites the primary literature and a public configuration mirror; the detailed publisher hardware specifications were not independently calibrated.

The report and presentation are intended for the course project; review both against your instructor's submission and disclosure requirements before submission.
