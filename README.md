# Communication- and Conversion-Aware Dataflow Scheduling for Hybrid Photonic-Electronic LLM Inference

**Author:** Mohammadmilad Sayyad  
**Institution:** University of North Carolina at Charlotte  
**Course:** Wireless Sensor Networks  
**Semester:** Fall 2026

## Overview

This project investigates dataflow scheduling for A1, a proposed hybrid photonic-electronic architecture for large language model inference.

The study focuses on communication latency, optical-electronic conversion overhead, resource contention, and buffer management during single-token decoding of a Llama 3 8B model.

A Communication- and Conversion-Aware List Scheduling (CCALS) method is evaluated against a stage-barrier baseline using a resource-constrained discrete-event simulator.

## Methodology

The simulation considers:

- Four photonic tensor cores and two digital control subsystems.
- Shared external memory and weight-encoding resources.
- Grouped-query attention and tiled KV-cache processing.
- Dependency-aware task scheduling and double-buffered prefetching.
- Hardware resource contention and conversion-related service times.
- Context lengths ranging from 512 to 8,192 tokens.

## Main Results

The following results correspond to the nominal simulation configuration with an 8,192-token context.

| Metric | Baseline | CCALS | Reduction |
| --- | ---: | ---: | ---: |
| Attention latency | 2.531 ms | 1.058 ms | 58.21% |
| Estimated layer latency | 5.181 ms | 3.708 ms | 28.44% |

The latency reductions result from overlapping communication and computation and reducing resource idle time. Mandatory data traffic and logical conversion counts remain unchanged.

## Repository Structure

- [report/](report/) - Final report, LaTeX source, and figures.
- [simulation/](simulation/) - Python simulator and experimental framework.
- [simulation/results/](simulation/results/) - Experimental data and execution traces.
- [simulation/figures/](simulation/figures/) - Generated figures.
- [simulation/test_simulation.py](simulation/test_simulation.py) - Unit tests.

## Requirements

- Python 3.10 or later
- NumPy
- Matplotlib

No GPU, model checkpoints, or physical photonic hardware are required to run the simulation.

## Running the Experiments

From the repository root:

```bash
cd simulation

python -m pip install -r requirements.txt
python -m pip install -r requirements-plots.txt

python -m unittest -v
python evaluate.py --output reproduced
python plots.py --results reproduced --output reproduced_figures
```

The generated results and figures are stored in separate directories to preserve the original experimental data.

Do not run Python with the `-O` flag, since the experimental validation uses assertions.

## Validation

All eight unit tests and 45 simulated schedules passed validation. The experimental evaluation covers 20 distinct main configurations, including sensitivity analysis and additional prefetch experiments.

The implementation also includes numerical verification of the online softmax recurrence against a reference calculation.

## Scope and Limitations

The results are based on assumed hardware service rates and a fixed A1 architecture. The evaluation models single-token decoding for one transformer layer.

The reported improvements are relative to the selected stage-barrier baseline and do not represent measured hardware performance. Energy consumption, physical optical accuracy, prefill, and larger batch sizes are outside the scope of this study.

## Project Report

[Download the full project report (PDF)](report/WSN_A1_Final_Report.pdf)
