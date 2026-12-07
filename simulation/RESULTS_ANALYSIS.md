# Results and Discussion — WSN A1

## Experimental validity

The experiments evaluated 20 distinct hardware/workload configurations under a fixed two-DCI, four-PTC architecture. The 25 comparison rows include the same nominal case in six sweep families. The 40 distinct primary schedules and five no-prefetch schedules passed the implemented checks. All eight unit tests passed again at Stage 9; re-execution reproduced the five main CSV files and all archived main-case trace files byte for byte. The 165,114 task executions refer to the 45 distinct evaluated schedules, excluding repeated runs and unit tests. The ideal-arithmetic online Softmax check across ten seeds had a maximum absolute error of 4.58e-16. This does not validate finite-precision photonic hardware.

## A. Latency versus context length (Fig. 1)

At an 8,192-token context, the nominal stage-barrier baseline required 2.531328 ms for attention, compared with 1.057940 ms for CCALS. The resulting reduction was 58.206%, or a 2.393x speedup. With the identical 2.649728 ms analytical term for the remaining layer operations, the estimated full-layer latency decreased from 5.181056 to 3.707668 ms (28.438%, or 1.397x). The attention reduction rose from 53.22% at 512 tokens to 58.21% at 8,192 tokens, whereas the corresponding layer reduction rose from 3.03% to 28.44%. The smaller layer-level improvement at short contexts is explained by the relatively large shared non-attention cost. The resource-based attention lower bound at 8K is 1.050624 ms; the CCALS schedule is 7.316 us, or 0.696%, above this bound. This proximity holds under the assumed service rates and does not prove global optimality.

## B. Communication bottlenecks (Fig. 2)

At 8K, increasing memory bandwidth from 16 to 32 GB/s reduces CCALS attention latency from 2.105468 to 1.057940 ms. Further increasing bandwidth to 128 GB/s produces only a 0.44% additional reduction (1.053332 ms), because runtime encoding becomes the largest modeled resource-service demand. Similarly, increasing the encoding rate from 4 to 16 GB/s per DCI reduces CCALS latency from 4.203668 to 1.057940 ms, while increasing to 64 GB/s gives 1.053320 ms. The nominal memory and combined encoder service demands are both 1.048576 ms, explaining why overlap is particularly effective in this case. These observations are conditional on the assumed rates and exclusive resource model.

## C. Resource behavior (Fig. 3)

At 8K, memory and average encoder utilization increase from 41.42% to 99.11%; average PTC utilization (programming plus logical MVP service) rises from 6.67% to 15.97%, and average NCE utilization rises from 10.48% to 25.07%. Memory idle time decreases from 1.482752 to 0.009364 ms during the attention interval. Busy service time is unchanged for each resource; the percentage increase reflects a shorter makespan, not more work. PTC utilization remains relatively low because memory and encoding dominate the nominal resource demands. Peak KV staging occupancy rises from four to five 64 KiB slots (256 to 320 KiB), below the allocated eight slots (512 KiB), and no worker uses more than two slots. In CCALS, 508 fetches start before the previous tile finishes on the same worker; this count does not imply all these fetches completed before they were needed.

## D. Ablation (Fig. 4)

The asynchronous scheduler without prefetch retains the two physical buffer slots but adds a dependency that prevents a new fetch before the previous tile update. At 8K, it requires 1.206784 ms, a 52.33% reduction relative to the baseline. Enabling prefetch reduces this to 1.057940 ms (12.33% additional reduction relative to the no-prefetch variant). Thus, most of the nominal improvement already occurs when the stage barriers are removed and independent tasks are allowed to overlap. Prefetch makes an additional contribution, including interactions with subsequent scheduling decisions. The percentages have different denominators and are not additive.

## E. Communication workload (Fig. 5)

At 8K both primary methods read 32 MiB of external KV data, encode 32 MiB of BF16 inputs, perform 1,024 dynamic tile-programming events, transmit 14 MiB of raw packed seven-bit weight codes internally, and execute 4,096 logical MVPs. Both require 524,288 logical activation-input DAC samples and 524,288 logical ADC output samples. The identical workloads demonstrate that the primary result is due to scheduling and reduced waiting, not fewer mandatory conversions or transfers. The KV append is 4 KiB and belongs to the common layer term. Raw packed code payload excludes scaling metadata and is not external memory traffic. Logical sample counts need not equal physical converter events.

## F. Other sensitivity tests

| Sweep | Values | Attention reduction (%) | Estimated layer reduction (%) |
|---|---|---|---|
| Tile programming time (us) | 0.1 / 0.5 / 2 | 56.46 / 58.21 / 63.66 | 36.60 / 28.44 / 17.58 |
| Logical MVP time (ns) | 10 / 40 / 100 | 57.70 / 58.21 / 59.19 | 28.57 / 28.44 / 28.20 |
| Digital rate (Gupdates/s per DCI) | 0.25 / 1 / 4 | 67.85 / 58.21 / 54.72 | 26.45 / 28.44 / 29.39 |

The MVP sweep combines DAC, photonic compute and ADC into one effective service time. The small changes in CCALS latency across this sweep indicate that these services are not limiting in the nominal memory/encoding configuration. A separate physical converter rate sweep was not conducted. Slower digital processing can become the largest modeled service demand. Increased static programming time raises the common layer term, which can lower the percentage improvement at layer level even when attention percentage improvement increases.

| Combined scenario | Baseline attention (ms) | CCALS attention (ms) | Attention reduction (%) | Layer reduction (%) |
|---|---:|---:|---:|---:|
| Memory-limited | 2.793472 | 2.101896 | 24.76 | 12.71 |
| Encoding-limited | 4.890624 | 4.199060 | 14.14 | 9.17 |
| PTC-limited | 1.403904 | 0.648080 | 53.84 | 8.18 |
| Digital-limited | 1.754112 | 1.063572 | 39.37 | 9.92 |

Across all 20 distinct cases, CCALS reduces attention latency by 14.14–67.85% and the estimated layer latency by 3.03–36.60% relative to the chosen baseline. The ranges describe tested configurations only, not confidence intervals or population estimates. The simulator is deterministic, and repeated runs verify reproducibility rather than sampling variation.

## G. Limitations

The results are conditional on hypothetical effective service rates, a warm single-layer static-weight scenario, fixed worker assignment, independent modeled resources, and finite KV staging. Other port contention, inter-DCI transfers, cold weight loading, ABFP metadata and physical precision effects are not modeled. The full layer is an analytical common term plus simulated attention; neither an entire 32-layer model nor hardware inference was benchmarked. The stage-barrier baseline is intentionally simple, and no optimized production scheduler or exact solver was evaluated. No prefill or batch>1 evaluation is included; these were conditional extensions in the proposal. The analysis does not establish general hardware speedup, algorithmic novelty, or energy savings.

## Report figure captions

1. **Context sensitivity.** Simulated attention makespan and estimated full-layer latency for five context lengths at nominal assumed rates. The attention lower bound includes final normalization. The full-layer estimate adds a common analytical latency term to each attention schedule.
2. **Bandwidth sensitivity.** Attention latency at 8K when varying (a) external memory bandwidth and (b) runtime encoding throughput per DCI independently. All other rates are held at nominal values.
3. **Resource behavior.** Idle time and utilization per resource instance during the attention makespan at nominal 8K. Replicated resource pools are averaged; PTC service includes programming and logical MVP operations.
4. **Prefetch ablation.** Attention latency of the stage-barrier baseline, asynchronous CCALS without prefetch, and full CCALS, with identical hardware resources and workload. The no-prefetch variant retains the two allocated slots per worker.
5. **Mandatory communication and conversion counts.** External KV-read payload, internal raw packed dynamic weight-code payload, and logical samples per conversion direction. Both primary schedules have identical counts at each context; each quantity is plotted only once. Metadata, static projection traffic and KV append are excluded from the plotted attention payloads.
