# Brain: seizure onset in scalp EEG (Siena, record PN13-3)

A seizure is treated as an extreme event of the recording, not as a class to be learned. Nothing is trained on
seizures. The only inputs are the recording and its own first hour, which serves as the background.

```bash
python examples/brain_siena/fetch.py   # PN13-3.edf (577 MB) and the seizure list from PhysioNet, SHA-256 checked
python examples/brain_siena/run.py     # about 15 s; results/ holds result.json, check.json and five figures
```

**Data.** [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/) (PhysioNet, CC BY 4.0).
- Record PN13-3: 12 527 s at 512 Hz.
- 23 EEG channels, the ones kept by the cohort's channel check. The check used the background only: flat seconds,
  50 Hz share and sd ratio.
- One seizure, from 7553 s to 7704 s. Both times are read from `Seizures-list-PN13.txt` against the EDF start time.

**Units.** One point is one second of recording. Every window, block and run below is in points, and nothing
depends on the EDF sampling rate except the frames.

## The procedure, step by step

| Step | Tool | Parameters | Why |
|---|---|---|---|
| 1 signal | `signal.bandpass` | 1–45 Hz Butterworth (4th order) + 50 Hz notch (Q 30), zero phase, → 128 Hz; chunks of 300 s, pad 10 s | removes drift and mains, keeps the EEG bands |
| 1 whitening | `signal.ar_fit`, `signal.ar_innovations` | AR(8), fitted on the first 600 s | DFA must see the scaling of the innovations, not of the spectrum's slope |
| 1 band energy | `indicator.wavelet_energy` | DWT db2, 6 levels, 1-s frames, log10 energy; details 3, 4, 5 = 8–16, 4–8, 2–4 Hz | a seizure changes rhythm energy more than raw amplitude |
| 1 rhythm | `indicator.log_spectrum`, `indicator.rhythm_peak` | Hann, 1-s frames; peak of θ 4–7, α 8–12, β 13–30 Hz over the 1–45 Hz median; causal mean over 5 points | a rhythmic discharge raises one band's peak above the channel's own spectrum |
| 1 scaling | `indicator.dfa` | causal 4-point window, scales 4–128 samples; F (mean log fluctuation) and α | ictal activity changes fractal scaling |
| 1 synchrony | `indicator.kuramoto_order` | Morlet 11.3 Hz, 6 cycles; R(t) per hemisphere (odd numbers left, even right) | a seizure can be a synchronous rhythm without a large energy change |
| 2 background | `background.artifact_mask` | Mahalanobis (Ledoit–Wolf) on rhythm + DFA, > median + 3 MAD, ≤ 25 %, widened by 2 | artifacts must not set scales or thresholds |
| 3 scale | `scale.robust_z`, `scale.recent_past` | robust z on clean background points, one-sided; minus the median of 10-point block medians over the previous 300 points | sleep and vigilance drift more than many seizures change; a seizure is extreme against the recent past |
| 4 smooth, aggregate | `smooth.trailing_mean`, `aggregate.over_units` | means over 10 and 30 points; median over channels | short and slowly building seizures; an artifact on a few channels cannot trigger |
| 5 threshold | `threshold.gev_block` | GEV on maxima of clean background blocks, block = window, first 300 points excluded; γ = 0.99 split over 16 series (Šidák) | smoothed series are autocorrelated, so block maxima are the EVT unit; the whole path keeps γ |
| 6 events | `events.any_above`, `events.runs` | any series above its threshold, ≥ 10 points in a row, gap 10 | one point per second: 3 points would be shorter than most artifacts |
| 6 rescue | the same chain on R(t) (4 series), then `events.rescue` | kept only where the main path is silent (no overlap, ≥ 10 points away) | adds a synchrony event without merging two detectors |
| 7 calibration | `threshold.gev_block` at a γ grid | false events per hour on this record | does γ mean what it says? |
| 8 where | `where.latency`, `where.footprint`, `where.residual_z`, `where.agreement` | per channel: strongest family, 10-point mean; own GEV/POT thresholds; pre-event window −300 … −60 | which channels carry the event, beyond the common mode |
| 9 graph | `graph.scalp`, `where.cascade` | 10–20 neighbours (grid distance ≤ 1.8) | the recruitment order along the scalp |

`reference_storage=True` (the default in the example) rounds the intermediate features to the precision in which the
dissertation stored them: the log spectrum as float16, and the wavelet, DFA and synchrony features as float32. With
this setting the run reproduces the frozen result event for event. With full precision the features change in the
7th digit.

## Result (frozen in `expected.json`)

| | Value |
|---|---|
| Events in the record | 37 (identical to the dissertation's `siena_final.detect`) |
| Seizure | hit, **+9 points** after the annotated onset |
| False events after the background | 21 over 1.08 h (19.4 per hour; of them, 6 come from the rescue path) |

![when](results/when_seizure.png)

*Main path around the seizure: the largest ratio of the 16 series to their EVT thresholds. The event starts 9 s
after onset.*

**Calibration on this record.** False events per hour stay at 14–16 for every γ from 0.9 to 0.9999, while the nominal
bound falls a thousandfold. On this record the background excursions are not rare tail events of the fitted GEV:
they are as extreme, against the recent past, as the seizure. Across the 13-patient cohort, the false-alarm rate
falls from 11.3 to 7.5 per hour over the same γ range, and every seizure stays detected.

**"Where" on this record.** The earliest channels are left-hemisphere channels (C3, P3, O1, F7, T3, T5 …). Footprint and
residual z agree, ρ = 0.83. PN13's clinical focus is left temporal.

This is one record, so take it as an illustration only, not evidence. In the cohort:
- graph source ranking (`rank_sources`) on the background graph picked the side of the focus in 10 of 22 seizures;
- the first hemisphere by synchrony picked it in 8 of 20.

Both are at chance. Footprint and residual z agree (ρ > 0) in 29 of 35 seizures, median 0.37. That shows the "where"
answer is consistent; it does not show that it is correct.

## Cohort numbers (dissertation, not re-run here)

Siena, 13 patients, 38 seizures, 68.2 h before the seizures:

| Parameters | Seizures | False alarms / h | Median delay |
|---|---|---|---|
| Fixed parameters | 38/38 | 8.9 | +9 points |
| Chosen on the other 12 patients (held out) | 31/38 | 4.8 | — |

The fixed parameters were finalised on these seizures, so 38/38 is in-sample. To quote generalisation, use the
held-out result. The full cohort is about 24 GB. Run it with the dissertation repository
(`dissertation-calculations/src/siena_final.py`), which uses these same tools.
