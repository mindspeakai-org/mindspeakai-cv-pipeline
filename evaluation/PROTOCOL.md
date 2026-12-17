# Evaluation protocol (written before any development result was seen)

Fixed on 2026-12-17, after the test split (`split.json`) was committed and before any candidate was
scored on the development data. Changes after that point are listed at the end, with their reason.

## Data

- **HMDB51** (CC BY 4.0), 14 classes, cached landmarks from the product's own transcode, extract and
  quality check. Activities: `brush_hair`, `drink`, `eat`, `smoke`. Background, trained on:
  `chew`, `talk`, `smile`, `laugh`, `wave`, `clap`. Unknown, never trained on: `pour`, `shoot_gun`,
  `punch`, `throw`.
- **DEV / TEST**: whole source videos; a fifth of each class's sources are TEST (`split.py`, seed 0).
  TEST is used once, at the end, for the configurations listed below.
- **Charades** (non-commercial licence; evaluation use only, never redistributed): 160 untrimmed home
  videos from its test split, used only as genuine continuous footage at the end. Its labels map
  approximately: drinking → `drink`, eating → `eat`, fixing hair → `brush_hair`. It has no smoking.

## Candidates (`configured.py`)

Each option is tried alone against the baseline on DEV:

| Area | Options |
|---|---|
| Calibration and rejection | `cutoffs=extended`, `cutoffs=per_class`, `novelty=class`, `aggregate=mean` |
| Handedness | `handed=canonical`, `handed=augment` |
| Joint angles | `angles` |
| Temporal structure | `temporal` |
| Pretrained skeleton model | `stgcn`, `stgcn_and_motion` (clips as recorded only) |

## Measures

- Clips (`benchmark.py`): macro F1 over the four activities on usable held-out clips, with
  background and unknown clips counted as negatives; recall; closed-set accuracy; background and
  unknown false-alarm rates. Also reported for all clips, usable or not.
- Streams (`streams.py`): activities found, false alarms per hour of other movement, wrong activity,
  latency, pieces per found activity (stability).
- Conditions: as recorded; mirrored (left-handed); 8 frames a second.
- Uncertainty: 95% bootstrap intervals resampling source videos; paired against the baseline.

## Selection rule (DEV only)

1. **Guards.** A candidate is rejected if, on DEV usable clips as recorded, its background or unknown
   false-alarm rate is more than 2 points above the baseline's, or its joined-stream false alarms per
   hour are more than 20% above the baseline's.
2. **Within each area**, the option with the highest DEV macro F1 is that area's candidate. For
   handedness the score is the mean macro F1 of the as-recorded and mirrored conditions, because a
   household may include left-handed people and HMDB51 has few. Options within 0.01 of each other
   count as tied, and the simpler one (fewer options switched on) wins.
3. An area's candidate **joins the combination** only if it beats the baseline's DEV score by more
   than 0.01 and passes the guards. Two calibration options may both join if both qualify.
4. ST-GCN++ is a comparison only: its licence (NTU RGB+D, non-commercial) and its PyTorch dependency
   keep it out of the product unless it is far ahead.

## Final test (run once)

Trained on all of DEV, tested on TEST clips, TEST joined streams and the Charades videos:

- the baseline
- each area's candidate alone (calibration, handedness, angles, temporal)
- the combination

Every result is reported, including any that are worse than the baseline.

## Changes after this was written

2026-12-18, after the DEV results were seen:

- **ST-GCN++ join.** 39 clips in which both shoulders are never seen at once stopped the ST-GCN++
  runs ("Windows don't line up"). They now give no windows, as they already did for every other
  method; a window the product keeps without an embedding is now an error rather than zeros. The
  other candidates' results are unaffected and were not rerun.
- **Comparisons added, which choose nothing.** The reference project's few-shot matcher on the same
  folds and ST-GCN++ embeddings (`t1_matcher.py`), the same matcher on the product's own features,
  and a learning curve of the baseline (`--train-limit 10` and `20`). Because they were added after
  DEV was seen, none of them is part of the final test above. Any that is pursued needs its own
  written candidate entry before TEST is used.
- **Evaluation corrections.** The selector now checks DEV metadata and rejects duplicate runs.
  ST-GCN++ cache validation checks the start and end of each window. Joined streams use the full
  source duration, including the final frame. Consecutive intervals share a boundary and the
  following interval owns an announcement starting there. Each announcement is counted once.
  The one-second recognition allowance, candidate list, selection margins and split are unchanged.
