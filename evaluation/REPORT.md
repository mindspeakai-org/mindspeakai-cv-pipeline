# Activity recognition benchmark: development results

18 December 2026. Recognition scores use DEV only. TEST and Charades remain reserved for final scoring
(see [Remaining experiments](#15-remaining-experiments)). Every number here comes from the files and
commands under [Reproduction](#14-reproduction). Intervals are 95% bootstrap intervals that
resample whole source videos.

## 1. Executive summary

- **The product recognises few activities on public video.** On usable DEV clips of strangers it
  names 6.1% of activity clips correctly [1.7, 11.5], with macro F1 0.095 [0.024, 0.172], while
  keeping false alarms low: 4.1% of background and 5.6% of unknown clips. In joined streams it
  finds 62 of 356 activities and raises 161.5 false alarms per hour of other movement.
- **Keep the baseline.** On usable clips as recorded, the prespecified options show no clear
  macro F1 or recall gain. Mirrored clips benefit from augmentation (+0.031 macro F1,
  95% interval [0.003, 0.070]). The protocol's rule puts
  one option forward, `handed=augment`. It clears the 0.01 margin by 0.003, loses 9.6 points of
  closed-set accuracy on clips as recorded [3.0, 17.2] and 0.042 macro F1 at 8 frames a second.
  The final test decides on `handed=augment`.
- **The movement representation deserves investigation.** Without any rejection
  the classifier names only 36% of activity clips right. Rejection discards 34 of those 41 right
  answers, because activity and background scores barely separate (AUROC 0.63). Eating is almost
  never recognised (1 of 25).
- **A pretrained skeleton embedding read as a whole clip does better.** The reference project's
  nearest-demonstration matcher on ST-GCN++ embeddings, calibrated its own way, gets 47% closed-set
  (+11.4 [1.6, 21.4]) and 13.2% recall (+7.0 [0.9, 14.1]) at similar false alarms. The same matcher
  on the product's own features does worse than the baseline. The pretrained model's
  weights are non-commercial (NTU RGB+D), so it is a direction, not a drop-in.
- **Landmarks fail on most public clips.** Only 32% of DEV activity clips pass the quality check.
  The failing clips are where background false alarms come from: 35% of unusable background clips
  are announced as an activity, against 4% of usable ones.

## 2. Existing architecture

MediaPipe Pose (33 points) and Hands (21 points each) give landmarks at 30 fps
(`cvpipeline.extract`), and `cvpipeline.quality` decides whether a take is usable. `features.py`
resamples to 15 Hz and describes each 2-second window, every 0.5 s, relative to the shoulders: where
the wrists, elbows and nose are, how far and fast they move, and their rhythm. `classifier.py`
trains a small forest. It says "unsure" for low confidence (one cutoff, chosen so that held-out
background clips give at most 5% false alarms), for movement unlike any training window, and, for a
clip, when most windows don't agree. `live.py` announces an activity only when about a second of
decisions agree.

The evaluation harness (`evaluation/`) trains exactly that model (`configured.py` with every option
at its default is tested to be identical to `cvpipeline.activity.train`). Each candidate option
changes one thing.

## 3. Evaluation methodology

- **Splits.** HMDB51 clips cut from one source video share people and scenery, so splits are by
  source video. A fifth of each class's sources are TEST (`split.json`, frozen before any result).
  DEV is cross-validated in 5 folds of whole sources.
- **Training** is the product's: usable clips only, of the 4 activities and 6 background classes,
  with the cutoff chosen on the training folds' own held-out sources. Unknown classes are never
  trained on.
- **Clip measures** (`benchmark.py`): per-class precision, recall and F1, and macro F1 over the 4
  activities. Background and unknown clips count as negatives. Also closed-set accuracy (the most
  voted label with no rejection), background and unknown false-alarm rates, and AUROC. Reported
  for usable clips (the protocol's measure) and for all clips. Pooled recall counts correct
  activity predictions over all target examples. Macro metrics weight each target class equally.
  Closed-set accuracy uses target clips with windows. AUROC ranks clips with windows by activity
  score against background and by activity score times familiarity against unknowns.
- **Conditions**: as recorded; mirrored (left-handed); 8 frames a second.
- **Joined streams** (`streams.py`): held-out clips, usable or not, played back to back through the
  product's `LiveRecognizer`, in streams of about 5 minutes. Measures: activities found, false
  alarms per hour of other movement, wrong activity, latency, and pieces per found activity. Cuts
  between clips make these a stress test. Each segment includes its final frame and ends at the
  next frame boundary. A matching announcement can start up to one second late. Each announcement
  counts once, even if it spans several labels. The false-alarm denominator includes only time
  outside the target activities.
- **Selection** follows `PROTOCOL.md`, written before any DEV result, and is computed by
  `report.py select`. Guards: no more than 2 points more background or unknown false alarms, and no
  more than 20% more stream false alarms. A candidate needs to win by more than 0.01 macro F1.

## 4. Datasets

| Dataset | Here | Videos | Labels | People | Conditions | Annotation | Licence | Use |
|---|---|---|---|---|---|---|---|---|
| HMDB51, 14 classes | landmarks cached | 1,614 clips (1,241 DEV) | 4 activities, 6 background, 4 unknown | many, one source video each | film and web video, any angle, often low quality | class per clip, file name tags view, body, camera and quality | CC BY 4.0 | train and evaluate (DEV), final test (TEST) |
| Charades, test split | 160 videos, 11 with landmarks | 160 | drink, eat, fix hair (approximate) | 160+ | real homes, about 30 s, untrimmed | action spans (CSV) | non-commercial, no redistribution | final test only, never trained on |
| t1: GMDCSA24 | t1 only | 160 | walk, sit down, stand up, lie down, fall, other | 4 | home, 640×480 | CSV and OmniFall spans | videos MIT, OmniFall labels CC BY-NC-SA 4.0 | not compatible (fall and posture actions) |
| t1: CAUCAFall | t1 only | 100 | falls, walk, hop, pick up, sit, kneel | 10 | one home, 20 fps | OmniFall CSV | CC BY 4.0 | not compatible |
| t1: MCFD | t1 only | 24 | falls, sit, lie, walk | 1, 8 cameras | | OmniFall | research use, no licence stated | not compatible |
| t1: Charades subset | t1 only | 54 | eating, drinking (labelled in t1's meal check) | many | real homes | t1 labels | as Charades | overlaps the Charades test set above, so kept for the final test only |
| t1: own and stock clips | t1 only | about 14 own, 6-21 stock per check | posture, tracking, pets | few | phone, 25 fps | per-check labels | own: none stated; stock: Mixkit, Pexels | not compatible (no target activities) |
| NTU RGB+D 60/120 | not downloaded | | includes drink, eat, brush hair, brush teeth | 40/106 | lab, 3 views | skeletons | non-commercial | ST-GCN++ weights were trained on it |

None of t1's labelled sets has brushing hair, smoking or eating as a labelled action except
Charades, which is held back for the final test. So the comparison with t1 below runs **t1's
method on HMDB51**, which needs no t1 data: t1's recognizer and ST-GCN++ encoder are the reference,
and the embeddings come from `stgcn_embed.py`.

Landmark coverage over all 1,614 clips (`results/coverage.json`):

| View | Clips | Usable | Pose seen | Hands seen |
|---|---|---|---|---|
| front | 1,108 | 35% | 90% | 34% |
| right | 234 | 30% | 80% | 32% |
| left | 152 | 26% | 79% | 22% |
| back | 120 | 11% | 72% | 11% |

Head-only framings are usable 14% of the time, upper body 44% and full body 42%.

## 5. Experimental configurations

| Area | Option | What it changes |
|---|---|---|
| | `baseline` | the product |
| Calibration | `cutoffs=extended` | allows cutoffs up to 0.95 |
| | `cutoffs=per_class` | one cutoff per activity, same false-alarm budget |
| | `novelty=class` | unfamiliar compared with the named activity's own clips |
| | `aggregate=mean` | clip decided from mean probabilities instead of a vote |
| Handedness | `handed=canonical` | the busier hand is always called the right |
| | `handed=augment` | also trains on the mirror image of every window |
| Angles | `angles` | adds elbow bend, upper-arm lift and head tilt |
| Temporal | `temporal` | adds where wrists, forearms and head are in each quarter of the window |
| Pretrained (comparison only) | `stgcn`, `stgcn_and_motion` | ST-GCN++ NTU60 embeddings of each window, alone or with the product's features |
| Added after DEV was seen (comparison only) | `t1_matcher`, `t1_matcher_calibrated`, `motion_matcher_calibrated` | t1's nearest-demonstration matcher, see section 9 |

## 6. Baseline performance

DEV, as recorded, usable clips: 114 activity, 148 background and 143 unknown clips from 187 source
videos. Accuracy counts every clip, so it is mostly negatives correctly rejected.

| Measure | Usable clips | All clips |
|---|---|---|
| Accuracy | 70.1% | 60.4% |
| Macro precision | 25.8% | 17.6% |
| Pooled activity recall | 6.1% [1.7, 11.5] | 7.0% |
| Macro recall | 6.0% | 7.5% |
| Macro F1 | 0.095 [0.024, 0.172] | 0.077 |
| Closed-set accuracy | 36.0% [27.4, 45.8] | 36.4% |
| Activity clips rejected | 88% | 88% |
| Background false alarms | 4.1% (6/148) | 26.8% (144/538) |
| Unknown false alarms | 5.6% (8/143) | 4.6% (16/347) |
| AUROC activity vs background / unknown | 0.634 / 0.610 | 0.398 / 0.642 |

| Activity | Clips | Precision | Recall | F1 |
|---|---|---|---|---|
| brush_hair | 31 | 23.1% | 9.7% | 0.136 |
| drink | 31 | 20.0% | 3.2% | 0.056 |
| eat | 25 | 0.0% | 0.0% | 0.000 |
| smoke | 27 | 60.0% | 11.1% | 0.188 |

Confusion matrix (usable clips, what was reported):

| Actual \ said | brush_hair | drink | eat | smoke | none |
|---|---|---|---|---|---|
| brush_hair | 3 | 0 | 0 | 0 | 28 |
| drink | 1 | 1 | 0 | 1 | 28 |
| eat | 0 | 1 | 0 | 1 | 23 |
| smoke | 1 | 2 | 0 | 3 | 21 |
| background | 2 | 1 | 3 | 0 | 142 |
| unknown | 6 | 0 | 2 | 0 | 135 |

## 7. Candidate comparison

DEV, usable clips. "Score" is macro F1 as recorded, except for handedness (the mean of as recorded
and mirrored, as the protocol says). From `report.py select`, with repeated baseline rows removed.

| Area | Option | Score | vs baseline | Background alarms | Unknown alarms | Stream alarms / h | Guards | Outcome |
|---|---|---|---|---|---|---|---|---|
| calibration | baseline | 0.095 | – | 4.1% | 5.6% | 161.5 | – | – |
| calibration | cutoffs=extended | 0.095 | +0.000 | 4.1% | 5.6% | 161.5 | pass | |
| calibration | cutoffs=per_class | 0.072 | -0.023 | 5.4% | 7.7% | 120.6 | fail: unknown | |
| calibration | novelty=class | 0.095 | +0.000 | 4.1% | 5.6% | 161.5 | pass | |
| calibration | aggregate=mean | 0.094 | -0.001 | 4.1% | 5.6% | 161.5 | pass | |
| calibration | | | | | | | | cutoffs=extended: within 0.01 of the baseline, not joining |
| handedness | baseline | 0.078 | – | 4.1% | 5.6% | 161.5 | – | – |
| handedness | handed=canonical | 0.059 | -0.019 | 4.1% | 2.1% | 136.3 | pass | |
| handedness | handed=augment | 0.091 | +0.013 | 3.4% | 5.6% | 162.5 | pass | **joins the combination** |
| angles | angles | 0.119 | +0.024 | 6.1% | 4.2% | 153.1 | fail: background | |
| temporal | temporal | 0.125 | +0.030 | 6.1% | 6.3% | 170.9 | fail: background | |
| pretrained | stgcn | 0.123 | +0.028 | 4.7% | 7.7% | clips only | fail: unknown | comparison only |
| pretrained | stgcn_and_motion | 0.075 | -0.020 | 2.7% | 4.9% | clips only | pass | comparison only |

**Combination chosen by the rule: `handed=augment` alone.**

The cutoffs learnt on DEV never exceed 0.45, so `cutoffs=extended` changes nothing.
`novelty=class` and `aggregate=mean` change at most a few clips. Angles and temporal fail the
background guard by 3 clips of 148 (2.03 points against a 2-point limit).

All conditions, usable clips (macro F1 / closed-set accuracy):

| Option | As recorded | Mirrored | 8 fps |
|---|---|---|---|
| baseline | 0.095 / 36.0% | 0.061 / 26.3% | 0.101 / 27.4% |
| cutoffs=extended | 0.095 / 36.0% | 0.061 / 26.3% | 0.101 / 27.4% |
| cutoffs=per_class | 0.072 / 36.0% | 0.028 / 26.3% | 0.084 / 27.4% |
| novelty=class | 0.095 / 36.0% | 0.061 / 26.3% | 0.101 / 27.4% |
| aggregate=mean | 0.094 / 36.0% | 0.059 / 26.3% | 0.101 / 27.4% |
| handed=canonical | 0.059 / 29.8% | 0.059 / 29.8% | 0.030 / 22.1% |
| handed=augment | 0.090 / 26.3% | 0.091 / 23.7% | 0.059 / 22.1% |
| angles | 0.119 / 37.7% | 0.059 / 25.4% | 0.094 / 32.7% |
| temporal | 0.125 / 36.8% | 0.061 / 26.3% | 0.072 / 32.7% |

Differences from the baseline with intervals (usable clips, as recorded unless stated):

| Option | Macro F1 | Recall (points) | Closed-set (points) | Background alarms (points) |
|---|---|---|---|---|
| angles | +0.024 [-0.005, 0.070] | +1.8 [0.0, 4.7] | +1.8 [-3.7, 7.4] | +2.0 [0.0, 4.5] |
| temporal | +0.030 [-0.007, 0.081] | +2.6 [0.0, 6.2] | +0.9 [-4.0, 5.4] | +2.0 [-2.8, 7.0] |
| handed=augment | -0.005 [-0.042, 0.039] | 0.0 [-2.4, 2.8] | -9.6 [-17.2, -3.0] | -0.7 [-5.7, 3.0] |
| handed=augment, mirrored | +0.031 [0.003, 0.070] | +1.8 [0.0, 4.8] | -2.6 [-10.3, 4.7] | -3.4 [-8.2, 0.0] |
| handed=augment, 8 fps | -0.042 [-0.084, 0.000] | -2.6 [-5.8, 0.0] | -5.3 [-14.7, 3.7] | -0.7 [-3.6, 2.3] |
| stgcn | +0.028 [-0.049, 0.106] | +4.4 [-2.1, 11.5] | -2.6 [-12.9, 8.0] | +0.7 [-5.5, 6.2] |

## 8. Continuous-stream results

The DEV replay covers all 1,241 clips and lasts 1.410 hours, including 356 target activity
segments and 0.954 hours of other movement. The baseline raised 154 false alarms. The rates below
use the unrounded duration of other movement. Intervals come from `report.py streams`.

| Option | Activities found | False alarms / hour | Wrong activity | Median latency | Pieces per found | Decision |
|---|---|---|---|---|---|---|
| baseline | 17.4% [12.5, 23.6] (62/356) | 161.5 [130.2, 192.8] | 53 | 3.03 s | 1.11 | 48 ms |
| cutoffs=extended | 17.4% (62/356) | 161.5 | 53 | 3.03 s | 1.11 | 25 ms |
| cutoffs=per_class | 15.7% [11.0, 21.1] (56/356) | 120.6 [93.4, 148.5] | 46 | 2.67 s | 1.12 | 48 ms |
| novelty=class | 17.4% (62/356) | 161.5 | 52 | 3.03 s | 1.11 | 24 ms |
| aggregate=mean | 17.4% (62/356) | 161.5 | 53 | 3.03 s | 1.11 | 25 ms |
| handed=canonical | 13.5% (48/356) | 136.3 | 45 | 2.97 s | 1.15 | 48 ms |
| handed=augment | 17.1% (61/356) | 162.5 | 59 | 2.87 s | 1.13 | 47 ms |
| angles | 19.4% (69/356) | 153.1 | 54 | 2.93 s | 1.17 | 49 ms |
| temporal | 17.4% (62/356) | 170.9 | 59 | 3.03 s | 1.10 | 48 ms |

The baseline missed 294 activity segments (83%). Decision times were measured with other
runs in parallel. Section 10 has timings on an idle machine. `aggregate=mean` only changes how a whole
clip is decided, so its stream is the baseline's.

Other movement includes HMDB51's chewing, talking, laughing, waving and clapping, often with
hands close to the face or poor visibility. Hard cuts also make this a difficult setting.
The reserved Charades evaluation will measure performance on continuous home recordings.

## 9. Comparison with t1 on identical footage

t1 recognises an action by the mean cosine distance from its ST-GCN++ embedding to the 3 nearest
taught demonstrations. It accepts under a threshold, with a 1.15 margin over the next action, and
teaches the target actions only. `t1_matcher.py` applies that rule to the same DEV folds, usable
training clips and ST-GCN++ embeddings, reading each clip once as the mean of its windows. t1's
energy gate is left out (no counterpart here), and t1 cuts streams into movements rather than
fixed windows, so this is t1's decision rule on MindSpeak's windows, not t1 end to end.

DEV, as recorded, usable clips:

| Method | Macro F1 | Recall | Closed-set | Background alarms | Unknown alarms |
|---|---|---|---|---|---|
| baseline (product) | 0.095 | 6.1% | 36.0% | 4.1% | 5.6% |
| stgcn (embeddings, product classifier) | 0.123 | 10.5% | 33.3% | 4.7% | 7.7% |
| t1_matcher, threshold as shipped (0.138) | 0.215 | 33.3% | 47.4% | 40.5% | 40.6% |
| **t1_matcher_calibrated** (0.07–0.08) | **0.162** | **13.2%** | **47.4%** | 5.4% | 6.3% |
| motion_matcher_calibrated (product features) | 0.015 | 0.9% | 31.6% | 2.0% | 0.0% |

Against the baseline, `t1_matcher_calibrated` gains +0.067 macro F1 [-0.010, 0.143], +7.0 points
recall [0.9, 14.1] and +11.4 points closed-set [1.6, 21.4]. Its threshold is chosen per fold the
way t1 chooses it: on training sources left out in turn, the most activities right while accepting
at most 5% of other movement. On all clips it raises 4.3% background and 2.6% unknown false alarms,
against the baseline's 26.8% and 4.6%. t1's shipped threshold accepts 40% of everything else. t1's
own README reports 33–38% of other movement accepted on people its threshold was not tuned on.

The same matcher on the product's own features is worse than the baseline. The same embeddings
through the product's classifier gain little. So the gain needs both the pretrained embedding and
reading the clip as a whole. t1 found the same on its own data: on GMDCSA24, hand-crafted motion
features gave open-set macro F1 0.111 against 0.581 for ST-GCN++ (t1
`checks/stage13_actions/README.md`).

These comparisons were added after DEV was seen and choose nothing. The ST-GCN++ weights were
trained on NTU RGB+D, which is licensed for non-commercial research only.

## 10. Computational performance

Intel Core i5-1335U (12 threads) under WSL2, 5 GB of memory visible, Python 3.12, CPU only.
`results/cost.json` (`cost.py`, idle machine) and `cvdevice benchmark` on a 35-second usable front
view clip with a person in every frame:

| Measure | Value |
|---|---|
| Full device path: landmarks, faces, activity, per frame | 128.5 ms average, 185.1 ms slowest 5% |
| Full device path, frames a second | 7.8 (the product needs 8 and aims for 15): **too slow on this laptop** |
| Full device path, peak memory | 433 MB |
| Landmark extraction when caching HMDB51 (per frame, per worker) | 142 ms median, 221 ms 95th percentile |
| Describe one 2 s window | 6.3 ms median, 19.2 ms 95th percentile |
| Classify one window | 25.3 ms median, 51.4 ms 95th percentile |
| LiveRecognizer from landmarks to answer | 245 frames a second, 96% of one core |
| Live update per frame, decisions spaced at least 0.25 s apart | 34 ms 95th percentile, 0.002 ms median |
| Activity model on disk (device bundle) | 5.2 MB |
| Training on all usable DEV clips (262) | 36 s |
| Peak memory, activity recognition alone | 255 MB |

The median times for describing and classifying a window sum to about 32 ms. Landmark extraction
accounts for much of the full device cost.

## 11. Failure analysis

Where the 114 usable DEV activity clips go (baseline, as recorded; `report.py failures`):

| Activity | Clips | Right with no rejection | Rejected, though right | Rejected, wrong anyway | Wrong activity | Correct |
|---|---|---|---|---|---|---|
| brush_hair | 31 | 71% | 19 | 9 | 0 | 3 |
| drink | 31 | 26% | 7 | 21 | 2 | 1 |
| eat | 25 | 4% | 1 | 22 | 2 | 0 |
| smoke | 27 | 37% | 7 | 14 | 3 | 3 |
| all | 114 | 36% | 34 | 66 | 7 | 7 |

What each failure mode costs:

1. **Weak separation of the activities (largest).** With no rejection at all, only 36% of activity
   clips are named right. Most predictions collapse onto smoke and brush hair: 635 of 1,241 DEV
   clips. Eating is named right once in 25, and its clips are called brush hair, drink or
   background (8, 7, 8 clips). 30 of 114 activity clips look most like a background class. That
   caps recall before any rejection.
2. **Confidence rejection.** Rejection removes 34 of the 41 right answers. It is working as
   designed: activity and background scores overlap (AUROC 0.63), so the cutoff that keeps
   background alarms at 5% must reject nearly everything. In training folds, a cutoff of 0.3 passes
   6 held-out activity clips against 3 false alarms. The calibration options cannot fix a
   separation problem, which is why they changed nothing (section 7).
3. **Landmark extraction.** 68% of DEV activity clips fail the quality check, worst from behind
   (11% usable) and in head-only framing (14%). These clips are excluded from training and from the
   protocol's measure. They are why all-clip background alarms are 26.8% against 4.1% on usable
   clips: 138 of 390 unusable background clips are announced as an activity. On average, hands are found in
   only 34% of a front-view clip's frames.
4. **Too little training data.** DEV has 25–31 usable clips per activity from 17–21 source videos,
   and each fold trains on about four fifths of them. Closed-set accuracy rises with training clips per activity: 26.3% at 10, 34.2%
   at 20, 36.0% at all. A single seed, but a consistent direction. Macro F1 at these counts is
   dominated by a handful of accepted clips.
5. **Low frame rate.** At 8 fps closed-set accuracy falls from 36.0% to 27.4%. Macro F1 is unchanged
   (0.101), because the few accepted clips survive.
6. **Handedness.** The busier hand is the left in 31 activity clips and the right in 26. Closed-set
   accuracy is similar for both (32% and 31%). Mirroring drops it to 26.3%, so the features are
   tied to sides, but neither handedness option recovers it without costing elsewhere.
7. **Camera view.** Closed-set accuracy among usable clips: front 35%, left 43%, right 23% (14 and
   13 clips; small samples). View mostly acts through usability (point 3).
8. **Temporal window selection.** Every usable clip gives windows. ST-GCN++ and the matcher use the
   same windows and do better, so the 2 s / 0.5 s layout is not the bottleneck. The product's
   window features are.
9. **Domain.** HMDB51 is film and web video of strangers with one source each. The product is meant
   to learn the people of one household over several sessions. No household recordings exist yet,
   in this project or in t1, so the size of this gap is unmeasured.

## 12. Limitations

- DEV only; TEST and Charades are unused. The DEV numbers chose the candidates and are optimistic
  for them.
- Small samples of 25–31 usable clips per activity limit the precision of the comparisons.
- Joined streams have artificial cuts and gesture-heavy "other" movement. Stream false alarms per
  hour are not a household rate.
- The t1 comparison is t1's decision rule on MindSpeak's windows and landmarks (MediaPipe reduced to
  the 17 COCO joints), without t1's movement segmentation, energy gate or YOLO poses. It was added
  after DEV was seen.
- One machine, under WSL2. Timings were taken one at a time on an idle machine, except the stream
  decision times in section 8.
- The learning curve uses one random draw per training size.

## 13. Recommended approach

1. **Keep the baseline in the product.** No option gives a clear gain, and the protocol's single
   pick, `handed=augment`, wins by 0.003 while losing closed-set accuracy and frame-rate
   robustness. Its fate belongs to the final test, which the protocol defines.
2. **Before using TEST, decide whether a whole-clip, pretrained-embedding candidate should be
   tested.** TEST can be used once. The exploratory calibrated t1 matcher improves recall and
   closed-set accuracy on DEV. Its macro F1 interval includes zero. If wanted, add it as a
   prespecified comparison in `PROTOCOL.md` before the final run. Keep it labelled as an exploratory
   follow-up to the original protocol.
3. **Next engineering effort: the movement representation.** Look for a pretrained skeleton encoder
   with a commercial licence, or train one, and read a whole movement rather than voting windows.
   Calibration and handedness tweaks are not worth more effort until activities separate better.
4. **Gate live decisions on landmark quality.** Unusable clips cause most background false alarms.
   A window-level version of the quality check in `LiveRecognizer` is the cheapest way to cut
   stream false alarms. It needs its own measurement on joined streams.
5. **Record household data.** The plan's own recordings (2 sessions per person per activity) are
   the real test. Public clips of strangers cannot show whether a household-trained model works.

## 14. Reproduction

Needs [uv](https://docs.astral.sh/uv/), ffmpeg, and about 1 GB of disk for HMDB51's 14 classes. CPU
only. On some Linux systems without a GPU driver, MediaPipe needs `libGLESv2` on `LD_LIBRARY_PATH`
to extract landmarks. Run from the pipeline root with Python 3.12 and the versions pinned in
`uv.lock`. Use a clean results directory for each comparison. The commands below assume the
relative directories `VIDEOS`, `CACHE` and `BUNDLE`. Replace `VIDEO_WITH_A_PERSON` with a local clip.
Each cache entry contains `quality.json` and `landmarks.npz` under `CACHE/<class>/<clip>/`.

For the optional comparison set `PYTHON_WITH_TORCH` to the Python executable with CPU PyTorch
(tested with 2.14.1), `T1_SRC` to the Home Tower `src` directory containing `home_tower/stgcn.py`,
and `CHECKPOINT` to the non-commercial NTU60 2D ST-GCN++ checkpoint
(SHA-256 `86e1e77a7b27dd53c6ccc1600a4cc3c321ec8e04d17f25a41fbbb7896026945a`).
Rerun the embedding command to regenerate invalid `stgcn.npz` entries. Legacy caches with
matching spans lack checkpoint metadata. Use a fresh cache when changing weights or input data.

```sh
uv sync --frozen
# HMDB51 (CC BY 4.0): put the videos of the 14 classes in hmdb.py as VIDEOS/<class>/*.avi
uv run python evaluation/extract_dataset.py VIDEOS CACHE --workers 3

# Clips, three conditions, every candidate (about 10 minutes a method on the laptop above)
methods=baseline,cutoffs=extended,cutoffs=per_class,novelty=class,aggregate=mean,handed=canonical,handed=augment,angles,temporal
uv run python evaluation/benchmark.py CACHE --part dev --conditions full,mirror,fps8 --methods "$methods"
# Joined streams as recorded (about 25 minutes per method on the original machine)
uv run python evaluation/streams.py CACHE --part dev --methods "$methods"
# Learning curve
uv run python evaluation/benchmark.py CACHE --part dev --methods baseline --train-limit 10
uv run python evaluation/benchmark.py CACHE --part dev --methods baseline --train-limit 20

# Optional, comparison only: ST-GCN++ needs PyTorch, t1's port and the NTU60 2D checkpoint
"$PYTHON_WITH_TORCH" evaluation/stgcn_embed.py CACHE --t1 "$T1_SRC" --weights "$CHECKPOINT"
uv run python evaluation/benchmark.py CACHE --part dev --methods stgcn,stgcn_and_motion
uv run python evaluation/t1_matcher.py CACHE --part dev
uv run python evaluation/t1_matcher.py CACHE --part dev --features motion

# Cost
uv run python evaluation/cost.py CACHE --bundle-out BUNDLE
uv run cvdevice benchmark BUNDLE VIDEO_WITH_A_PERSON

# Tables
uv run python evaluation/report.py select evaluation/results/*dev-*.json
uv run python evaluation/report.py clips evaluation/results/dev-*.json
uv run python evaluation/report.py clips evaluation/results/dev-baseline.json --subset all
uv run python evaluation/report.py clips evaluation/results/dev-baseline.json evaluation/results/dev-handed=augment.json --condition mirror
uv run python evaluation/report.py clips evaluation/results/dev-baseline.json evaluation/results/dev-handed=augment.json --condition fps8
uv run python evaluation/report.py streams evaluation/results/streams-dev-*.json
uv run python evaluation/report.py failures evaluation/results/dev-baseline.json
uv run python evaluation/report.py confusion evaluation/results/dev-baseline.json
```

Folds, stream order and bootstraps use fixed seeds. Timing varies with load. Rerunning
`t1_matcher.py` gave identical results. Per-clip outputs stay in `evaluation/results/`, which keeps
only `coverage.json` and `cost.json` in git.

## 15. Remaining experiments

- **Final test**, once: baseline, each area's candidate (`handed=augment`) and the combination, on
  TEST clips, TEST joined streams and Charades. First decide on recommendation 2.
- **Charades landmarks**: 11 of 160 videos are extracted. Resume with
  `uv run python evaluation/extract_dataset.py CHARADES_VIDEOS CHARADES_CACHE --workers 3` (about
  1.5 hours here).
- Joined streams in the mirrored and 8 fps conditions; only as recorded was run.
- Learning curve with several draws per size.
- A window-level quality gate in live recognition (recommendation 4), measured on joined streams.
