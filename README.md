# pipeline

Turns recorded clips into pose and hand landmarks, checks whether each take is usable, and trains
a model that recognises the activity, the person and their style in recordings or live video.
Has no knowledge of the API or database.

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

## Use

```sh
uv sync
uv run cvpipeline clip.webm out/     # writes out/video.mp4 and out/landmarks.npz
uv run pytest
```

The first run downloads the pretrained models (about 55 MB) to `~/.cache/cvpipeline/models`
(change with `CVPIPELINE_MODELS`). After that nothing leaves the machine.

## What it produces

| Array | Shape | Notes |
|---|---|---|
| `pose` | frames, 33, 4 | x, y as a fraction of the image, z, visibility |
| `pose_world` | frames, 33, 3 | metres, centred on the hips |
| `hands` | frames, 2, 21, 3 | `[left, right]`, the person's own left and right |
| `people` | frames | distinct people seen |

NaN means "not detected". Video is converted to a constant 30 fps, so frame `i` is at `i / 30`
seconds. Recordings must not be mirrored, or left and right hands swap.

## Quality checks

A take is flagged if it is under 1 second, the person or both shoulders aren't visible for 90% of
it, the active wrist is in view for under 60%, or a second person appears in over 10% of frames.
Missing finger detail is reported but never fails a take: hands go behind the head when combing.

## Recognising activities

1. `features.py` describes each 2 seconds of movement relative to the body: where the hands are,
   how far and fast they move, and their rhythm. Distance, position and frame rate don't matter.
2. `activity.py` trains a small classifier on those features, with three ways to say "unsure":
   low confidence, movement unlike anything recorded, and windows that disagree.
3. `live.py` announces an activity only when about a second of predictions agree.

`train()` needs at least 5 usable clips each of one activity and one other thing to compare it to.
It measures itself on sessions held out of training, and picks the confidence cutoff that keeps
false alarms on background clips to 5% or less.

### How well does it work?

Checked on 185 usable clips from HMDB51 (film and web video), training and testing on different
source videos. This is much harder than the demo: strangers, odd angles, low resolution.

| Trained on | Activity clips recognised | Background clips misreported |
|---|---|---|
| Hair brushing | 10 of 42 | 2 of 120 |
| Hair brushing and drinking | 11 of 65 (no drinking) | 5 of 120 |

So it stays quiet when it doesn't know, but does not generalise to strangers from this little
data. Expect to record the people you want to recognise. Camera position matters: 57% of hair
brushing clips filmed from the front were usable, 22% from behind, 14% of close-ups.

## Recognising people

`faces.py` finds faces (YuNet, MIT licence) and compares them (SFace, Apache 2.0). `identity.py`
keeps a name on a body while the face is hidden, and drops it when the body leaves or jumps.

The match cutoff of 0.4 was chosen on 2,200 LFW pairs: it accepted 98% of same-person pairs and
none of the 1,100 different-person pairs. Close relatives will be harder. It does not check that
the face is live, so a photo can pass: use it to personalise, not for security.

## Recognising styles

`style.py` learns how each person does each activity, **from movement alone**. It needs 5 usable
clips each from 2 people. Faces are never involved.

It must also not recognise people by their build, or a person copying another could never match
them. Tested on UTD-MHAD (8 people, 27 actions, 4 repeats each, all in one session):

| Features | Right person, same action | Right person from *other* actions (leak) |
|---|---|---|
| Body proportions only | 97% | 69% |
| Everything | 99% | 73% |
| **Proportions of movement (used)** | 89% | 35% |
| Guessing | 12% | 12% |

With the cutoffs applied, that gives 80% right and 4% wrong with 8 people, and 84% and 2% with 3.

Known limits:

- **Not tested across days.** All of that data is one session per person, so some of what
  identifies them may be how they stood that day. Record 2 or more sessions per person.
- **Outsiders:** someone who isn't enrolled was matched to an enrolled person's style 42% of the
  time. A style match alone doesn't mean someone is copying.

## Noticing copying

`mimic.py` says someone is copying only when all of this holds for most of the last few seconds:

1. Their face says who they are, and we have recordings of their own way of doing the activity.
2. The movement matches someone else's style with at least 60% confidence.
3. It is unusual for them, and well within what is usual for the person they match.

Otherwise it says they are moving as usual, differently, or that it isn't clear. `style.py` can also
list what changed, such as the hand used or the pace.

Tested on UTD-MHAD with 3 recordings per person. Nobody in it is really copying, so another
person's own clip stands in for a *perfect* copy. Real copies are imperfect and will score lower.

| | 3 people | 5 people |
|---|---|---|
| Moving naturally, wrongly called copying | 0 of 630 | 0 of 420 |
| Moving differently, wrongly called copying | 5% | 1% |
| Perfect copies noticed | 45% | 30% |

"Moving differently" uses clips from people outside the group. The limits were chosen on this same
data, so expect somewhat worse. It misses copies on purpose: a wrong accusation is the worse
mistake. To measure it properly, record people deliberately copying each other. Those clips are
never trained on.

## Running on a device

The device needs a camera, this package and a **bundle**: the trained models, names and enrolled
faces, exported from the dashboard's data (see the `backend` README). It needs no server and no
network once the pretrained models are downloaded.

```sh
cvdevice run bundle/                  # one line of JSON each time something changes
cvdevice run bundle/ --video a.mp4    # the same, from a recording
cvdevice benchmark bundle/ a.mp4      # is this hardware fast enough?
```

```json
{"at": "...", "seconds": 17.3, "present": true, "person": "Sam", "stranger": false, "activity": "Combing", "copying": "Alex"}
```

Images are dropped as soon as they have been looked at. Nothing is saved or sent.

On an Apple M4 it takes 28 ms a frame (36 frames a second) and about 470 MB of memory, nearly all of
it for finding landmarks. It aims for 15 frames a second and needs at least 8. Run the benchmark on
the real hardware before choosing it; MediaPipe must also support its processor and system.

A bundle is plain numbers, so opening one can't run code, and scikit-learn isn't needed to use it.
**It is personal data.** Deleting someone from the dashboard does not reach bundles already copied
to devices: export again and replace them.
