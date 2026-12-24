# Pipeline

The computer vision for a project that learns **what** people are doing and **how each person does
it**, such as the way they comb their hair, and then recognises it live from a camera. It can even
notice when one person imitates another.

This repository turns video into body and hand positions, checks whether each take is usable, trains
the models, and recognises activities, people and styles. It knows nothing about the API or database,
so it can also run by itself on a small device.

| Repository | Role |
|---|---|
| [mindspeakai-cv-demo](https://github.com/mindspeakai-org/mindspeakai-cv-demo) | **Start here.** Explains the project and runs everything together |
| [mindspeakai-cv-frontend](https://github.com/mindspeakai-org/mindspeakai-cv-frontend) | The dashboard |
| [mindspeakai-cv-backend](https://github.com/mindspeakai-org/mindspeakai-cv-backend) | The API, which imports this |
| mindspeakai-cv-pipeline | This one |

## How it works

1. **Find the body.** Pretrained models mark 33 points on the body and 21 on each hand in every
   frame. These points are called *landmarks*.
2. **Describe the movement.** Every 2 seconds of landmarks becomes a list of numbers: where the hands
   are, how far and fast they move, and their rhythm.
3. **Learn from examples.** Small classifiers learn which numbers go with which activity, and with
   which person's way of doing it. They train on an ordinary processor, with no GPU.
4. **Say "unsure" when unsure.** A wrong answer is treated as worse than none.

Only step 3 learns from our clips. Nothing in steps 1 and 2 is trained here.

## Run it

You need [uv](https://docs.astral.sh/uv/) (it installs Python for you) and
[ffmpeg](https://ffmpeg.org).

```sh
git clone https://github.com/mindspeakai-org/mindspeakai-cv-pipeline.git
cd mindspeakai-cv-pipeline
uv sync
uv run cvpipeline clip.webm out/
```

Use any short video of one person, with their head, shoulders and hands in view. This writes
`out/video.mp4` and `out/landmarks.npz`, and prints whether the take is usable and why.

The first run downloads the pretrained models (about 55 MB) to `~/.cache/cvpipeline/models`
(change with `CVPIPELINE_MODELS`), and the first look around a room downloads the object detector
(20 MB) and the video model (15 MB). Each download is checked against its SHA-256. After that nothing leaves the machine.

Training needs recordings sorted by person and activity, which is what the dashboard is for. To do
that, run the whole project from the main repository.

## Finding your way around

| File in `src/cvpipeline/` | What it does |
|---|---|
| `video.py`, `extract.py`, `landmarks.py` | Convert a video and find the landmarks in it |
| `quality.py` | Decide whether a take is usable |
| `features.py` | Describe movement as numbers |
| `classifier.py` | The classifier that activities and styles share |
| `activity.py`, `style.py`, `mimic.py` | What they are doing, whose style it is, and whether they are copying |
| `faces.py`, `identity.py` | Whose face it is, and keeping track of them |
| `live.py`, `session.py` | Turn a live camera into steady answers |
| `appearance.py` | What someone wears, as colours, to tell who is probably who just after people cross |
| `scene.py` | Find people, household objects and pets in a frame, with no training |
| `tracking.py`, `pose.py`, `posture.py`, `room.py` | Follow each person, their body points and posture, and the room's history |
| `device.py`, `bundle.py` | Run on a device with no server |
| `models.py` | Download and check the pretrained models |

Before committing:

```sh
uv run pytest
uv run ruff check .
uv run ruff format .
```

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
brushing clips filmed from the front were usable, 22% from behind, 14% of close-ups. A fuller
benchmark, with live streams, candidate options and why recognition fails, is in
[evaluation/REPORT.md](evaluation/REPORT.md).

## Recognising people

`faces.py` finds faces (YuNet, MIT licence) and compares them (SFace, Apache 2.0). `identity.py`
keeps a name on a body while the face is hidden, and drops it when the body leaves or jumps.

The match cutoff of 0.4 was chosen on 2,200 LFW pairs: it accepted 98% of same-person pairs and
none of the 1,100 different-person pairs. Close relatives will be harder. It does not check that
the face is live, so a photo can pass: use it to personalise, not for security.

Faces to learn from must be 60 pixels wide. While following people in a room, `room.py` compares
faces from 24 pixels, and takes several looks together before it names anyone.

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

## Seeing what is in the room

`scene.py` finds every person, household object and pet in a frame, with one pretrained detector
and no training or enrolled faces. It is the base that tracking, interactions and activities will
build on, so each frame is analysed once and everything later reads the result.

```python
from cvpipeline.scene import Scene, SceneDetector

scene = Scene(SceneDetector(), camera_id="kitchen")  # loads the model once
seen = scene.observe(bgr_image, timestamp_ms)  # an Observation
seen.people, seen.objects, seen.pets  # lists of Detection
```

The detector is [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)-Tiny (Apache-2.0), trained
on the 80 COCO classes, run by OpenCV. It reports 49 of them: people, cats and dogs, and 46
household objects such as chairs, sofas, beds, TVs, laptops, phones, cups, bottles, cutlery and
kitchen appliances. Outdoor classes such as cars, and birds, are dropped. So are people on a TV's
screen, and an animal called both a cat and a dog is kept as the likelier one. `yolox_nano` is faster and less accurate,
`yolox_s` slower and better at small objects; choose with `SceneDetector("yolox_s")`.

A detection is a label, its COCO class number, a box `[x_min, y_min, x_max, y_max]` in pixels of
the frame given (top-left origin) and a confidence from 0 to 1. Detections under 0.35 are dropped.
A frame with nobody in it gives empty lists; a camera that is paused or gone gives a status message
instead, so an empty room and a missing camera are never confused. Nobody is given an identity: the
same person is a new detection in every frame.

```sh
cvdevice watch                          # camera 0, one line of JSON a frame
cvdevice watch --video a.mp4 --rate 5   # a recording, timed by its own clock
cvdevice benchmark-scene a.mp4          # load time, speed, CPU and memory on this machine
```

How well and how fast it works, and why it was chosen, is in the main repository's
[PERCEPTION.md](https://github.com/mindspeakai-org/mindspeakai-cv-demo/blob/main/PERCEPTION.md).
`evaluation/scene_coco.py` and `evaluation/scene_videos.py` repeat those measurements.

## Following people

`room.py` follows the people in a camera's view over a monitoring session: a track number for each,
their posture (sitting, standing, walking, lying or unknown) and for how long, who they are when
an enrolled face or the owner says so, and the room's state. It reads the observations `Scene`
makes, so the detector still runs once a frame.

```python
from cvpipeline.faces import FaceReader
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Room

room = Room("session-1", PoseEstimator(), FaceReader(), gallery=lambda: faces_by_person)
step = room.observe(scene.observe(bgr_image, timestamp_ms), bgr_image)
step.view  # what to show: the room, each person, events
step.records  # what to keep: segments, posture and room intervals, events
room.camera("paused")  # nothing is counted until frames come again
room.close()  # ends everything and gives the last records
```

`tracking.py` is the tracker (ByteTrack-style), `pose.py` runs MediaPipe's pose landmarker on each
person's box, and `posture.py` turns body points into postures. The main repository's
[HUMAN_INTELLIGENCE.md](https://github.com/mindspeakai-org/mindspeakai-cv-demo/blob/main/HUMAN_INTELLIGENCE.md)
explains them and how well they work; `evaluation/human.py` and `evaluation/human_speed.py` repeat
the measurements.

## What people do

Given `Interactions`, the room also follows things (bottles, cups, phones, books, furniture and so on)
and says who reaches for, picks up, holds, carries, drinks from and puts down which, and why it thinks
so. With the other ways switched on, it also goes by how someone moves and what the pictures of them look
like, for when the thing in their hand isn't found. It is off unless given, so other measurements are
unchanged.

```python
from cvpipeline.closer import CloserLook
from cvpipeline.fusion import Paths
from cvpipeline.hands import HandReader
from cvpipeline.interactions import Interactions
from cvpipeline.video_actions import VideoReader

things = Interactions(HandReader())  # rules over things and hands alone
everything = Interactions(HandReader(), Paths(), CloserLook(detector), VideoReader())
room = Room("session-1", PoseEstimator(), interactions=everything)
```

| File | What it does |
|---|---|
| `kinds.py` | Every kind of thing that is followed, how sure the detector must be of it, and what else holds of it |
| `objects.py` | Follows things from frame to frame, and tells what was seen from what was not |
| `hands.py` | Reads the fingers of one hand, only when it is near something, and only if the hand is that person's |
| `closer.py` | A second look by the detector, at full resolution, round a hand or something the whole picture is unsure of |
| `movement.py`, `movement_model.py` | Describes how someone moved over the last 0.5 to 8 seconds, and what that looks like |
| `video_actions.py` | Shows a pretrained video model (MoViNet-A0-Stream, Apache-2.0) one person at a time, in a thread of its own |
| `fusion.py` | What the evidence comes to: strongly supported, possible, uncertain, or nothing |
| `interactions.py` | What is between people and things over the last seconds, and what they are doing |
| `custom.py` | Activities taught at home: what the video model answers to recorded clips, a layer learned from that beside film clips of other activities, checks, versions |

The main repository's
[ACTION_RECOGNITION.md](https://github.com/mindspeakai-org/mindspeakai-cv-demo/blob/main/ACTION_RECOGNITION.md)
explains the rules over things, and its
[MULTIMODAL_ACTION_RECOGNITION.md](https://github.com/mindspeakai-org/mindspeakai-cv-demo/blob/main/MULTIMODAL_ACTION_RECOGNITION.md)
the rest and how it is put together.

| Script in `evaluation/` | What it does |
|---|---|
| `actions.py VIDEO [--speed]` | Prints what the rules over things recognise in a video, or what they cost |
| `actions_compare.py videos VIDEO...` | The same for each way of recognising, side by side |
| `actions_compare.py speed VIDEO...` | What each way costs, playing videos in their own time |
| `actions_compare.py clips`, `table` | Each way on labelled film clips, with models that never saw the film |
| `objects_compare.py photos`, `scores` | What the detector finds on labelled photos of COCO, for each kind, limit and size |
| `objects_compare.py clips`, `table` | Which objects are recognised in the stock videos listed in `objects_clips.json`, for each step of Phase 9D.1 |
| `action_learning.py watch`, `learn` | Teaches the two small models in `src/cvpipeline/data/` again |
| `action_learning.py library` | Writes `data/activity_library.npz` again: what the video model answers to 350 film clips of fourteen activities |
| `taught_actions.py` | How well an activity is recognised once it is taught from a few clips, as the Train page teaches it, in films neither it nor its library saw |

`data/video_head.json`, `data/movement_model.json` and `data/activity_library.npz` were made with clips of
[HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/) (CC BY 4.0; H. Kuehne,
H. Jhuang, E. Garrote, T. Poggio and T. Serre, *HMDB: A Large Video Database for Human Motion Recognition*,
ICCV 2011). They hold numbers learned from it, and no part of any clip.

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
