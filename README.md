# Real-Time Object Detector

I wanted a small app that can look at a photo and point out what is
in it — people, cars, dogs, chairs, that sort of thing. Upload a
photo, and it draws a box around every object it finds, with a label
and a confidence score.

"Real-time" here means the model is fast: YOLOv8n runs in well under
a second per photo on a normal laptop CPU. This step only does
uploaded photos — live webcam detection is a later step.

Step 2 adds the live version: a `/live` page that uses your webcam.
The browser grabs a frame, sends it to a new `/detect_frame`
endpoint, and shows the annotated frame it gets back — about one
frame a second. There is also a confidence slider on the live page,
so you can decide how sure the model has to be before it draws a box.
The first frame takes around 15 seconds because that is when the
model loads; after that it is about a second per frame.

## Screenshots

The home page — upload a photo, get the boxes back:

![Home page](docs/screenshots/home.png)

A dog photo, detected at 95%:

![Detection result](docs/screenshots/result.png)

The live page, before the camera starts:

![Live detection page](docs/screenshots/live.png)

The screenshots are real captures from a headless browser, made with
`scripts/screenshots.py` (needs `playwright` in `.venv`, dev-only —
it is not part of the app).

## The model

I am using YOLOv8n (the nano version of YOLOv8) from the ultralytics
package, pretrained on the COCO dataset. It knows 80 everyday classes.

To be clear: I did not train this model. It comes pretrained, and
this step is about wiring it into a web app — loading it, running
detection on an uploaded photo, drawing the boxes, and showing the
results. Training my own detector on my own data is a later step.

The weights file (`model/yolov8n.pt`, about 6 MB) is not in this repo.
It downloads itself from Ultralytics the first time the model loads.
Delete it and it just downloads again.

## Step 4 — my own model: pothole detection

The pretrained model knows 80 things, but it has no pothole class,
so it cannot find potholes at all. For this step I trained one that
can — on a real pothole dataset, for a real Dhaka-roads problem.

**Dataset:** "Pothole Detection Dataset" (Chitale et al., IVCNZ 2020)
— 1,243 road photos with 4,076 labelled potholes, single class.
Split 80/20 with `scripts/split_pothole.py` (seed 42): 995 train,
248 validation. The dataset itself is not in git; the script and
`model/train_pothole.py` show how to reproduce it.

**Training:** fine-tuned from the COCO-pretrained YOLOv8n, 30 epochs,
640px, batch 16, on a Colab T4 GPU (about 10 minutes — one epoch on
my laptop CPU took almost 10 minutes, so 30 epochs would have been
about 5 hours). Notebook: `notebooks/pothole_train.ipynb`. The
trained weights are `model/pothole.pt` (6.5 MB, committed so the app
can use them).

**Results on the 248 held-out validation photos (686 potholes):**

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| My pothole model | 0.704 | 0.609 | 0.689 | 0.363 |
| Pretrained YOLOv8n | 0.016 | 0.087 | 0.002 | — |

So the pretrained model scores basically zero on potholes, and mine
finds about 6 in 10 (recall 0.609) with about 7 in 10 of its boxes
right (precision 0.704). Decent for 30 epochs, not great — small and
far-away potholes are the ones it misses most.

**Real photos it never saw** (ordinary web photos, sources in
`data/web_pothole/SOURCES.md`): it found the pothole in all 3 — a big
pothole at 0.62, a New Orleans pothole at 0.73, and 3 boxes on a
waterlogged lane at 0.27–0.37. The boxes land on real damage, but the
confidence is modest, and on a messy wet road it also boxes wet
patches. Honest summary: it works, but it is not reliable enough to
trust blindly yet.

**What I learned:**
- Fine-tuning is mostly the same code as running the model — the
  difference is the dataset, the labels, and the training loop.
- A pretrained model is only as good as its classes. No pothole class
  means no potholes, no matter how good the model is otherwise.
- mAP50 is the number to quote for detection, not accuracy — it
  counts both finding the potholes and putting the boxes in the right
  place.
- CPU training is slow enough to change the plan: one timed epoch
  (9m42s) told me to use a GPU instead of guessing.

## Step 5 — the pothole model in the app

The upload page now has a choice: the general model (80 everyday
things) or my pothole detector. `model/detect.py` keeps both models
loaded in a small dict, and `/detect` reads the radio button, falling
back to the general model for any value it does not know. The result
page says which model was used.

The live webcam page still uses the general model only — wiring the
switcher into `/live` is a small job for later.

Checked with real uploads: dog photo + general model → dog 95%;
pothole photo + pothole model → pothole 62%; the same pothole photo
+ general model → nothing found, which is the whole point of Step 4.

## Step 6 — Streamlit demo version

The Flask app runs on my computer, which is fine for me and useless
for anyone else. So this step adds `streamlit_app.py`: the same
detector as a Streamlit page, ready to put online as a live demo
(the way I did with my Mango Leaf classifier).

It reuses `model/detect.py` as it is — no detection code is copied.
The page has the model choice (general or pothole), the confidence
slider, a photo uploader, and a Predict button. The result is the
annotated photo plus the list of what was found.

Honest limits: the demo works on one photo at a time — upload, or
take a snapshot with your camera. The continuous live webcam page
stays in the Flask app, because a hosted page cannot use your
camera the same way. And the first prediction takes a while,
because that is when the model loads. Both model files are in the
repo, so the demo does not need to download anything.

Run it locally with:

```bash
streamlit run streamlit_app.py
```

Checked before committing: the page loads, dog photo + general
model → dog 95%, pothole photo + pothole model → pothole 62%, and
the Flask app still runs as before. It is now deployed on Streamlit
Community Cloud, so anyone can try it here:
https://realtime-object-detector-arafat.streamlit.app/

## Step 7 — nicer demo page

The demo worked but looked very plain, so this step redesigns the
Streamlit page: a solid colour header with the main facts as small
badges, white cards for the controls and the result, segmented
buttons for the model and photo source, and confidence bars next to
each detection instead of a plain list.

It is also more dynamic now. There is no Predict button anymore —
upload a photo, take a camera snapshot, or tap one of the sample
photos (dog, street, pothole) and the result appears on its own.
The confidence slider filters the boxes live: the model runs once
per photo at a low threshold (0.10), and dragging the slider only
decides which boxes to show, so it does not re-run the model. On
the street sample that is 12 objects at 0.25 and 6 at 0.60.

The sample photos live in `samples/` (shrunk copies, so the repo
stays small). The dog and street ones are ordinary web photos; the
pothole one is "A large pothole on a country road" from Wikimedia
Commons, public domain — the same photo I tested the pothole model
on in Step 4.

Honest limits: it is still Streamlit underneath, so the upload box
and slider keep Streamlit's own look, and on a phone the sample
buttons stack full-width instead of sitting in a row. The camera
is still one snapshot at a time, not live video.

Checked before committing: page loads, street sample → 12 objects
at 0.25 and 6 at 0.60 with no model re-run, pothole sample picks
the pothole model by itself → pothole 76%, dog sample → dog 95%,
and the Flask app still runs as before.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# quick check: run detection on the sample photos
python scripts/check.py

# start the web app
python app/main.py
```

Then open http://127.0.0.1:5000 in your browser, upload a photo,
and you get the photo back with boxes drawn on it, plus a list of
everything it found.

The sample photos in `data/sample/` are ordinary web photos (a street
scene, a dog, a cyclist) — not a dataset. They are only there to test
that detection works, and they are not in git. `scripts/check.py`
also saves annotated copies under `data/sample/annotated/`.

## What I learned so far

- YOLO is one model doing two jobs at once: it finds where things are
  (the boxes) and what they are (the labels) in a single pass, which
  is why it is fast.
- A confidence threshold matters. At 0.25 the model keeps most real
  objects and drops most of the guesses. Lower it and you get more
  boxes, but also more wrong ones.
- Drawing the boxes myself with PIL was simpler than I expected —
  the hard part is the detection, not the drawing.
- The webcam belongs to the browser, not the server. The page uses
  `getUserMedia` to open the camera, draws a frame to a canvas, and
  sends that one frame to the server as JPEG. The server never sees
  the camera itself, which is why this works on any computer.
- Sending frames too fast just queues them up, so the page waits
  for each answer before sending the next frame. That is the whole
  trick behind the "about one frame a second" speed.
- Keeping the detection code in one file (`model/detect.py`) paid
  off: the Streamlit demo is only a page, and it calls the same
  functions the Flask app calls. No copy of the logic to keep in
  sync.
- For a live slider, run the model once at a low threshold and
  filter the results in plain Python. Re-running the model on every
  slider move would be slow and pointless — the boxes do not change,
  only which ones you show.

## TODO

- [x] Live webcam detection in the browser
- [x] Let the user pick the confidence threshold on the page (on the live page for now)
- [x] Train my own YOLO model on a small custom dataset (pothole detector, mAP50 0.689)
- [x] Use my own model in the app — model switcher on the upload page
- [x] Live demo online — https://realtime-object-detector-arafat.streamlit.app/
- [x] Add screenshots to this README
