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

## TODO

- [x] Live webcam detection in the browser
- [x] Let the user pick the confidence threshold on the page (on the live page for now)
- [ ] Train my own YOLO model on a small custom dataset
- [ ] Live demo (Streamlit or a hosted Flask app)
- [x] Add screenshots to this README
