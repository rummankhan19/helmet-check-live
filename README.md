# Live helmet check

Watches the entrance of a construction site through a camera. For each worker it shows whether they are wearing a safety helmet and whether they may go in, and it saves a picture, the time and the reason.

This is the live camera project. The photo upload version is a separate project, [helmet-check](https://github.com/rummankhan19/helmet-check).

## Setup (once)

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python download_models.py

The last step downloads two pretrained models (about 209 MB).

## Run

    .venv/bin/python app.py

Open http://127.0.0.1:5051 in a browser on the same computer, click "Start camera" and allow the camera. Pictures are checked on this computer and are not sent anywhere.

## How it works

1. The page sends camera frames to the app one at a time, about 2 to 3 a second depending on the computer.
2. An RF-DETR model finds every person and head. A DINOv2-based classifier scores each head from 0 (no helmet) to 1 (helmet).
3. Below 0.5 the worker is **not allowed**. From 0.7 they are **allowed**. In between, or if the head is not visible, a **supervisor must check**.
4. A decision needs 4 checks in a row that agree. Until then the page says "Hold still, checking".
5. Entry is allowed only when everyone in view passes. If the camera or the app stops, the page says not to allow entry.
6. One picture and record is saved in `data/` each time a decision about someone is reached. If a stopped worker puts a helmet on while in view, the new "Helmet on" record replaces their earlier ones. "Stopped workers" lists everyone who did not pass, and the full log downloads as CSV.

## Limits

- It makes mistakes, and sometimes takes caps, hoods and headscarves for helmets. Use it to support a supervisor, not to replace one.
- People are followed by position, not recognised. Someone who leaves and returns gets a new number. Numbers carry on through the day, also when the camera is restarted, and start again at 1 the next day or when you click "Clear stopped workers". If one person takes another's place without a gap, both can share a number and the second may not get their own record. If the second person has a helmet, the first person's "No helmet" record is deleted as if they had put one on. Have workers step up one at a time.
- It checks only helmets, not vests, boots or harnesses.
- There is no login, so it runs on this computer only. Delete the `data` folder to erase stored pictures.

## Tests

    .venv/bin/python -m unittest discover tests

These use a stand-in detector and do not measure the model's accuracy.

## Credits

Models: [infra-intelligence/ppe-rfdetr-small](https://huggingface.co/infra-intelligence/ppe-rfdetr-small), Apache-2.0. They are pretrained; this project did not train them.
