# Architecture: Live helmet check

A camera watches a site entrance. For each worker, the system decides whether they are wearing a safety helmet and whether they may go in. Everything runs on one computer: there is no cloud service and no API key.

## 1. System overview

```mermaid
flowchart TD
    CAM[Camera] --> JS
    subgraph Browser
        JS[JavaScript: takes pictures]
        UI[Canvas and HTML: boxes and message]
    end
    subgraph Server["Python server, 127.0.0.1:5051"]
        API[app.py: Flask routes]
        DET[detector.py: finds heads, scores helmets]
        TRK[live.py: follows people, confirms decisions]
    end
    subgraph Models["AI models, run by ONNX Runtime"]
        M1[RF-DETR Small]
        M2[DINOv2-small and SVM]
    end
    subgraph Data["data folder"]
        DB[(SQLite: checks.db)]
        IMG[images: one per decision]
    end
    JS -->|JPEG picture| API
    API --> DET
    DET --> M1
    DET --> M2
    DET -->|scores| TRK
    TRK -->|decisions| API
    API --> DB
    API --> IMG
    API -->|JSON answer| UI
```

## 2. Components

| Component | File | Responsibility |
|---|---|---|
| Camera page | `templates/live.html` | Opens the camera, sends pictures, draws boxes, shows the message |
| Web server | `app.py` | Receives pictures, returns answers, saves records, serves the log |
| Detector | `detector.py` | Finds people and heads, scores each head for a helmet |
| Tracker | `live.py` | Follows people between pictures, waits for matching checks |
| Log page | `templates/log.html` | Lists workers who were stopped or need a check |
| Model download | `download_models.py` | Downloads the models and verifies them with SHA-256 |

## 3. Tech stack

| Layer | Technology | Why |
|---|---|---|
| Camera and screen | HTML, CSS, JavaScript, Canvas | The browser already handles camera access and permission |
| Server | Python, Flask | Small, and the AI libraries are in Python |
| Image handling | Pillow, NumPy | Resize and crop pictures, turn them into numbers |
| Model engine | ONNX Runtime (CPU) | Runs the models without a full training framework |
| Models | RF-DETR Small, DINOv2-small with SVM | Pretrained, Apache-2.0 licence |
| Storage | SQLite, files | One computer and one camera need no database server |

## 4. What happens to one picture

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as Flask
    participant D as Detector
    participant T as Tracker
    participant S as Storage
    B->>F: Start session
    F-->>B: Session id
    loop One picture at a time
        B->>F: JPEG picture
        F->>D: Check picture
        D-->>F: Box, score and result per person
        F->>T: Update people
        T-->>F: Status per person
        opt New decision
            F->>S: Save record and picture
        end
        F-->>B: Entrance status and boxes
        B->>B: Draw boxes, show message
    end
```

The browser sends the next picture only after the last answer arrives, so checks never pile up. One check took about 0.3 to 0.4 seconds on the Mac it was built on.

## 5. Detection

1. The picture (up to 1280 pixels wide) is stretched to 512 x 512 for RF-DETR.
2. RF-DETR returns boxes. People are kept from a confidence of 0.4 and heads from 0.3.
3. Duplicate head boxes are removed when they overlap by more than half (intersection over union above 0.5).
4. Each head is paired with a person when its centre is in about the top 35% of that person's box. A head with no body in view counts as a worker from 0.5.
5. The head is cropped with 30% extra space, resized to 224 x 224 and scored from 0 to 1.

| Score | Result for this picture |
|---|---|
| 0.7 or more | Allowed |
| 0.5 up to 0.7 | Supervisor check |
| Below 0.5 | Not allowed |
| No head found | Supervisor check |

The bar for entry is higher because letting someone in without a helmet is the more dangerous mistake.

## 6. Tracking and decisions

```mermaid
flowchart LR
    N[New person] --> C[Checking]
    C -->|4 checks match| D[Decision: allowed, not allowed or supervisor check]
    D -->|A check disagrees or is missed| C
```

- A person is the same worker when their box, or head box, overlaps enough with the last picture (intersection over union of at least 0.2). This compares position only, not faces.
- Missing one check clears their results, so they are checked again. Missing two removes them, whatever their status, and they get a new number if they return.
- Each new decision is saved once, not every picture.
- When a worker becomes allowed, their earlier "not allowed" and "supervisor check" records and pictures from that session are deleted. If they take the helmet off again, that is saved as a new record.

The entrance shows one answer for everyone in view, using the first rule that matches:

1. Anyone not allowed: **stop**
2. Anyone needing a supervisor: **stop, supervisor check**
3. Anyone still being checked: **hold still**
4. Everyone passed: **entry allowed**
5. Nobody in view: **waiting for a worker**

## 7. Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Camera page |
| POST | `/live/start` | Load the models and start a session |
| POST | `/live/<session>/frame` | Check one picture |
| GET | `/log` | Stopped workers, newest 200 |
| POST | `/log/clear` | Delete the stopped and supervisor-check records and pictures, restart the worker count |
| GET | `/log.csv` | Download the full log |
| GET | `/images/<name>` | Show a saved picture |

Example answer for one picture. Box values are fractions of the picture's width and height:

```json
{
  "gate": "blocked",
  "people": [
    {"number": 1, "status": "blocked", "score": 0.05, "box": [0.40, 0.05, 0.48, 0.30]}
  ],
  "saved": [],
  "removed": []
}
```

`saved` holds a record only on the picture where a new decision is reached. `removed` lists the pictures that the new decision replaced.

## 8. Stored data

Table `checks` in `data/checks.db`:

| Column | Meaning |
|---|---|
| `id` | Record number |
| `session` | Which camera session it came from |
| `checked_at` | Date and time |
| `worker` | "Worker 1", "Worker 2" and so on, counted through the day or until the log is cleared |
| `decision` | `allowed`, `blocked` or `check` |
| `helmet_score` | 0 to 1, empty if no head was found |
| `reason` | The explanation |
| `image` | File name in `data/images/` |

No video is saved. Trackers are kept in memory, so restarting the app ends the current session. Saved records stay.

## 9. When something goes wrong

| Problem | What happens |
|---|---|
| App stops or does not answer within 15 seconds | Page says "Do not allow entry" and turns the camera off |
| Camera is disconnected | Page says "Do not allow entry" |
| Camera is blocked, missing or busy | Page explains which |
| Model files are missing | Checking stops, and the message says how to download them |
| One blurry picture disagrees | Permission is withdrawn until 4 checks agree again |

## 10. Security and privacy

- The server listens on `127.0.0.1` only, so other devices cannot reach it.
- Requests that change data are refused if they come from another website.
- Pictures are not sent to the internet.
- There is no login. Anyone using this computer can see or clear the log.
- Saved pictures show real people. Tell workers about the camera and delete records when they are no longer needed.

## 11. Limits

- The models make mistakes. A supervisor should have the final say. The live version has not had a proper accuracy test.
- If one person takes another's place without a gap, both can share a number, and the second may not get their own record. If the second person has a helmet, the first person's "not allowed" record is deleted.
- It is built for one camera on the same computer.

## 12. Growing it for a real site (not built)

| Need | Change |
|---|---|
| CCTV or IP cameras | Read the streams in Python, for example with OpenCV |
| Several entrances | A central server, with one tracker per camera |
| Faster checks | Run the models on a GPU |
| Other devices | HTTPS, login and user roles |
| Many users and records | PostgreSQL instead of SQLite |
| Opening a gate | Connect the entrance status to a controller that stays locked by default |
