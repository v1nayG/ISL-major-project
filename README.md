# SignBridge — Real-Time Sign Language Detection & Voice Translation

**REVA University — Major Project (B.Tech CSE)**

A low-latency, multilingual real-time sign language recognition and voice translation platform built with **React + Vite (TypeScript)**, **Starlette / Uvicorn (WebSockets)**, **MediaPipe Hands (21-point 2-hand skeleton)**, **TensorFlow/Keras**, and **gTTS** speech synthesis.

Supports **Indian Sign Language (ISL)**, **Marathi / Devanagari Sign Language**, and **American Sign Language (ASL)** with instant translation and speech output across **6 languages**: Hindi (`hi`), Marathi (`mr`), Kannada (`kn`), Tamil (`ta`), Telugu (`te`), and English India (`en`).

---

## Key Features

- **3 Separated Live Recognition Modes** *(zero cross-mode collisions)*
  - **`Letters` (`mode = "letters"`):** Masks and renormalizes the static classifier strictly to letter classes (`A–Z` for ISL/ASL, 43 Devanagari characters for Marathi). Includes an inline **Letter Sign Guide** with photos, **`1H`/`2H` skeleton badges**, and exact cues right below the camera.
  - **`Numbers` (`mode = "numbers"`):** Masks the ISL static classifier strictly to digits (`1–9`), **plus real-time geometric `0` (closed `O`-ring, 1H) and `10` (both open palms, 2H)** with skeleton guide cards (`0.jpg`, `10.jpg`) and click-to-add support (`0–10` translated in all 6 languages).
  - **`Words` (`mode = "dynamic"`):** Instant 21-point geometric detector ([`src/simple_gestures.py`](src/simple_gestures.py)) for **19 presentation-ready Easy Words** — **zero 30-frame buffer wait**, handedness- and mirror-invariant, including **dynamic beckoning `COME_HERE`** (4 fingers folding/unfolding with thumb still), **`GOOD` = Thumbs UP**, **`BAD` = Thumbs DOWN**, **`OK` = `L`-shape**, **`HOME` = acute-angle roof (`/\`)**, and **`PLEASED` = Namaste (`||`)**. *(Legacy 9-word GRU model stays preserved under `mode = "dynamic_ml"`.)*
- **Real-Time 21-Point Hand Skeleton Overlay:** Draws crisp emerald (**hand 1**) and sky-blue (**hand 2**) 21-joint MediaPipe skeletons and bounding boxes directly over the mirrored webcam feed.
- **Low-Latency Streaming Pipeline:** Single-in-flight WebSocket backpressure (`requestAnimationFrame`), reused `320×240` JPEG capture canvas, `asyncio.to_thread` frame processing, pre-warmed models, **Keras 3 → TF 2.15 fallback weight loader**, and fast inference runners (`numpy-fast` MLP & `tf-compiled` CNN+GRU).
- **Multilingual Translation & Voice Output:** Phrase-first sentence translation + fallback dictionary + optional Google Translate fallback for fingerspelled words, paired with cached **gTTS MP3** speech synthesis and auto-speak toggle.
- **Built-in Evaluation & Dataset Dashboards:** Interactive tabs showing test accuracy, latency, training curves, confusion matrices, and per-class sample distributions.
- **Local Auth & Quick Sign Pad:** PBKDF2-salted local user accounts (`data/users.json`) plus one-click sign pads to demo or build sentences directly.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React + Vite + TypeScript)"]
        CAM["Webcam 320x240 JPEG<br/>(single-in-flight rAF)"]
        OVR["21-Point Skeleton Overlay<br/>(Emerald 1H / Sky Blue 2H)"]
        UI["Mode Pills: Letters | Numbers | Words<br/>Sign Reference Guides & Quick Sign Pad"]
        TTS_PLAY["Audio Player<br/>(/api/tts MP3)"]
    end

    subgraph Backend["Backend (Starlette + Uvicorn :8501)"]
        WS["WebSocket /ws/recognize<br/>(asyncio.to_thread)"]
        TRK["MediaPipe HandTracker<br/>(2 hands, 131-D features)"]
        ROUTER{"Mode Router"}
        LM["Letters Mode<br/>Masked Softmax (A-Z / Devanagari)<br/>numpy-fast MLP"]
        NM["Numbers Mode (0-10)<br/>Masked Softmax (1-9) +<br/>Geometric 0 (O-ring) & 10 (5+5)"]
        WM["Words Mode (19 Easy Words)<br/>Geometric Pose +<br/>Dynamic COME_HERE"]
        DM["Legacy dynamic_ml<br/>30-frame 1D-CNN + GRU"]
        SMOOTH["PredictionSmoother<br/>(EMA + Dwell Hold + Cooldown)"]
        I18N["src/i18n.py<br/>hi · mr · kn · ta · te · en"]
        GTTS["src/speech.py<br/>Cached gTTS MP3"]
    end

    CAM -- "base64 frame + config" --> WS
    WS --> TRK
    TRK -- "131-D vector + 2D landmarks" --> ROUTER
    ROUTER -- "letters" --> LM
    ROUTER -- "numbers" --> NM
    ROUTER -- "dynamic" --> WM
    ROUTER -- "dynamic_ml" --> DM
    LM & NM & WM & DM --> SMOOTH
    SMOOTH --> I18N
    I18N -- "landmarks + top_k + translated" --> WS
    WS --> OVR
    WS --> UI
    UI -- "committed text" --> GTTS
    GTTS --> TTS_PLAY
```

### Feature Engineering (`131-D` Canonical Vector)

Each frame extracted by [`src/tracker.py`](src/tracker.py) builds a position-, scale-, and handedness-invariant `float32` vector:
- `0..62` — Hand slot 0 (`21 × 3` wrist-relative, palm-scale normalized coords; sorted left-to-right when 2 hands are visible)
- `63..125` — Hand slot 1 (`21 × 3`, zero-padded when only 1 hand is detected)
- `126..127` — Presence flags (`left_present`, `right_present`)
- `128..130` — Normalized inter-wrist delta `(dx, dy, dz)`

### Mode Masking (Why Separating Letters & Numbers Works)

For a static classifier producing softmax probabilities `p` over `A–Z` + `1–9`, constrained decoding masks logits outside the selected subset `M` (`letters` or `numbers`), which is mathematically equivalent to renormalizing over `M`:

$$P(y = i \mid y \in M) = \frac{p_i}{\sum_{j \in M} p_j}$$

This eliminates cross-category collisions such as `2` vs `V`, `6` vs `W`, `1` vs `I`/`L`, and `9` vs `F`.

---

## Model Evaluation Summary

| Sign Language | Model | Classes | Test Samples | Test Accuracy | Recorded Baseline Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ISL** | Static MLP (`models/static_model.keras`) | 35 (`1–9`, `A–Z`) | 1,838 | **99.62%** | 3.77 ms *(~0.4 ms numpy-fast)* |
| **ISL** *(legacy `dynamic_ml`)* | 1D-CNN + GRU (`models/dynamic_model.keras`) | 9 words | 29 | **100.0%** | 38.74 ms *(~1.95 ms tf-compiled)* |
| **Marathi / Devanagari SL** | Static MLP (`models/marathi/static_model.keras`) | 43 chars | 1,290 | **99.46%** | 4.60 ms |
| **ASL** | Static MLP (`models/asl/static_model.keras`) | 26 (`A–Z`) | 975 | **95.08%** | 4.04 ms |

> Full curves, confusion matrices, and JSON reports live in [`results/`](results/). See [`SIGN_GUIDE.md`](SIGN_GUIDE.md) for every hand sign reference.

---

## Easy Words Quick Reference (19 Collision-Free Gestures)

| Word | Hands | Gesture | Word | Hands | Gesture |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`HELLO`** | 1 | Open palm (5 spread) | **`FOOD`** | 1 | 3 fingers up |
| **`THANK_YOU`** | 1 | Peace sign (`V`) | **`SORRY`** | 1 | 4 fingers up (thumb in) |
| **`GOOD`** | 1 | **Thumbs UP** | **`HAPPY`** | 1 | Rock-on (index + pinky) |
| **`BAD`** | 1 | **Thumbs DOWN** | **`YES`** | 1 | Pinky finger only |
| **`OK`** | 1 | **`L`-shape** (thumb + index) | **`STOP`** | 1 | Upright closed fist |
| **`ALRIGHT`** | 1 | OK circle + 3 fingers up | **`PLEASED`** | 2 | Namaste (`\|\|`, parallel palms) |
| **`PLEASE`** | 1 | 1 finger up (index only) | **`NO`** | 2 | Both fists together |
| **`COME_HERE`** | 1 | 4 fingers fold & unfold, thumb still | **`WAIT`** | 2 | Both hands Peace (`V`) |
| **`HELP`** | 1 | ILY (thumb + index + pinky) | **`HOME`** | 2 | Acute-angle roof (`/\`) |
| **`WATER`** | 1 | Call me / Shaka (thumb + pinky) | | | |

---

## Project Structure

```text
ISL-major-project/
├── config.py                    # Central paths, thresholds, model registry & constants
├── server.py                    # Starlette + Uvicorn backend (REST + /ws/recognize + SPA)
├── SIGN_GUIDE.md                # Exact sign guide for Letters, Numbers (0-10) & 19 Easy Words
├── src/
│   ├── tracker.py               # MediaPipe Hands wrapper & 131-D canonical features
│   ├── models.py                # Static MLP, 1D-CNN+GRU, Keras3→TF2.15 loader & fast runners
│   ├── simple_gestures.py       # 19 Easy Words geometric detector + 0/10 digit detector
│   ├── smoother.py              # EMA PredictionSmoother, SequenceBuffer & SentenceBuilder
│   ├── dataset.py               # .npy I/O, augmentation & Kaggle image importer
│   ├── i18n.py                  # Phrase/word/digit translations (hi, mr, kn, ta, te, en)
│   └── speech.py                # gTTS MP3 synthesis (web) + pyttsx3 worker (desktop)
├── frontend/                    # React + Vite + TypeScript UI
│   ├── public/guides/{isl,asl,marathi}/  # Visual reference cards (incl. 0.jpg & 10.jpg)
│   └── src/
│       ├── pages/StudioPage.tsx # Live studio, skeleton canvas, mode pills & sign guides
│       ├── components/studio/   # EvaluationView & DatasetView
│       ├── lib/api.ts           # API & TTS helpers
│       └── types.ts             # Shared TypeScript interfaces
├── models/                      # Trained .keras & .tflite models + label JSON maps
├── results/                     # Metrics JSON, training curves & confusion matrices
├── scripts/                     # collect_data.py, train_static.py, train_dynamic.py, run_app.py
├── tests/
│   ├── test_modes.py            # Letters/Numbers masking + 0/10 geometric & i18n tests
│   ├── test_simple_gestures.py  # All 19 Easy Words (normal, mirrored & non-collision tests)
│   ├── test_pipeline.py         # Features, smoother, buffer, augmentation & dataset tests
│   └── test_translation.py      # Multilingual phrase translation & gTTS MP3 tests
└── app_ui.py                    # Legacy Streamlit interface
```

---

## Quick Start

### Prerequisites
- **Python 3.10** (with `tensorflow 2.15`, `mediapipe 0.10.21`, `opencv-contrib-python`, `starlette`, `uvicorn`, `gTTS`, `pytest`)
- **Node.js 18+** & `npm`

### 1. Build the Frontend
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 2. Run the SignBridge Web App
```powershell
python server.py
```
Open **`http://localhost:8501`**, allow camera access, and select **`Letters`**, **`Numbers` (`0–10`)**, or **`Words` (`19 gestures`)**.

### 3. Run Automated Tests
```powershell
pytest -v
```
*(All **63 tests** verify feature invariance, mode masking, `0`/`10` detection, all 19 Easy Words mirrored & collision-free, 6-language translation, and TTS synthesis.)*

### 4. Training & Legacy Runners (Optional)
```powershell
# Desktop OpenCV runner
python scripts/run_app.py

# Collect data & retrain models
python scripts/collect_data.py --mode static --label A --samples 100
python scripts/train_static.py --tflite
python scripts/train_dynamic.py --tflite

# Legacy Streamlit UI
streamlit run app_ui.py
```

### API Endpoints

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/ws/recognize` | `WS` | Real-time frame inference (`mode`: `letters`, `numbers`, `dynamic`, `static`, `dynamic_ml`, `auto`) |
| `/api/overview` | `GET` | Sign languages, `has_letters`/`has_numbers`, label lists, output languages & metrics |
| `/api/evaluation` | `GET` | Per-model accuracy, latency, curves & confusion matrix URLs |
| `/api/dataset` | `GET` | Class sample distributions |
| `/api/translate` | `POST` | Phrase/sentence translation into selected Indic/English language |
| `/api/tts` | `GET` | Cached MP3 speech synthesis (`?text=...&lang=hi`) |
| `/api/auth/register`, `/api/auth/login` | `POST` | Local PBKDF2-salted user authentication |
