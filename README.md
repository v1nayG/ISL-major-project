# Real-Time Indian Sign Language (ISL) Detection and Recognition

**REVA University — Major Project (B.Tech CSE)**
Real-time ISL detection and recognition using Computer Vision (**OpenCV + MediaPipe**) and Deep Learning (**TensorFlow/Keras**), with dwell-time prediction smoothing, sentence building, and non-blocking offline speech (**pyttsx3**).

---

## Architecture

- **`config.py`** — Single source of truth for paths, thresholds, labels, seeds, and model settings.
- **`src/tracker.py`** — MediaPipe Hands wrapper (`max_num_hands=2`) with brief overlap carry-over + **131-D wrist-relative, palm-scale normalized features** (`2×21×3` landmarks + 2 hand-presence flags + 3 normalized inter-wrist delta coords).
- **`src/dataset.py`** — Landmark `.npy` loader/saver, training-only augmentation (rotation, scale jitter, Gaussian noise, mirror + hand swap, temporal speed warp), and **image-folder importer** for public Kaggle ISL datasets.
- **`src/models.py`** — Compact **Static MLP** (`131 → 128 → 64 → N`), lightweight **Dynamic 1D-CNN + GRU** (`30×131 → N`), latency benchmarking, TFLite export, and automatic evaluation plots (`curves.png`, `confusion_matrix.png`, `metrics.json`).
- **`src/smoother.py`** — EMA probability smoothing, confidence threshold, **dwell-time commit bar** (prevents flicker/repeats), `SequenceBuffer` with hand-loss auto-reset + motion-energy gate, and `SentenceBuilder`.
- **`src/speech.py`** — Non-blocking background `pyttsx3` TTS worker thread.

---

## Quick Start (PowerShell)

### 1. Activate the dedicated environment
```powershell
C:\Users\prana\Miniconda3\Scripts\conda.exe activate isl_project
cd "c:\Users\prana\OneDrive\Documents\Desktop\Major project\isl_recognition"
```

### 2. Test webcam hand tracking immediately (no model needed)
```powershell
python scripts/run_app.py --track-only
```

### 3. Collect training data (auto-burst webcam recorder)
```powershell
# Static alphabets & digits (press SPACE to auto-capture 100 samples after 2s countdown)
python scripts/collect_data.py --mode static --label A --samples 100
python scripts/collect_data.py --mode static --label B --samples 100
python scripts/collect_data.py --mode static --label 5 --samples 100

# Or import a public Kaggle ISL static image dataset (<class>/<image> folders)
python scripts/collect_data.py --import-images "C:\path\to\isl_images" --max-per-class 200

# Dynamic word signs (records 30-frame clips)
python scripts/collect_data.py --mode dynamic --label HELLO --clips 30
python scripts/collect_data.py --mode dynamic --label THANK_YOU --clips 30
```

### 4. Train & evaluate models
```powershell
# Static MLP (~10–30s on CPU) -> saves models/static_model.keras & results/static_*.png
python scripts/train_static.py --tflite

# Dynamic 1D-CNN + GRU (~20–60s on CPU) -> saves models/dynamic_model.keras & results/dynamic_*.png
python scripts/train_dynamic.py --tflite
```

### 5. Run the real-time app
```powershell
# Fast OpenCV window (static + dynamic + sentence builder + TTS)
python scripts/run_app.py

# SignBridge Web UI (React + affectUI + 21st.dev frontend served by Starlette/Uvicorn)
cd frontend && npm install && npm run build && cd ..
python server.py

# Legacy Streamlit UI
streamlit run app_ui.py
```

**Keyboard controls (OpenCV window):**
- `SPACE`: add space | `BACKSPACE`: delete last char | `C`: clear sentence
- `S`: speak sentence | `M`: switch Static ↔ Dynamic mode | `Q`: quit

### 6. Run automated tests
```powershell
pytest -v
```
