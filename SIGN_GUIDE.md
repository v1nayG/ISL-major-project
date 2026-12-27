# SignBridge — Exact ISL Sign Guide (Based on Trained ML Models)

This guide lists **only** the exact signs that are actually coded and trained in the current `main` branch models (`b4ad32f`). If you perform signs outside these tables (or American Sign Language one-handed shapes for letters that ISL signs with two hands), the model will misclassify them.

> **Check the live skeleton overlay first:**
> - **1-hand signs** → only 1 skeleton (emerald) should be visible.
> - **2-hand signs** → **both** hands (emerald + sky blue) must stay clearly visible inside the camera frame.

All visual reference photos are stored locally in [`frontend/public/guides/isl/`](frontend/public/guides/isl/).

---

## 1. Letters Mode (`mode = "letters"`) & Numbers Mode (`mode = "numbers"`)

**Separated modes (`server.py` + `StudioPage.tsx`):**
- **`Letters` mode (`mode = "letters"`):** Filters the static model output strictly to letters only (**26 classes `A`–`Z`** for ISL/ASL, **43 Devanagari chars** for Marathi) and renormalizes probabilities across letter classes only.
- **`Numbers` mode (`mode = "numbers"`):** Filters the ISL static model output strictly to digits only (**9 classes `1`–`9`**) and renormalizes probabilities across digit classes only — preventing collisions with `I`, `V`, `W`, `F`, `L`, `O`.
- **Confidence threshold:** `>= 0.65` (`65%`, adjustable via **Tuning** slider).
- **Smoothing (`EMA_ALPHA`):** `0.55`.
- **Hold to commit (`DWELL_SECONDS`):** `0.45 s` steady hold.
- **Cooldown:** `0.85 s` before the exact same sign can repeat.
- **Output behavior:**
  - Letters **`A`–`Z`** join directly when fingerspelling.
  - Digits **`1`–`9`** join directly as numbers and translate when spoken.
  - Legacy combined `mode = "static"` and `mode = "auto"` remain supported by the backend API.

### A–Z Alphabets (Exact Hand Shapes From Training Images)

| Letter | Hands | Reference | Exact Hand Shape to Do | Output | Test F1 |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **A** | **2** | [A.jpg](frontend/public/guides/isl/A.jpg) | Both closed fists angled inward; **both thumb tips touch** at the top like a tent (`/\`) | `A` | 100% |
| **B** | **2** | [B.jpg](frontend/public/guides/isl/B.jpg) | Both hands curved into matching half-rings facing each other, fingertips & thumb tips touching (`OO`) | `B` | 99% |
| **C** | **1** | [C.jpg](frontend/public/guides/isl/C.jpg) | One hand turned sideways forming a **C** (thumb bottom, curled index/fingers top) | `C` | 95% |
| **D** | **2** | [D.jpg](frontend/public/guides/isl/D.jpg) | One hand holds **index straight up**; other hand forms a curved **C** touching tip and base | `D` | 100% |
| **E** | **2** | [E.jpg](frontend/public/guides/isl/E.jpg) | One hand forms a sideways **C**; other hand points **index finger horizontally** into the middle | `E` | 100% |
| **F** | **2** | [F.jpg](frontend/public/guides/isl/F.jpg) | One hand extends **index + middle horizontally**; other places **index + middle vertically across them** | `F` | 100% |
| **G** | **2** | [G.jpg](frontend/public/guides/isl/G.jpg) | Two closed **fists stacked vertically**, knuckles facing forward | `G` | 100% |
| **H** | **2** | [H.jpg](frontend/public/guides/isl/H.jpg) | One **flat palm vertical** facing camera; other **flat hand horizontal** laid across it | `H` | 100% |
| **I** | **1** | [I.jpg](frontend/public/guides/isl/I.jpg) | Closed fist with **index finger pointing diagonally upward** *(NOT pinky!)* | `I` | 100% |
| **J** | **2** | [J.jpg](frontend/public/guides/isl/J.jpg) | One hand makes sideways **L-shape** (thumb up, index across); other **index touches thumb tip** | `J` | 100% |
| **K** | **2** | [K.jpg](frontend/public/guides/isl/K.jpg) | One hand holds **index straight up**; other curves **index down like a hook** touching upper shaft | `K` | 100% |
| **L** | **1** | [L.jpg](frontend/public/guides/isl/L.jpg) | Open palm facing camera: **index up**, **thumb straight out to side** (`L`), rest curled | `L` | 100% |
| **M** | **2** | [M.jpg](frontend/public/guides/isl/M.jpg) | One **flat hand horizontal** (back facing camera) across **3 fingers pointed up** on other hand | `M` | 100% |
| **N** | **2** | [N.jpg](frontend/public/guides/isl/N.jpg) | One **flat hand horizontal** (palm facing camera) across **2 fingers pointed up** on other hand | `N` | 100% |
| **O** | **1** | [O.jpg](frontend/public/guides/isl/O.jpg) | One hand side-on curving **all fingers and thumb tips together** into a closed circle (`O`) | `O` | 95% |
| **P** | **2** | [P.jpg](frontend/public/guides/isl/P.jpg) | One hand holds **index straight up**; other pinches **index + thumb** touching top of straight index | `P` | 100% |
| **Q** | **2** | [Q.jpg](frontend/public/guides/isl/Q.jpg) | One hand makes small **O/pinch loop**; other points **index diagonally into the pinch** | `Q` | 99% |
| **R** | **2** | [R.jpg](frontend/public/guides/isl/R.jpg) | One **flat palm horizontal** facing camera; other **index pointing up** against middle of palm | `R` | 100% |
| **S** | **2** | [S.jpg](frontend/public/guides/isl/S.jpg) | Two fists stacked diagonally with **fingers hooking/interlocking** at center | `S` | 99% |
| **T** | **2** | [T.jpg](frontend/public/guides/isl/T.jpg) | One hand holds **index straight up**; other extends **index horizontally** touching top tip (`T`) | `T` | 100% |
| **U** | **1** | [U.jpg](frontend/public/guides/isl/U.jpg) | Fist with **back of hand facing camera**, **thumb and pinky extended up** | `U` | 100% |
| **V** | **1** | [V.jpg](frontend/public/guides/isl/V.jpg) | **Index and middle fingers raised in a V** (back of hand facing camera) | `V` | 100% |
| **W** | **2** | [W.jpg](frontend/public/guides/isl/W.jpg) | **Both hands clasped/interlocked together**, fingers weaving across each other | `W` | 100% |
| **X** | **2** | [X.jpg](frontend/public/guides/isl/X.jpg) | Two fists with **both index fingers crossed** at the middle (`X`) | `X` | 100% |
| **Y** | **2** | [Y.jpg](frontend/public/guides/isl/Y.jpg) | One hand makes wide **L/thumb-index fork**; other **index points into the crook/base** | `Y` | 100% |
| **Z** | **2** | [Z.jpg](frontend/public/guides/isl/Z.jpg) | One **flat hand upright** (side-on); other **flat hand horizontal**, tips touching lower side | `Z` | 100% |

### 0–10 Digits (All Single-Hand except `10`)

| Digit | Reference | Hand Shape | Hindi (`hi`) | Marathi (`mr`) | Kannada (`kn`) | Tamil (`ta`) | Telugu (`te`) | English (`en`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | [0.jpg](frontend/public/guides/isl/0.jpg) | **Closed O-ring** (1 hand, fingertips meeting thumb tip; geometric detector) | शून्य | शून्य | ಸೊನ್ನೆ | பூஜ்யம் | సున్నా | `0` |
| **1** | [1.jpg](frontend/public/guides/isl/1.jpg) | Index finger straight up (palm facing camera) | एक | एक | ಒಂದು | ஒன்று | ఒకటి | `1` |
| **2** | [2.jpg](frontend/public/guides/isl/2.jpg) | Index + middle fingers up in V (palm facing camera) | दो | दोन | ಎರಡು | இரண்டு | రెండు | `2` |
| **3** | [3.jpg](frontend/public/guides/isl/3.jpg) | Index + middle + ring fingers up (palm facing camera) | तीन | तीन | ಮೂರು | மூன்று | మూడు | `3` |
| **4** | [4.jpg](frontend/public/guides/isl/4.jpg) | Four fingers up, thumb folded across palm | चार | चार | ನಾಲ್ಕು | நான்கு | నాలుగు | `4` |
| **5** | [5.jpg](frontend/public/guides/isl/5.jpg) | All 5 fingers spread wide (open palm facing camera) | पाँच | पाच | ಐದು | ஐந்து | అయిదు | `5` |
| **6** | [6.jpg](frontend/public/guides/isl/6.jpg) | Fist with **pinky finger straight up** (palm facing camera) | छह | सहा | ಆರು | ஆறு | ఆరు | `6` |
| **7** | [7.jpg](frontend/public/guides/isl/7.jpg) | Sideways fist with **index curved like a hook** | सात | सात | ಏಳು | ஏழு | ఏడు | `7` |
| **8** | [8.jpg](frontend/public/guides/isl/8.jpg) | Open palm matching `8.jpg` (thumb + middle + ring raised) | आठ | आठ | ಎಂಟು | எட்டு | ఎనిమిది | `8` |
| **9** | [9.jpg](frontend/public/guides/isl/9.jpg) | Sideways fist with **thumb pointing down-left** | नौ | नऊ | ಒಂಬತ್ತು | ஒன்பது | తొమ్మిది | `9` |
| **10** | [10.jpg](frontend/public/guides/isl/10.jpg) | **Both open palms up** (2 hands, 5+5 fingers; geometric detector) | दस | दहा | ಹತ್ತು | பத்து | పది | `10` |

---

## 2. Words Mode (`mode = "dynamic"`) — 19 Collision-Free Easy Gestures

Words mode now runs our **instant 21-point geometric detector** (`src/simple_gestures.py`) — zero 30-frame buffer waiting, works with left or right hand, mirrored or unflipped, and translates + speaks across all 6 languages (`hi`, `mr`, `kn`, `ta`, `te`, `en`).

| # | Word | Hand(s) | Exact Gesture | Non-Collision / Tip | Hindi (`hi`) | Marathi (`mr`) | Kannada (`kn`) | Tamil (`ta`) | Telugu (`te`) |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **`HELLO`** | 1 | Open palm (all 5 spread) | Thumb out wide | नमस्ते | नमस्कार | ನಮಸ್ಕಾರ | வணக்கம் | నమస్కారం |
| 2 | **`THANK_YOU`** | 1 | Peace sign (`V`) | Index + middle up only | धन्यवाद | धन्यवाद | ಧನ್ಯವಾದಗಳು | நன்றி | ధన్యవాదాలు |
| 3 | **`GOOD`** | 1 | **Thumbs UP** | Point thumb clearly up above knuckles | अच्छा | चांगले | ಒಳ್ಳೆಯದು | நல்லது | మంచిది |
| 4 | **`BAD`** | 1 | **Thumbs DOWN** | Point thumb clearly down below knuckles | बुरा | वाईट | ಕೆಟ್ಟದು | கெட்டது | చెడ్డది |
| 5 | **`OK`** | 1 | **`L`-shape** | Thumb + index up (swapped with `GOOD`) | ठीक है | ठीक आहे | ಸರಿ | சரி | సరే |
| 6 | **`ALRIGHT`** | 1 | **OK circle** | Thumb + index touching, other 3 up | ठीक है | ठीक आहे | ಸರಿ | சரி | సరే |
| 7 | **`PLEASE`** | 1 | **1 finger up** | Index only, thumb tucked in | कृपया | कृपया | ದಯವಿಟ್ಟು | தயவுசெய்து | దయచేసి |
| 8 | **`COME_HERE`** | 1 | **Beckoning wave** | **4 fingers fold & unfold together, thumb still** | यहाँ आइए | इथे या | ಇಲ್ಲಿ ಬನ್ನಿ | இங்கே வாருங்கள் | ఇక్కడికి రండి |
| 9 | **`HELP`** | 1 | **ILY** | Thumb + index + pinky up | मदद | मदत | ಸಹಾಯ | உதவி | సహాయం |
| 10 | **`WATER`** | 1 | **Call me / Shaka** | Thumb + pinky up | पानी | पाणी | ನೀರು | தண்ணீர் | నీరు |
| 11 | **`FOOD`** | 1 | **3 fingers up** | Index + middle + ring up | खाना | जेवण | ಊಟ | உணவு | ఆహారం |
| 12 | **`SORRY`** | 1 | **4 fingers up** | Thumb tucked across palm | माफ़ कीजिए | माफ करा | ಕ್ಷಮಿಸಿ | மன்னிக்கவும் | క్షమించండి |
| 13 | **`HAPPY`** | 1 | **Rock-on** | Index + pinky up, thumb tucked | खुश | आनंदी | ಸಂತೋಷ | மகிழ்ச்சி | సంతోషం |
| 14 | **`YES`** | 1 | **Pinky only** | Only pinky extended | हाँ | हो | ಹೌದು | ஆம் | అవును |
| 15 | **`STOP`** | 1 | **Closed fist** | Keep fist **upright** (knuckles above wrist) | रुकिए | थांबा | ನಿಲ್ಲಿಸಿ | நிறுத்து | ఆపండి |
| 16 | **`PLEASED`** | **2** | **Namaste (`\|\|`)** | Parallel vertical hands (`< 28°`), wrists & palms pressed close | मिलकर खुशी हुई | भेटून आनंद झाला | ಸಂತೋಷವಾಯಿತು | மகிழ்ச்சி | సంతోషం |
| 17 | **`NO`** | **2** | **Both fists together** | Both upright closed fists close together | नहीं | नाही | ಇಲ್ಲ | இல்லை | కాదు |
| 18 | **`WAIT`** | **2** | **Both Peace (`V`)** | Both hands showing 2 fingers | रुकिए | थांबा | ನಿರೀಕ್ಷಿಸಿ | காத்திருங்கள் | ఆగండి |
| 19 | **`HOME`** | **2** | **Acute-angle Roof (`/\`)** | **Both hands tilted inward (`25°–125°` apex), fingertips touching above, wrists apart below** | घर | घर | ಮನೆ | வீடு | ఇల్లు |

> **Built-in collision guards:**
> - **`GOOD` (thumbs UP) vs `BAD` (thumbs DOWN) vs `STOP` vs `OK` (`L`-shape):** `GOOD` requires thumb clearly above knuckles; `BAD` requires thumb clearly below knuckles; `STOP` requires an upright fist with thumb tucked; `OK` uses an **`L`-shape** (thumb + index up).
> - **`HOME` vs `PLEASED`:** `HOME` checks first for true acute-angle roof geometry (both hands angled inward `25°–125°`, fingertips close at top apex, wrists wider apart below); `PLEASED` requires parallel vertical Namaste (`< 28°`, both wrists AND palms close together).
> - **`STOP` vs `BAD`:** `BAD` requires a strict downward thumb below the knuckles; `STOP` requires an upright fist with knuckles above the wrist.

*(The legacy 9-word GRU model `models/dynamic_model.keras` is still preserved in the repo for reference under `mode = "dynamic_ml"`.)*
