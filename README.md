# RoomPulse

RoomPulse recognises what a person in a room is doing from the WiFi signal that is already
there: four postures (**sitting, standing, walking, lying**) from the channel state information
of a single ESP32-S3 link, with no camera, no wearable and no deep learning. On top of the
classifier sits a decision layer that is allowed to say "I don't know" instead of guessing,
because a recogniser that always answers is not a system that can act on an answer.

**Live web app:** https://youssif-h2005.github.io/RoomPulse/

Course project, December 2026, by **[Youssif Elkomy](https://github.com/youssif-h2005)**. The
measurements analysed here come from a public dataset released by its author, not recorded for
this project; the small hardware capture in this repository is my own.

---

## The problem

A camera in a bedroom, a bathroom or a care-home room is the reason many people refuse to have
one installed, and no consent form fully removes that. A WiFi link is already in the room, and
its channel state information (the complex gain the receiver measures for each OFDM subcarrier)
is the superposition of every path the signal took. A body absorbs, reflects and scatters those
paths, so when the body moves the CSI changes in a way that depends on what the body is doing.
Nothing is photographed, the hardware is a cheap microcontroller, and it works in the dark.

## The capture: one ESP32-S3 link

| | |
|---|---|
| Hardware | one ESP32-S3 board joined to a router, Espressif's `esp-csi` receive example |
| Frames | `CSI_DATA` lines, 192 subcarriers per packet as 384 interleaved I/Q integers |
| Rate | about 19.8 packets per second |
| Own captures | two sessions on an ESP32-S3 rig built for this project: 6,481 frames of an empty room, and a shorter session of 938 frames exported to `docs/sample_capture.csv` (939 rows, 25 columns, raw I/Q bytes in the last column) |

The own captures prove that the receive and export path works end to end. They are **not** used
for any reported result: they are unlabelled single sessions, and an empty room is not one of the
four classes, so there is nothing to score them against. Labelling a capture by activity and
repeating the grouped evaluation on it is future work.

## The dataset

| | |
|---|---|
| Dataset | ESP32-S3 WiFi CSI Human Activity Dataset (2025), Bl4ckd09 (`imPiglet`), CC-BY-4.0 |
| Contents | 80 CSV recordings, 20 per class, four classes: `sitting`, `standing`, `walking`, `lying` |
| Size | about 42 MB, 80 files of 329 KB to 772 KB |
| Session | one subject, one room, one board, one session on 29 July 2025, no subject identifier in the files |
| Totals | 34,630 packets, 3,347 windows of 20 packets at 50% overlap, 384 features per window |

The notebook downloads the dataset on first run, so nothing large is stored in this repository.

## The model

Each packet's complex CSI becomes subcarrier amplitudes. The stream is cut into 20-packet
windows (about one second) with 50% overlap, and each window is reduced to 384 features: the mean
and standard deviation of every subcarrier. Five classifiers are compared under **grouped 5-fold
cross-validation on the recording id**, so every window is scored by a model that never saw its
own recording, which is the strongest protocol available when the dataset publishes no subject
identifier and consecutive windows overlap.

| Model | Accuracy (mean ± std) | Macro F1 (mean ± std) |
| --- | --- | --- |
| **Logistic regression** | **0.9236 ± 0.0545** | **0.9185 ± 0.0564** |
| SVM (RBF) | 0.9035 ± 0.0381 | 0.8950 ± 0.0344 |
| Random forest | 0.9020 ± 0.0343 | 0.8930 ± 0.0377 |
| MLP (128) | 0.8973 ± 0.0594 | 0.8901 ± 0.0584 |
| KNN (k=15) | 0.8653 ± 0.0446 | 0.8546 ± 0.0412 |

Chance is 0.25. Logistic regression wins and reaches **0.9235 accuracy on the pooled out-of-fold
predictions (3,091 of 3,347 windows) with macro F1 0.9171**. Standing and walking account for 144
of the 256 errors; a t-SNE embedding shows why, their mean amplitude spectra are almost identical
and the decision rests on the fluctuation term.

## The decision layer

The classifier is not used raw. A decision is issued only when **N consecutive windows agree** and
the smallest of their probabilities clears a threshold **tau**; otherwise the layer abstains and a
bounded check takes over. Both controls are swept on the same out-of-fold probabilities, and the
operating point is chosen against a stated cost model.

| | At the chosen operating point | With no decision layer |
| --- | --- | --- |
| Setting | N = 5, tau = 0.70 | — |
| Coverage | 0.844 (2,554 of 3,027 windows get a decision) | 1.0 |
| Accuracy on decided windows | **0.975** | 0.9235 |
| False alarms | 63 of 2,554 = **2.5%** | 7.2% |
| Abstention rate | 15.6% | 0 |
| Expected cost per window | **0.385** | 0.792 |

The cost model prices a missed event at 10, a false alarm at 1, a wrong confident decision at 11
because it is both, and an abstention at 1 because it falls back to a bounded check. That ten-to-one
ratio is an **assumption, not a measurement**, and the notebook reports how the operating point
moves when it changes: at 1 : 1 the cheapest setting is N = 2, tau = 0.50; at 20 : 1 it is
N = 5, tau = 0.95.

## The web app (`docs/`)

Plain HTML, CSS and JavaScript served as static files: no server, no Python packages, no API keys,
no account. Every number on the page is computed in the browser from the saved grouped out-of-fold
probabilities, nothing is trained at load time and nothing is typed by hand.

- **Monitor** replays a recording window by window with the decision layer live, showing the
  per-window probabilities next to the verdict and a running tally of decisions and abstentions.
- **Metrics** shows the confusion matrix, per-class scores and the N / tau sweep with its cost model.
- **Your capture** loads an ESP32-S3 CSI csv and runs the same pipeline on it. Illustrative only:
  the model was trained on the public dataset and has never been validated on our hardware.

It is published free on GitHub Pages from the `docs/` folder of this repository.

## The Streamlit dashboard (`dashboard/`)

A local analysis tool over the same saved artifacts: replay a recording, inspect the metrics and
the sweep, or load a capture. It never trains anything. Run it from the `dashboard/` folder:

```
python -m pip install -r requirements.txt
streamlit run app.py
```

## How to run everything

**Web app, on the laptop.** Windows PowerShell, nothing to install:

```
cd app
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

That serves `docs/` on http://127.0.0.1:8000 and opens the browser. `-Lan` also serves it to a
phone on the same WiFi. A plain double-click on `index.html` will not work, because the page loads
its data files with `fetch`, which browsers block on `file://`.

**The whole analysis.** About 70 seconds on a laptop CPU, about 3 minutes on a free Colab CPU:

```
python -m pip install numpy pandas scikit-learn matplotlib requests
jupyter notebook WiFi-Sensing-Notebook.ipynb      # or upload it to Colab
```

Run all. The first cell downloads the 80 CSVs into `csi_data/`; the notebook then cuts the
windows, extracts the features, runs the grouped cross-validation and the decision-layer sweep,
writes `figures/fig1` to `figures/fig6` and rewrites `WiFi-Sensing-Results.md`, so the written
report can be rebuilt from a fresh run without copying numbers by hand. Fixed seed of 0. No API
keys, no GPU, no uploads.

## What is in this repository

| Path | What it is |
| --- | --- |
| `docs/` | the static web app, published on GitHub Pages |
| `WiFi-Sensing-Notebook.ipynb` | the whole analysis, executed end to end, outputs and figures included |
| `WiFi-Sensing-Results.md` | every number the run produced: folds, models, per-class metrics, the full N/tau sweep, the operating point, the sensitivity table |
| `WiFi-CSI-Activity-Recognition-Report.pdf` / `.docx` | the written report, 7 pages |
| `WiFi-CSI-Activity-Recognition-Slides.pdf` / `.pptx` | the deck, 11 slides, speaker notes on every slide |
| `figures/` | every figure in the report and the deck, regenerated by the notebook |
| `dashboard/` | the Streamlit analysis tool, with the saved artifacts it loads |
| `app/` | the launcher for the web app and the script that rebuilds its data |

## Limitations

One subject, one room, one board, one session; the dataset publishes no subject identifier, so a
subject-wise split is impossible and the strongest protocol is a split by recording. The own
hardware capture is unlabelled and was not used for any result. The cost ratio behind the
operating point is assumed, and the sweep shows how much the choice depends on it. The result
shows that the pipeline works, not that it transfers to a new person or a new room.

## Data credit and licence

The dataset is redistributed by download from its author and keeps its own licence, CC-BY-4.0,
which requires attribution: Bl4ckd09, *ESP32-S3 WiFi CSI Human Activity Dataset (2025)*,
CC-BY-4.0, https://huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025. Nothing in this
repository re-licenses it, and any reuse of these figures or numbers should carry the same credit.

The code in this repository is released under the [MIT licence](LICENSE).
