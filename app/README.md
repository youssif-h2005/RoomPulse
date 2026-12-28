# RoomPulse

A care-room activity monitor for the WiFi CSI project. One ESP32-S3 link, no camera, no wearable:
four postures recognised from channel state information, and a decision layer that is allowed to
abstain instead of guessing.

This is the hand-built web app that replaces the Streamlit dashboard. Plain HTML, CSS and JavaScript
served as static files, so it needs no server, no Python packages, no API keys and no account.
Every number on the page is computed in the browser from the grouped 5-fold out-of-fold probabilities
of the saved run.

---

## Run it on the laptop (Windows PowerShell)

Unzip the folder, then:

```powershell
cd wifi-care-room
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

That starts Python's built-in web server on <http://127.0.0.1:8000> and opens the browser.
Nothing is installed. Stop it with `Ctrl+C`.

To open the same page on a phone that is on the same WiFi:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Lan
```

The script prints the address to type on the phone (something like `http://192.168.1.7:8000`).

Without the script, the same thing by hand:

```powershell
cd ..\docs
python -m http.server 8000
```

then open <http://127.0.0.1:8000>. If `python` opens the Microsoft Store instead of running, use
`py -3 -m http.server 8000`. A plain double-click on `index.html` will **not** work: the page
loads its data files with `fetch`, and browsers block that on `file://` addresses.

---

## Put it online for free

**Hugging Face Spaces, Static SDK.** Verified against the Spaces docs on 17 December 2026: static
Spaces are served as files without running on compute, are free for everyone, and creating one never
requires a paid plan. (Gradio and Docker Spaces are the ones that now need a paid plan - that is why
this app is a static site and not a FastAPI or Streamlit container.)

1. Create a free account at <https://huggingface.co> (no card).
2. <https://huggingface.co/new-space> → name it `roompulse` → **SDK: Static** → Public → Create.
3. Open the new Space's **Files** tab → **Add file** → **Upload files**, and drag in the **contents**
   of the `site` folder: `index.html`, `README.md`, `sample_capture.csv`, and the `assets/` and `data/`
   folders. Commit.
4. Wait about a minute. The app is at `https://huggingface.co/spaces/<your-username>/roompulse`, and
   the direct URL is `https://<your-username>-roompulse.hf.space`.

`site/README.md` already carries the Space metadata (`sdk: static`, `app_file: index.html`), so the
upload configures the Space by itself. The whole payload is about 2.7 MB, well inside the Hub's limits.

Other free options, if you would rather: **Netlify Drop** (<https://app.netlify.com/drop>, drag the
`site` folder, free, no card) or **GitHub Pages** (push `site` to a repository, Settings → Pages).
I verified the Hugging Face path against its documentation; those two I did not test here.

---

## What is in the folder

| Path | What it is |
|---|---|
| `site/index.html` | the app shell |
| `site/assets/app.css` | the whole visual system: navy surface, gold accent, class colours, phone layout |
| `site/assets/app.js` | replay, decision layer, metrics, capture panel, SVG charts |
| `site/assets/model.js` | the arithmetic: decision rule, sweep, confusion matrix, logistic-regression scoring |
| `site/assets/mark.svg` | the logo mark |
| `site/data/` | everything the page reads: per-window probabilities, per-recording subcarrier profiles, class averages, model weights, provenance |
| `site/sample_capture.csv` | the synthetic 150-packet capture, so the capture panel can be tried without hardware |
| `build_data.py` | rebuilds `site/data/` from `artifacts/` |
| `artifacts/` | the run itself: `replay.npz`, `model.joblib`, `meta.json` |
| `run.ps1` | starts the local server and opens the browser |

## Where the numbers come from

`artifacts/replay.npz` holds the out-of-fold probabilities of the logistic regression, the true label
of every window and its recording id. `build_data.py` copies those probabilities into
`site/data/replay.json` and exports the scaler and the regression weights into `site/data/model.json`.
The browser then does the rest:

- the decision layer (N consecutive agreeing windows, weakest confidence at least tau),
- the sweep over N in {1, 2, 3, 5} and tau from 0.40 to 0.95,
- the cost model (false alarm 1, missed event 10, wrong confident decision 11, abstention 1),
- the confusion matrix and the per-class scores,
- scoring an uploaded capture, with the same features as `export_artifacts.py`.

The page was checked against numpy and scikit-learn on the same artifacts: all 48 sweep settings agree
exactly, pooled accuracy is 3,091 of 3,347 windows, and the browser's probabilities for the sample
capture match scikit-learn to 5e-7.

**If the model changes**, rebuild the data:

```powershell
python -m pip install numpy scikit-learn joblib
python build_data.py
```

The About panel shows the SHA-256 of the three artifacts it was built from, so a stale copy is easy to
spot: compare those hashes with the artifacts you are shipping.

## Limits worth repeating

- One subject, one room, one board, one session. Grouped cross-validation keeps test recordings unseen
  but cannot stand in for a test on a new person.
- The operating point N = 5, tau = 0.70 was chosen on the same out-of-fold windows it is scored on, and
  the 10 : 1 price on a missed event is an assumption, not a measurement.
- Four classes and no empty-room class: the system has never been asked to decide that nobody is there.
- The capture panel is illustrative only. No classifier in this project was trained or validated on our
  own hardware, and the bundled sample capture is synthetic.

Dataset: Bl4ckd09, *ESP32-S3 WiFi CSI Human Activity Dataset (2025)*, CC-BY-4.0,
<https://huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025>.
