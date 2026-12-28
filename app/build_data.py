"""Build the web app's data files from the saved artifacts.

Reads (never retrains):
    artifacts/replay.npz   grouped 5-fold out-of-fold probabilities, labels, recording ids
    artifacts/model.joblib the fitted StandardScaler + LogisticRegression pipeline
    artifacts/meta.json    environment and headline numbers of the run

Writes, under docs/data/:
    replay.json        per-window probabilities and labels, recording index
    amp/<rec>.json     per-subcarrier mean amplitude of every window of one recording
    class_profile.json mean amplitude profile of each class (for the reference line)
    model.json         scaler and logistic-regression weights, so the browser can score a
                       capture without a server
    provenance.json    artifact hashes, run environment, dataset credit, cost model

Run it once, from this folder, with numpy, scikit-learn and joblib installed:

    python build_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
SITE = HERE.parent / "docs"
DATA = SITE / "data"

PROBA_DECIMALS = 6          # keeps the tau comparison exact against the artifact values
AMP_TENTHS = 10             # amplitudes stored as integer tenths, to keep the payload small


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    for name in ("replay.npz", "model.joblib", "meta.json"):
        if not (ART / name).exists():
            sys.exit(f"missing {ART / name}: copy dashboard/artifacts/ from the submission zip")

    d = np.load(ART / "replay.npz", allow_pickle=False)
    proba = d["proba"].astype(np.float64)
    y = d["y"].astype(str)
    groups = d["groups"].astype(str)
    classes = [str(c) for c in d["classes"]]
    features = d["features"].astype(np.float32)
    window_packets = int(d["window"])
    step_packets = int(d["step"])
    meta = json.loads((ART / "meta.json").read_text())
    model = joblib.load(ART / "model.joblib")

    n_windows, n_classes = proba.shape
    n_sub = features.shape[1] // 2
    y_idx = np.array([classes.index(v) for v in y], dtype=int)

    # ---- recordings, in first-appearance order (the artifact keeps windows in file order)
    recordings = []
    for g in dict.fromkeys(groups.tolist()):
        idx = np.where(groups == g)[0]
        label = int(y_idx[idx[0]])
        if not np.all(y_idx[idx] == label):
            sys.exit(f"recording {g} mixes labels, refusing to write inconsistent data")
        recordings.append({
            "name": g,
            "label": label,
            "labelName": classes[label],
            "start": int(idx[0]),
            "count": int(len(idx)),
        })

    # ---- per-window probabilities
    windows = [
        {"y": int(y_idx[i]), "p": [round(float(v), PROBA_DECIMALS) for v in proba[i]]}
        for i in range(n_windows)
    ]

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "amp").mkdir(exist_ok=True)

    replay = {
        "classes": classes,
        "windowPackets": window_packets,
        "stepPackets": step_packets,
        "subcarriers": n_sub,
        "recordings": recordings,
        "windows": windows,
    }
    (DATA / "replay.json").write_text(json.dumps(replay, separators=(",", ":")))

    # ---- per-recording subcarrier profiles, one small file per recording
    fluct = features[:, n_sub:].mean(axis=1)      # mean per-subcarrier fluctuation of a window
    for rec in recordings:
        a = rec["start"]
        b = a + rec["count"]
        mean_profile = np.rint(features[a:b, :n_sub] * AMP_TENTHS).astype(int).tolist()
        out = {"name": rec["name"], "mean": mean_profile,
               "fluct": np.rint(fluct[a:b] * AMP_TENTHS).astype(int).tolist()}
        (DATA / "amp" / (rec["name"].replace(".csv", "") + ".json")).write_text(
            json.dumps(out, separators=(",", ":"))
        )

    # ---- class-mean profile, the reference line in the profile chart
    class_profile = {}
    for k, cname in enumerate(classes):
        m = y_idx == k
        class_profile[cname] = {
            "mean": np.rint(features[m, :n_sub].mean(axis=0) * AMP_TENTHS).astype(int).tolist(),
            "fluct": int(round(float(fluct[m].mean()) * AMP_TENTHS)),
        }
    (DATA / "class_profile.json").write_text(json.dumps(class_profile, separators=(",", ":")))

    # ---- model weights for in-browser scoring of an uploaded capture
    scaler, clf = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    model_out = {
        "classes": [str(c) for c in clf.classes_],
        "mean": [round(float(v), 8) for v in scaler.mean_],
        "scale": [round(float(v), 8) for v in scaler.scale_],
        "coef": [[round(float(v), 8) for v in row] for row in clf.coef_],
        "intercept": [round(float(v), 8) for v in clf.intercept_],
        "nFeatures": int(clf.coef_.shape[1]),
    }
    (DATA / "model.json").write_text(json.dumps(model_out, separators=(",", ":")))

    # ---- provenance shown in the app's About panel
    provenance = {
        "builtAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "artifactHashes": {n: sha256(ART / n) for n in ("replay.npz", "model.joblib", "meta.json")},
        "run": {
            "pooledAccuracy": meta["pooled_accuracy"],
            "correct": meta["correct"],
            "windows": meta["windows"],
            "recordings": meta["recordings"],
            "perFoldAccuracy": meta["per_fold_accuracy"],
            "features": meta["features"],
            "windowPackets": meta["window_packets"],
            "stepPackets": meta["step_packets"],
            "environment": meta["environment"],
        },
        "dataset": meta["dataset"],
        "decisionLayer": {
            "nGrid": [1, 2, 3, 5],
            "tauGrid": [round(0.40 + 0.05 * i, 2) for i in range(12)],
            "defaultN": 5,
            "defaultTau": 0.70,
            "scoredWindows": int(sum(max(0, r["count"] - 4) for r in recordings)),
            "costModel": {"correct": 0, "falseAlarm": 1, "missedEvent": 10,
                          "wrongConfident": 11, "abstention": 1,
                          "note": "The 10 : 1 price on a missed event is an assumption, not a "
                                  "measurement; it is the report's stated cost model."},
        },
    }
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2))

    print(f"{n_windows} windows, {len(recordings)} recordings, {n_classes} classes, "
          f"{n_sub} subcarriers")
    print(f"scored windows (position >= 4 in their recording): {provenance['decisionLayer']['scoredWindows']}")
    for p in sorted(DATA.rglob("*.json")):
        print(f"  {p.relative_to(SITE)}  {p.stat().st_size/1024:.0f} kB")


if __name__ == "__main__":
    main()
