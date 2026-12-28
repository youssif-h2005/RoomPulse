"""Build the small artifacts the dashboard needs, from the raw CSVs.

This repeats sections 3 to 9 of WiFi-Sensing-Notebook.ipynb with the same seed and the same
grouped 5-fold split, then writes:

    artifacts/replay.npz   out-of-fold probabilities, true labels, recording ids, window features
    artifacts/model.joblib the same pipeline fitted on every window (used by the own-capture panel)
    artifacts/meta.json    environment and the headline numbers, printed by the app

Run it once, with csi_data/ next to this file (the notebook downloads it):

    python export_artifacts.py --data ../csi_data
"""
import argparse, json, sys, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
WINDOW, STEP = 20, 10


def parse_amplitude(s):
    v = np.array(s.strip().strip('"').strip("[]").split(","), dtype=np.float32)
    if v.size % 2:
        v = v[:-1]
    return np.hypot(v[0::2], v[1::2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "csi_data"))
    args = ap.parse_args()
    data = Path(args.data)
    files = sorted(data.glob("*.csv"))
    if not files:
        sys.exit(f"no CSVs in {data}")

    t0 = time.time()
    X_win, y, groups = [], [], []
    for p in files:
        df = pd.read_csv(p, usecols=["local_timestamp", "data"])
        amp = np.stack([parse_amplitude(s) for s in df["data"]]).astype(np.float32)
        label = p.name.split(".")[0].rstrip("0123456789")
        for start in range(0, len(amp) - WINDOW + 1, STEP):
            X_win.append(amp[start:start + WINDOW])
            y.append(label)
            groups.append(p.name)
    X_win = np.stack(X_win)
    y = np.array(y)
    groups = np.array(groups)
    X = np.concatenate([X_win.mean(axis=1), X_win.std(axis=1)], axis=1)
    print(f"{len(files)} recordings, {X_win.shape[0]} windows, {X.shape[1]} features, {time.time()-t0:.1f}s")

    classes = sorted(set(y))
    proba = np.zeros((len(y), len(classes)))
    per_fold = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=0))
        m.fit(X[tr], y[tr])
        cls = list(m.classes_)
        proba[te] = m.predict_proba(X[te])[:, [cls.index(c) for c in classes]]
        per_fold.append(float((m.predict(X[te]) == y[te]).mean()))

    pred = np.array(classes)[proba.argmax(axis=1)]
    pooled = float((pred == y).mean())
    print("per-fold accuracy:", [round(a, 4) for a in per_fold])
    print(f"pooled out-of-fold accuracy: {pooled:.4f} ({(pred == y).sum()} of {len(y)})")

    final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=0))
    final.fit(X, y)

    ART = HERE / "artifacts"
    ART.mkdir(exist_ok=True)
    np.savez_compressed(
        ART / "replay.npz",
        proba=proba.astype(np.float32),
        y=y.astype("U16"),
        groups=groups.astype("U32"),
        classes=np.array(classes),
        features=X.astype(np.float16),      # 384 features per window, for the window signature chart
        window=np.array(WINDOW), step=np.array(STEP),
    )
    joblib.dump(final, ART / "model.joblib", compress=3)
    meta = {
        "pooled_accuracy": pooled,
        "correct": int((pred == y).sum()),
        "windows": int(len(y)),
        "recordings": int(len(files)),
        "per_fold_accuracy": per_fold,
        "classes": classes,
        "features": int(X.shape[1]),
        "window_packets": WINDOW,
        "step_packets": STEP,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "dataset": "ESP32-S3 WiFi CSI Human Activity Dataset (2025), Bl4ckd09, CC-BY-4.0, "
                   "https://huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025",
    }
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", ART / "replay.npz", ART / "model.joblib", ART / "meta.json")
    print("sizes:", {p.name: f"{p.stat().st_size/1e6:.2f} MB" for p in ART.iterdir()})


if __name__ == "__main__":
    main()
