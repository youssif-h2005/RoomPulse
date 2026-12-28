"""WiFi CSI activity recognition - local dashboard.

Three modes, all driven by the same grouped out-of-fold probabilities:

  Replay       walk the windows of one recording, with the decision layer live
  Metrics      confusion matrix, per-class table, coverage and expected-cost curves
  Own capture  run the pipeline on a CSI export from the ESP32 (illustrative only)

Run it with:  streamlit run app.py

Nothing here trains a model or touches the network. The probabilities and the fitted model are
read from artifacts/, which export_artifacts.py writes from the public dataset.
"""
import io
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

APP_DIR = Path(__file__).resolve().parent
ART = APP_DIR / "artifacts"

NAVY, BLUE, SLATE, BODY = "#14213D", "#2E6DA4", "#5A626E", "#333A45"
GOLD = "#A8873C"
CARD, LIGHT, BORDER, DEEP = "#EEF2F7", "#F7F9FC", "#C9D4E0", "#1F4E79"
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]   # lying, sitting, standing, walking
C_MISS, C_FA = 10.0, 1.0          # illustrative cost assumption, same as the report
C_WRONG, C_ABSTAIN = C_MISS + C_FA, C_FA
N_GRID, TAU_GRID = [1, 2, 3, 5], np.round(np.arange(0.40, 0.9501, 0.05), 2)
DEFAULT_N, DEFAULT_TAU = 5, 0.70

st.set_page_config(page_title="WiFi CSI activity recognition", layout="wide")

st.markdown("""
<style>
  html, body, [class*="css"], [data-testid="stAppViewContainer"] {
      font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #333A45;
  }
  .block-container {padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1200px;}
  [data-testid="stHeader"] {background: transparent;}
  #MainMenu, footer, [data-testid="stAppDeployButton"] {visibility: hidden;}
  [data-testid="stSidebar"] {background: #F7F9FC; border-right: 1px solid #C9D4E0;}
  [data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}
  h1 {color: #14213D; font-size: 1.85rem; font-weight: 700; margin: 0 0 0.15rem 0;}
  h2 {color: #14213D; font-size: 1.15rem; font-weight: 700; margin: 1.1rem 0 0.4rem 0;}
  h3 {color: #14213D; font-size: 0.98rem; font-weight: 700; margin: 0.2rem 0 0.5rem 0;}
  .kicker {color: #A8873C; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.09em;}
  .sub {color: #5A626E; font-size: 0.98rem; margin: 0.1rem 0 0.7rem 0;}
  .rule {border-top: 1px solid #C9D4E0; margin: 0.35rem 0 1.0rem 0;}
  .card {background: #EEF2F7; border-left: 4px solid #2E6DA4; padding: 0.7rem 0.9rem;}
  .card .lab {color: #5A626E; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;}
  .card .big {color: #1F4E79; font-size: 1.55rem; font-weight: 700; line-height: 1.25;}
  .card .note {color: #5A626E; font-size: 0.78rem;}
  .verdict {padding: 0.85rem 1rem; margin-bottom: 0.55rem;}
  .verdict .vlab {font-size: 0.74rem; font-weight: 700; letter-spacing: 0.09em;}
  .verdict .vbig {font-size: 1.5rem; font-weight: 700; line-height: 1.2;}
  .verdict .vnote {font-size: 0.82rem; margin-top: 0.15rem;}
  .yes {background: #E8EFF7; border-left: 4px solid #1F4E79;}
  .yes .vlab, .yes .vbig {color: #1F4E79;} .yes .vnote {color: #333A45;}
  .no  {background: #F2F3F5; border-left: 4px solid #5A626E;}
  .no .vlab, .no .vbig {color: #5A626E;} .no .vnote {color: #333A45;}
  .banner {background: #F7F9FC; border: 1px solid #C9D4E0; border-left: 4px solid #5A626E;
           padding: 0.8rem 1rem; margin-bottom: 1rem;}
  .banner .bt {color: #14213D; font-weight: 700; font-size: 0.92rem;}
  .banner .bb {color: #333A45; font-size: 0.86rem; margin-top: 0.2rem;}
  .foot {color: #5A626E; font-size: 0.76rem; border-top: 1px solid #C9D4E0; padding-top: 0.5rem; margin-top: 1.4rem;}
  table.tbl {border-collapse: collapse; width: 100%; font-size: 0.84rem;}
  table.tbl th {background: #EEF2F7; color: #1B2A41; font-weight: 700; text-align: left;
                padding: 0.32rem 0.5rem; border: 1px solid #C9D4E0;}
  table.tbl td {padding: 0.3rem 0.5rem; border: 1px solid #C9D4E0; color: #333A45;}
  table.tbl td.num {text-align: right; font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_replay():
    d = np.load(ART / "replay.npz", allow_pickle=False)
    return {
        "proba": d["proba"].astype(np.float64),
        "y": d["y"].astype(str),
        "groups": d["groups"].astype(str),
        "classes": [str(c) for c in d["classes"]],
        "features": d["features"].astype(np.float32),
        "window": int(d["window"]),
        "step": int(d["step"]),
    }


@st.cache_data(show_spinner=False)
def load_meta():
    return json.loads((ART / "meta.json").read_text())


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(ART / "model.joblib")


@st.cache_data(show_spinner=False)
def structure(groups):
    prev = np.full(len(groups), -1, dtype=int)
    pos = np.zeros(len(groups), dtype=int)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        pos[idx] = np.arange(len(idx))
        prev[idx[1:]] = idx[:-1]
    return prev, pos


def rule(pred, conf, prev, scored, n_agree, tau):
    """Decisions for the windows where the last n_agree windows agree and clear tau."""
    idx = np.where(scored)[0]
    agree = np.ones(len(idx), dtype=bool)
    cmin = np.full(len(idx), np.inf)
    cur = idx.copy()
    for k in range(n_agree):
        agree &= pred[cur] == pred[idx]
        cmin = np.minimum(cmin, conf[cur])
        if k < n_agree - 1:
            cur = prev[cur]
    return idx, agree & (cmin >= tau), cmin


@st.cache_data(show_spinner=False)
def sweep_table():
    d = load_replay()
    proba, y, groups = d["proba"], d["y"], d["groups"]
    prev, pos = structure(groups)
    scored = pos >= max(N_GRID) - 1
    pred, conf = proba.argmax(1), proba.max(1)
    plab = np.array(classes)[pred]
    rows = []
    for n in N_GRID:
        for tau in TAU_GRID:
            idx, decided, _ = rule(pred, conf, prev, scored, n, tau)
            n_dec = int(decided.sum())
            correct = int((plab[idx][decided] == y[idx][decided]).sum())
            wrong = n_dec - correct
            rows.append({"N": n, "tau": float(tau), "coverage": decided.mean(),
                         "accuracy": correct / n_dec if n_dec else np.nan,
                         "decided": n_dec, "abstained": len(idx) - n_dec, "wrong": wrong,
                         "cost": (C_WRONG * wrong + C_ABSTAIN * (len(idx) - n_dec)) / len(idx)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def setting_metrics(n_agree, tau):
    d = load_replay()
    proba, y, groups = d["proba"], d["y"], d["groups"]
    prev, pos = structure(groups)
    scored = pos >= max(N_GRID) - 1
    pred, conf = proba.argmax(1), proba.max(1)
    plab = np.array(classes)[pred]
    idx, decided, _ = rule(pred, conf, prev, scored, n_agree, float(tau))
    n_dec = int(decided.sum())
    correct = int((plab[idx][decided] == y[idx][decided]).sum())
    wrong = n_dec - correct
    total = len(idx)
    return {"coverage": decided.mean(), "accuracy": correct / n_dec if n_dec else float("nan"),
            "decided": n_dec, "abstained": total - n_dec, "wrong": wrong, "total": total,
            "false_alarm_rate": wrong / n_dec if n_dec else float("nan"),
            "cost": (C_WRONG * wrong + C_ABSTAIN * (total - n_dec)) / total}


# ---------------------------------------------------------------- figures
def fig_proba(classes, probs, pred_idx):
    fig, ax = plt.subplots(figsize=(4.7, 2.3), dpi=170)
    ypos = np.arange(len(classes))
    ax.barh(ypos, probs, height=0.62, color=CLASS_COLORS[:len(classes)])
    ax.set_yticks(ypos)
    ax.set_yticklabels(classes, fontsize=9, color=BODY)
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("probability", fontsize=8.5, color=BODY)
    ax.tick_params(axis="x", labelsize=8, colors=BODY)
    for y, p in zip(ypos, probs):
        ax.text(min(p + 0.02, 1.0), y, f"{p:.2f}", va="center", fontsize=8.2, color=BODY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BORDER)
    ax.set_title("Class probabilities, this window", fontsize=9.5, color=NAVY, loc="left")
    fig.tight_layout(pad=0.4)
    return fig


def fig_signature(features, pred_idx, class_mean_std, classes):
    fig, ax = plt.subplots(figsize=(9.4, 1.85), dpi=170)
    std = features[features.size // 2:]
    ax.plot(std, lw=1.1, color=CLASS_COLORS[pred_idx], label="this window")
    ax.plot(class_mean_std[pred_idx], lw=1.0, ls="--", color=SLATE,
            label=f"mean of all {classes[pred_idx]} windows")
    ax.set_xlim(0, len(std) - 1)
    ax.set_ylim(0, max(std.max(), class_mean_std[pred_idx].max()) * 1.18)
    ax.set_xlabel("subcarrier index", fontsize=8.5, color=BODY)
    ax.set_ylabel("fluctuation (std)", fontsize=8.5, color=BODY)
    ax.tick_params(labelsize=7.8, colors=BODY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BORDER)
    ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="none",
              facecolor="white", loc="upper right")
    ax.set_title("How much this window fluctuates, subcarrier by subcarrier", fontsize=9.5,
                 color=NAVY, loc="left")
    fig.tight_layout(pad=0.4)
    return fig


def fig_confusion(cm, classes):
    fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=170)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8.5, color=BODY)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=8.5, color=BODY)
    ax.set_xlabel("predicted", fontsize=8.5, color=BODY)
    ax.set_ylabel("true", fontsize=8.5, color=BODY)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center", fontsize=8.5,
                    color="white" if cm[i, j] > cm.max() * 0.55 else BODY)
    ax.set_title("Confusion matrix, out-of-fold predictions", fontsize=9.5, color=NAVY, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout(pad=0.4)
    return fig


def fig_curves(sweep, n_agree, tau):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.9), dpi=170)
    colors = {1: "#2f6fd0", 2: "#e08a1e", 3: "#4c9a52", 5: "#b04a9c"}
    for n in N_GRID:
        s = sweep[sweep.N == n].sort_values("tau")
        ax[0].plot(s.coverage, s["accuracy"], "-o", ms=2.8, lw=1.2, color=colors[n], label=f"N = {n}")
        ax[1].plot(s.tau, s["cost"], "-o", ms=2.8, lw=1.2, color=colors[n], label=f"N = {n}")
    cur = sweep[(sweep.N == n_agree) & (np.isclose(sweep.tau, tau))]
    if len(cur):
        r = cur.iloc[0]
        ax[0].plot(r.coverage, r["accuracy"], "*", ms=13, color="#c0392b", zorder=5)
        ax[1].plot(r.tau, r.cost, "*", ms=13, color="#c0392b", zorder=5, label="current setting")
    ax[0].set_xlabel("coverage (share of windows that get a decision)", fontsize=8.5, color=BODY)
    ax[0].set_ylabel("accuracy on decided windows", fontsize=8.5, color=BODY)
    ax[0].set_title("Abstention buys accuracy and pays in coverage", fontsize=9.5, color=NAVY, loc="left")
    ax[1].set_xlabel("confidence threshold  tau", fontsize=8.5, color=BODY)
    ax[1].set_ylabel("expected cost per window", fontsize=8.5, color=BODY)
    ax[1].set_title("Expected cost, miss : false alarm = 10 : 1 (assumed)", fontsize=9.5, color=NAVY, loc="left")
    for a in ax:
        a.tick_params(labelsize=7.8, colors=BODY)
        a.grid(alpha=0.3)
        a.legend(fontsize=7, frameon=False)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout(pad=0.5)
    return fig


def fig_capture_heatmap(amp):
    fig, ax = plt.subplots(figsize=(9.4, 2.6), dpi=170)
    vmin, vmax = np.percentile(amp, [1, 99])
    im = ax.imshow(amp.T, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xlabel("packet index", fontsize=8.5, color=BODY)
    ax.set_ylabel("subcarrier", fontsize=8.5, color=BODY)
    ax.tick_params(labelsize=7.8, colors=BODY)
    ax.set_title(f"CSI amplitude, {amp.shape[0]} packets, {amp.shape[1]} subcarriers",
                 fontsize=9.5, color=NAVY, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="amplitude")
    fig.tight_layout(pad=0.4)
    return fig


def fig_capture_rolling(conf, pred, decided, scored, classes, tau, n_agree):
    fig, ax = plt.subplots(2, 1, figsize=(9.4, 3.4), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1]}, dpi=170)
    ax[0].plot(np.where(scored)[0], conf[scored], "-o", ms=3.5, lw=1.2, color=BLUE,
               label="max probability")
    ax[0].axhline(tau, color=SLATE, ls="--", lw=1, label=f"tau = {tau:.2f}")
    ax[0].set_ylim(0, 1.06)
    ax[0].set_ylabel("max probability", fontsize=8.5, color=BODY)
    ax[0].set_title("Rolling prediction on the capture, decision layer applied", fontsize=9.5,
                    color=NAVY, loc="left")
    for k, c in enumerate(classes):
        m = scored & (pred == k)
        if m.any():
            ax[1].scatter(np.where(m)[0], np.full(m.sum(), k), s=30, color=CLASS_COLORS[k], zorder=2)
    m = scored & ~decided
    if m.any():
        ax[1].scatter(np.where(m)[0], pred[m], s=58, marker="x", color=SLATE, lw=1.4, zorder=3)
    ax[1].set_ylim(-0.6, len(classes) - 0.4)
    ax[1].set_yticks(range(len(classes)))
    ax[1].set_yticklabels(classes, fontsize=8.5, color=BODY)
    ax[1].set_title(f"verdict per window: dot = decision, cross = no decision "
                    f"(needs {int(n_agree)} agreeing windows)", fontsize=8, color=SLATE, loc="left")
    ax[1].set_xlabel("window index (20 packets, 50% overlap)", fontsize=8.5, color=BODY)
    first = int(np.argmax(scored)) if scored.any() else 0
    if first > 0:
        for a in ax:
            a.axvspan(-0.6, first - 0.5, color=LIGHT, zorder=0)
            a.axvline(first - 0.5, color=BORDER, lw=0.8, ls=":")
        ax[1].text((first - 0.6) / 2, (len(classes) - 1) / 2, f"layer\nneeds {int(n_agree)}\nwindows",
                   fontsize=6.5, color=SLATE, ha="center", va="center", linespacing=1.3)
    for a in ax:
        a.tick_params(labelsize=7.8, colors=BODY)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(BORDER)
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4)
    return fig


# ---------------------------------------------------------------- html bits
def stat_card(label, value, note=""):
    st.markdown(f'<div class="card"><div class="lab">{label}</div>'
                f'<div class="big">{value}</div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f'<td class="num">{c}</td>' if i else f"<td>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- guard
if not (ART / "replay.npz").exists() or not (ART / "model.joblib").exists():
    st.markdown('<div class="kicker">WIFI CSI ACTIVITY RECOGNITION</div>', unsafe_allow_html=True)
    st.title("Artifacts are missing")
    st.error("The dashboard needs the files in artifacts/. Build them once with:\n\n"
             "    python export_artifacts.py --data ../csi_data\n\n"
             "where ../csi_data holds the 80 CSV recordings the notebook downloads.")
    st.stop()

meta = load_meta()
replay = load_replay()
classes = replay["classes"]
y, groups, proba = replay["y"], replay["groups"], replay["proba"]
pred_all, conf_all = proba.argmax(1), proba.max(1)
prev, pos = structure(groups)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="kicker">CONTROLS</div>', unsafe_allow_html=True)
    mode = st.radio("Mode", ["Replay a recording", "Metrics", "Own capture"], label_visibility="collapsed")
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown('<div class="kicker">DECISION LAYER</div>', unsafe_allow_html=True)
    n_agree = st.radio("N consecutive windows must agree", N_GRID, index=N_GRID.index(DEFAULT_N),
                       horizontal=True)
    tau = st.slider("tau, the confidence threshold", 0.40, 0.95, DEFAULT_TAU, 0.01)
    st.caption(f"The reported operating point is N = {DEFAULT_N}, tau = {DEFAULT_TAU:.2f}. "
               "N is limited to the values the sweep covered, so the numbers here match the report.")
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    rec_name = None
    if mode == "Replay a recording":
        st.markdown('<div class="kicker">RECORDING</div>', unsafe_allow_html=True)
        order = sorted(set(groups), key=lambda g: (g.rstrip("0123456789"), int("".join(filter(str.isdigit, g)) or 0)))
        rec_name = st.selectbox("Recording", order, index=order.index("walking1.csv") if "walking1.csv" in order else 0,
                                format_func=lambda g: f"{g[:-4]}  ({g.rstrip('0123456789')})",
                                label_visibility="collapsed")
        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown('<div class="kicker">DATA</div>', unsafe_allow_html=True)
    st.caption(f"{meta['recordings']} recordings, {meta['windows']:,} windows, {meta['features']} features. "
               f"Pooled out-of-fold accuracy {meta['pooled_accuracy']:.4f}. "
               "Public dataset, CC-BY-4.0, not recorded for this project.")

# ---------------------------------------------------------------- header
st.markdown('<div class="kicker">ROOMPULSE  ·  DASHBOARD</div>', unsafe_allow_html=True)
st.markdown("# WiFi CSI activity recognition")
st.markdown('<div class="sub">The same grouped out-of-fold probabilities as the report, with the decision '
            'layer live. Nothing is trained here: every number is loaded from one 5-fold run on the '
            'public dataset.</div>', unsafe_allow_html=True)
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- replay
if mode == "Replay a recording":
    rows = np.where(groups == rec_name)[0]
    n_win = len(rows)
    p = proba[rows]
    truth = y[rows]
    pred = pred_all[rows]
    plab = np.array(classes)[pred]
    conf = conf_all[rows]

    # per-recording verdicts: index order inside a recording is time order
    scored = np.arange(n_win) >= n_agree - 1
    decided = np.zeros(n_win, dtype=bool)
    cmin = np.full(n_win, np.nan)
    reason = np.array([""] * n_win, dtype=object)
    for i in range(n_win):
        if not scored[i]:
            reason[i] = "not enough history"
            continue
        window = slice(i - n_agree + 1, i + 1)
        agree = bool(np.all(plab[window] == plab[i]))
        cmin[i] = float(conf[window].min())
        if agree and cmin[i] >= tau:
            decided[i] = True
            reason[i] = f"{n_agree} windows agree, weakest confidence {cmin[i]:.2f}"
        elif not agree:
            reason[i] = f"the last {n_agree} windows do not agree on one label"
        else:
            reason[i] = f"weakest confidence {cmin[i]:.2f} is below tau {tau:.2f}"

    if st.session_state.get("rec") != rec_name:
        st.session_state.rec = rec_name
        st.session_state.idx = 0
        st.session_state.win = 0
        st.session_state.playing = False
    if "idx" not in st.session_state:
        st.session_state.idx = 0
    st.session_state.idx = int(np.clip(st.session_state.idx, 0, n_win - 1))
    if "win" not in st.session_state:
        st.session_state.win = st.session_state.idx

    b1, b2, b3, _ = st.columns([1.05, 1.05, 1.05, 4.2])
    if b1.button("Pause" if st.session_state.playing else "Play", width="stretch"):
        st.session_state.playing = not st.session_state.playing
        st.rerun()
    if b2.button("Step", width="stretch"):
        st.session_state.playing = False
        st.session_state.idx = min(st.session_state.idx + 1, n_win - 1)
        st.session_state.win = st.session_state.idx
        st.rerun()
    if b3.button("Restart", width="stretch"):
        st.session_state.playing = False
        st.session_state.idx = 0
        st.session_state.win = 0
        st.rerun()

    # The panel is a fragment so that Play can tick it without freezing the page: the timer only
    # runs while playing, and every tick repaints the slider, the bars and the verdict.
    @st.fragment(run_every=0.55 if st.session_state.playing else None)
    def _replay_panel():
        if st.session_state.playing:
            if st.session_state.idx < n_win - 1:
                st.session_state.idx += 1
                st.session_state.win = st.session_state.idx
            else:
                st.session_state.playing = False
                st.rerun(scope="app")
        i = st.slider("Window", 0, n_win - 1, key="win", label_visibility="collapsed")
        st.session_state.idx = int(i)
        n_dec = int(decided[:i + 1].sum())
        n_scored = int(scored[:i + 1].sum())
        n_abs = n_scored - n_dec
        hit = int((plab[:i + 1][decided[:i + 1]] == truth[:i + 1][decided[:i + 1]]).sum())

        left, right = st.columns([1.05, 1])
        with left:
            st.markdown(f'<h3>Window {i + 1} of {n_win} &nbsp;·&nbsp; {rec_name[:-4]} '
                        f'&nbsp;·&nbsp; true label {truth[i]}</h3>', unsafe_allow_html=True)
            st.pyplot(fig_proba(classes, p[i], int(pred[i])), width="stretch")
            st.caption(f"Predicted {plab[i]} with confidence {conf[i]:.2f}. "
                       f"Windows are 20 packets at 50% overlap, about one second each.")
        with right:
            if decided[i]:
                st.markdown(f'<div class="verdict yes"><div class="vlab">DECISION</div>'
                            f'<div class="vbig">{plab[i]}</div>'
                            f'<div class="vnote">{reason[i]}</div></div>', unsafe_allow_html=True)
            elif scored[i]:
                st.markdown(f'<div class="verdict no"><div class="vlab">NO DECISION</div>'
                            f'<div class="vbig">abstained</div>'
                            f'<div class="vnote">{reason[i]}. The system does not guess: the fallback '
                            f'decides what to do with this window.</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="verdict no"><div class="vlab">NOT SCORED</div>'
                            f'<div class="vbig">no history yet</div>'
                            f'<div class="vnote">N = {n_agree} needs {n_agree - 1} earlier windows in this '
                            f'recording before a decision can be issued.</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card"><div class="lab">RUNNING TALLY UP TO THIS WINDOW</div>'
                        f'<div class="big">{n_dec} decisions · {n_abs} abstentions</div>'
                        f'<div class="note">'
                        + (f"right on {hit} of {n_dec} decisions ({hit / n_dec:.0%})" if n_dec else "no decision yet")
                        + f" &nbsp;·&nbsp; {n_scored} of {i + 1} windows scored</div></div>",
                        unsafe_allow_html=True)

        class_mean_std = np.stack([replay["features"][y == c, replay["features"].shape[1] // 2:].mean(0)
                                   for c in classes])
        st.markdown('<h2>The window itself</h2>', unsafe_allow_html=True)
        st.pyplot(fig_signature(replay["features"][rows[i]], int(pred[i]), class_mean_std, classes),
                  width="stretch")
        st.caption("Walking separates from the postures in this panel: the body keeps breaking and rebuilding "
                   "the radio paths, so the fluctuation term rises across every subcarrier.")

    _replay_panel()

# ---------------------------------------------------------------- metrics
elif mode == "Metrics":
    sweep = sweep_table()
    cur = setting_metrics(n_agree, float(tau))
    base = setting_metrics(1, 0.40)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("POOLED ACCURACY", f"{meta['pooled_accuracy']:.4f}",
                  f"{meta['correct']} of {meta['windows']:,} out-of-fold windows")
    with c2:
        stat_card("COVERAGE", f"{cur['coverage']:.3f}",
                  f"{cur['decided']:,} decided, {cur['abstained']:,} abstained")
    with c3:
        stat_card("ACCURACY ON DECIDED", f"{cur['accuracy']:.3f}",
                  f"false alarms {cur['false_alarm_rate']:.1%} of decided windows")
    with c4:
        stat_card("EXPECTED COST", f"{cur['cost']:.3f}",
                  f"per window, against {base['cost']:.3f} with no decision layer")

    st.caption(f"Current setting: N = {n_agree}, tau = {tau:.2f}. Coverage, accuracy and cost are "
               f"measured on the {cur['total']:,} windows that have at least {max(N_GRID) - 1} predecessors "
               "in their own recording, the same windows the report scores.")

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown('<h2>Confusion matrix</h2>', unsafe_allow_html=True)
        cm = confusion_matrix(y, np.array(classes)[pred_all], labels=classes)
        st.pyplot(fig_confusion(cm, classes), width="stretch")
    with right:
        st.markdown('<h2>Per class, out-of-fold</h2>', unsafe_allow_html=True)
        prec, rec, f1, sup = precision_recall_fscore_support(y, np.array(classes)[pred_all],
                                                             labels=classes, zero_division=0)
        rows = [[c, f"{pr:.3f}", f"{rc:.3f}", f"{f:.3f}", f"{s:,}"]
                for c, pr, rc, f, s in zip(classes, prec, rec, f1, sup)]
        rows.append(["macro", f"{prec.mean():.3f}", f"{rec.mean():.3f}", f"{f1.mean():.3f}",
                     f"{int(sup.sum()):,}"])
        html_table(["Class", "Precision", "Recall", "F1", "Support"], rows)
        st.caption("Standing and walking carry almost all of the error, and the cause is physical: their "
                   "mean amplitude spectra nearly coincide, so the decision rests on the fluctuation term.")
        st.markdown('<h2>The sweep</h2>', unsafe_allow_html=True)
        st.caption("Coverage against accuracy on decided windows, and expected cost against tau. The star "
                   "is the current setting. The 10 : 1 cost ratio is an assumption, not a measurement.")

    st.pyplot(fig_curves(sweep, n_agree, float(tau)), width="stretch")

    best = sweep.loc[sweep.cost.idxmin()]
    st.markdown(f'<div class="card"><div class="lab">CHEAPEST SETTING IN THE SWEEP</div>'
                f'<div class="big">N = {int(best.N)}, tau = {best.tau:.2f}</div>'
                f'<div class="note">coverage {best.coverage:.3f}, accuracy on decided '
                f'{best["accuracy"]:.3f}, expected cost {best.cost:.3f} per window. '
                f'Every setting with N = {int(best.N)} and tau between 0.50 and 0.75 sits within about '
                f'six per cent of it, so read the operating point as a region.</div></div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- own capture
else:
    st.markdown('<div class="banner"><div class="bt">Illustrative only: this is not a result</div>'
                '<div class="bb">The model was trained on the public dataset, which holds one subject in '
                'one room on one board. It has never been validated on our own hardware, so the predictions '
                'below show that the pipeline runs end to end on a real capture; they say nothing about how '
                'well it would work in a new room. No number in the report or the slides comes from this '
                'panel.</div></div>', unsafe_allow_html=True)

    up = st.file_uploader("CSI capture exported from the ESP32 (CSV, last column = JSON array of 192 I/Q pairs)",
                          type=["csv"])
    use_sample = st.checkbox("Use the bundled sample capture (150 packets from a public-dataset "
                             "recording, in the same CSV format, for testing)", value=up is None)
    source = None
    if up is not None:
        source = ("upload", up.getvalue())
    elif use_sample:
        source = ("sample", (APP_DIR / "sample_capture.csv").read_bytes())

    if source is None:
        st.info("Upload a capture or tick the sample box to run the panel.")
        st.stop()

    try:
        df = pd.read_csv(io.BytesIO(source[1]))
        col = df.columns[-1]
        amps = []
        for s in df[col].astype(str):
            arr = np.asarray(json.loads(s), dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                amps.append(np.hypot(arr[:, 0], arr[:, 1]))
            elif arr.ndim == 1 and arr.size % 2 == 0 and arr.size >= 64:
                amps.append(np.hypot(arr[0::2], arr[1::2]))
            elif arr.ndim == 1:
                amps.append(arr)
            else:
                raise ValueError("unexpected shape in the data column")
        amp = np.stack(amps)
    except Exception as exc:
        st.error(f"Could not read that file as a CSI capture: {exc}. The parser expects one row per "
                 "packet, with the 192 I/Q pairs in the last column as a JSON array.")
        st.stop()

    win, step = replay["window"], replay["step"]
    st.markdown(f'<div class="card"><div class="lab">CAPTURE</div>'
                f'<div class="big">{amp.shape[0]} packets · {amp.shape[1]} subcarriers</div>'
                f'<div class="note">{source[0] == "sample" and "bundled sample (public dataset, not our hardware)" or up.name} · '
                f'{(amp.shape[0] - win) // step + 1 if amp.shape[0] >= win else 0} windows of {win} packets '
                f'at {step}-packet steps</div></div>', unsafe_allow_html=True)

    st.markdown('<h2>The capture</h2>', unsafe_allow_html=True)
    st.pyplot(fig_capture_heatmap(amp), width="stretch")

    if amp.shape[0] >= win:
        Xw = np.stack([amp[s:s + win] for s in range(0, len(amp) - win + 1, step)])
        feats = np.concatenate([Xw.mean(1), Xw.std(1)], axis=1)
        model = load_model()
        pw = model.predict_proba(feats)
        cls = list(model.classes_)
        pw = pw[:, [cls.index(c) for c in classes]]
        predw, confw = pw.argmax(1), pw.max(1)
        prevw = np.concatenate([[-1], np.arange(len(predw) - 1)]) if len(predw) > 1 else np.array([-1])
        scoredw = np.arange(len(predw)) >= n_agree - 1
        decidedw = np.zeros(len(predw), dtype=bool)
        for k in range(len(predw)):
            if scoredw[k]:
                window = slice(k - n_agree + 1, k + 1)
                decidedw[k] = bool(np.all(predw[window] == predw[k]) and confw[window].min() >= tau)
        st.markdown('<h2>Rolling prediction</h2>', unsafe_allow_html=True)
        st.pyplot(fig_capture_rolling(confw, predw, decidedw, scoredw, classes, tau, n_agree),
                   width="stretch")
        n_dec = int(decidedw.sum())
        st.caption(f"{n_dec} of {int(scoredw.sum())} windows get a decision at N = {n_agree}, "
                   f"tau = {tau:.2f}. There is no ground truth for a capture, so accuracy cannot be "
                   "measured here.")
        if source[0] == "sample":
            st.caption("The bundled sample is 150 packets from the public dataset's walking3 recording, "
                       "kept in the ESP32 export format. That recording is part of the model's training "
                       "data, so the probabilities above are optimistic by construction: the sample is "
                       "here to exercise the loader, not to show accuracy.")
        rows = [[k + 1, classes[predw[k]], f"{confw[k]:.2f}",
                 classes[predw[k]] if decidedw[k] else "no decision"]
                for k in range(max(0, len(predw) - 12), len(predw))]
        html_table(["Window", "Most likely class", "Confidence", "Decision layer"], rows)
    else:
        st.warning(f"The capture holds {amp.shape[0]} packets, fewer than the {win} a single window needs.")

st.markdown('<div class="foot">RoomPulse &nbsp;|&nbsp; WiFi CSI activity recognition &nbsp;|&nbsp; '
            'dataset: imPiglet/esp32s3-csi-har-2025 (CC-BY-4.0, Bl4ckd09, 2025) &nbsp;|&nbsp; '
            'all metrics from grouped 5-fold cross-validation on the recording id</div>',
            unsafe_allow_html=True)
