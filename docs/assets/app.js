/* RoomPulse - interface logic.
 *
 * Reads data/replay.json (written from artifacts/replay.npz by build_data.py) and computes
 * every figure in the page in the browser. The arithmetic lives in assets/model.js, which is
 * the same file the node test runs against numpy.
 */
(function () {
  "use strict";

  var RP = window.RP;
  var CLASS_COLORS = ["#6fa8ff", "#4fd1a5", "#b197fc", "#f7768e"];
  var S = {
    replay: null, ix: null, profile: null, classProfile: null, provenance: null,
    rec: 0, win: 0, n: 5, tau: 0.7, playing: false, timer: null, view: "monitor",
    model: null, capture: null, ampCache: {}, reduced: false
  };

  var $ = function (id) { return document.getElementById(id); };
  var el = function (tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  var pct = function (v, d) { return (v * 100).toFixed(d === undefined ? 1 : d) + "%"; };
  var num = function (v, d) { return v.toFixed(d === undefined ? 3 : d); };
  var comma = function (v) { return v.toLocaleString("en-US"); };

  /* ------------------------------------------------------------------ boot */
  function boot() {
    S.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (new URLSearchParams(location.search).get("motion") === "0") S.reduced = true;
    Promise.all([
      fetch("data/replay.json").then(function (r) { return r.json(); }),
      fetch("data/class_profile.json").then(function (r) { return r.json(); }),
      fetch("data/provenance.json").then(function (r) { return r.json(); })
    ]).then(function (res) {
      S.replay = res[0];
      S.classProfile = res[1];
      S.provenance = res[2];
      S.ix = RP.index(S.replay);
      applyUrl();
      buildStaticUi();
      renderMonitor();
      renderFacts();
      renderAbout();
      switchView(S.view);
      setStatus(false);
    }).catch(function (err) {
      document.querySelector("main").innerHTML =
        '<p style="color:#f7768e;font-family:monospace">Could not load data/ : ' + err + "</p>";
    });
  }

  function applyUrl() {
    var q = new URLSearchParams(location.search);
    if (q.get("view")) S.view = q.get("view");
    if (q.get("n")) S.n = parseInt(q.get("n"), 10);
    if (q.get("tau")) S.tau = parseFloat(q.get("tau"));
    if (q.get("rec")) {
      var name = q.get("rec");
      var idx = S.replay.recordings.findIndex(function (r) {
        return r.name === name || r.name === name + ".csv";
      });
      if (idx >= 0) S.rec = idx;
    }
    if (q.get("win")) S.win = Math.max(0, parseInt(q.get("win"), 10) - 1);
    clampWin();
    if (q.get("play") === "1") setTimeout(play, 400);
    if (q.get("sample") === "1") setTimeout(function () { $("btnSample").click(); }, 300);
  }

  function clampWin() {
    var rec = S.replay.recordings[S.rec];
    if (S.win >= rec.count) S.win = rec.count - 1;
    if (S.win < 0) S.win = 0;
  }

  /* ------------------------------------------------------------------ static ui */
  function buildStaticUi() {
    // N segmented control
    var seg = $("nSeg");
    RP.N_GRID.forEach(function (n) {
      var b = el("button", "seg", String(n));
      b.type = "button";
      b.dataset.n = n;
      b.setAttribute("aria-pressed", n === S.n ? "true" : "false");
      b.addEventListener("click", function () { S.n = n; syncControls(); renderMonitor(); renderMetricsIfVisible(); });
      seg.appendChild(b);
    });

    // tau slider
    var tau = $("tauRange");
    tau.value = S.tau.toFixed(2);
    tau.addEventListener("input", function () {
      S.tau = parseFloat(tau.value);
      $("tauVal").textContent = S.tau.toFixed(2);
      $("settingHint").textContent = "N = " + S.n + " · τ = " + S.tau.toFixed(2);
      renderMonitor();
      renderMetricsIfVisible();
    });

    // recording picker
    var sel = $("recSelect");
    S.replay.classes.forEach(function (cname, k) {
      var group = document.createElement("optgroup");
      group.label = cname;
      S.replay.recordings.forEach(function (r, i) {
        if (r.label !== k) return;
        var o = document.createElement("option");
        o.value = i;
        o.textContent = r.name.replace(".csv", "") + " · " + r.count + " windows";
        group.appendChild(o);
      });
      sel.appendChild(group);
    });
    sel.value = String(S.rec);
    sel.addEventListener("change", function () {
      S.rec = parseInt(sel.value, 10);
      S.win = 0;
      stop();
      renderMonitor();
    });

    // transport
    $("btnPlay").addEventListener("click", function () { S.playing ? stop() : play(); });
    $("btnNext").addEventListener("click", function () { step(1); });
    $("btnPrev").addEventListener("click", function () { step(-1); });
    $("btnRestart").addEventListener("click", function () { stop(); S.win = 0; renderMonitor(); });
    $("scrub").addEventListener("input", function () {
      S.win = parseInt($("scrub").value, 10);
      renderMonitor();
    });

    // tabs
    Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
      t.addEventListener("click", function () { switchView(t.dataset.view); });
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-view-link]"), function (a) {
      a.addEventListener("click", function (e) { e.preventDefault(); switchView(a.dataset.viewLink); });
    });

    // keyboard stepping
    document.addEventListener("keydown", function (e) {
      var tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      if (S.view !== "monitor") return;
      if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
      if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
      if (e.code === "Space") { e.preventDefault(); S.playing ? stop() : play(); }
    });

    // capture panel
    $("fileInput").addEventListener("change", function (e) {
      var f = e.target.files && e.target.files[0];
      if (!f) return;
      var reader = new FileReader();
      reader.onload = function () { runCapture(String(reader.result), f.name); };
      reader.readAsText(f);
    });
    $("btnSample").addEventListener("click", function () {
      fetch("sample_capture.csv").then(function (r) { return r.text(); })
        .then(function (t) { runCapture(t, "sample_capture.csv (synthetic)"); })
        .catch(function (e) { $("captureStatus").textContent = "could not load the sample: " + e; });
    });
    var label = document.querySelector(".file-label");
    label.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("fileInput").click(); }
    });

    syncControls();
  }

  function syncControls() {
    Array.prototype.forEach.call(document.querySelectorAll(".seg"), function (b) {
      var on = parseInt(b.dataset.n, 10) === S.n;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    $("tauVal").textContent = S.tau.toFixed(2);
    $("tauRange").value = S.tau.toFixed(2);
    $("settingHint").textContent = "N = " + S.n + " · τ = " + S.tau.toFixed(2);
    $("recSelect").value = String(S.rec);
  }

  function switchView(view) {
    S.view = view;
    Array.prototype.forEach.call(document.querySelectorAll(".view"), function (v) {
      v.classList.toggle("is-active", v.id === "view-" + view);
    });
    Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
      var on = t.dataset.view === view;
      t.classList.toggle("is-active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (view !== "monitor") stop();
    if (view === "metrics") renderMetrics();
  }

  function renderMetricsIfVisible() { if (S.view === "metrics") renderMetrics(); }

  /* ------------------------------------------------------------------ transport */
  function step(d) {
    var rec = S.replay.recordings[S.rec];
    S.win = Math.min(rec.count - 1, Math.max(0, S.win + d));
    renderMonitor();
  }

  function play() {
    if (S.playing) return;
    S.playing = true;
    setPlayUi(true);
    tick();
  }

  function tick() {
    var rec = S.replay.recordings[S.rec];
    if (S.win >= rec.count - 1) { stop(); return; }
    S.win++;
    renderMonitor();
    S.timer = setTimeout(tick, 780);
  }

  function stop() {
    S.playing = false;
    if (S.timer) { clearTimeout(S.timer); S.timer = null; }
    setPlayUi(false);
  }

  function setPlayUi(on) {
    $("playLabel").textContent = on ? "Pause" : "Play";
    $("playIcon").innerHTML = on
      ? '<path d="M7 5h4v14H7zm6 0h4v14h-4z"/>'
      : '<path d="M8 5v14l11-7z"/>';
    $("btnPlay").setAttribute("aria-label", on ? "Pause" : "Play");
    setStatus(on);
  }

  function setStatus(live) {
    $("statusDot").classList.toggle("is-live", !!live);
    $("statusText").textContent = live ? "replaying" : "grouped 5-fold · out-of-fold";
  }

  /* ------------------------------------------------------------------ monitor */
  function renderMonitor() {
    var replay = S.replay, ix = S.ix;
    var rec = replay.recordings[S.rec];
    var gi = rec.start + S.win;
    var w = replay.windows[gi];
    var predIdx = ix.pred[gi], conf = ix.conf[gi];
    var d = RP.decideAt(ix, replay, gi, S.n, S.tau);

    var name = $("activityName");
    var label = replay.classes[predIdx];
    if (name.textContent !== label) {
      name.textContent = label;
      if (!S.reduced) {
        name.classList.remove("swap");
        void name.offsetWidth;
        name.classList.add("swap");
      }
    }
    name.style.color = CLASS_COLORS[predIdx];

    $("activityConf").innerHTML = conf.toFixed(2) + '<span>confidence</span>';
    $("winId").textContent = "window " + (S.win + 1) + " / " + rec.count;
    $("windowChip").innerHTML = "packets " + (S.win * replay.stepPackets + 1) + "–" +
      (S.win * replay.stepPackets + replay.windowPackets);
    $("recName").textContent = rec.name;
    $("recTruth").textContent = rec.labelName;

    // decision block
    var box = $("decision");
    var prevState = box.dataset.state;
    box.dataset.state = d.state === "pending" ? "pending" : (d.decided ? "decided" : "abstained");
    $("decisionChip").textContent =
      d.state === "pending" ? "not scored" : (d.decided ? "decision" : "abstained");

    var reason;
    if (d.state === "pending") {
      reason = "The layer needs four earlier windows in the same recording before it scores anything.";
    } else if (d.decided) {
      reason = "<b>" + d.agree + " of " + d.needed + "</b> windows agree on <b>" + d.label +
        "</b> · weakest confidence <b>" + d.minConf.toFixed(2) + "</b> ≥ τ " + S.tau.toFixed(2);
    } else if (d.agree < d.needed) {
      reason = "Only <b>" + d.agree + " of " + d.needed + "</b> windows agree on <b>" + d.label +
        "</b> · no decision";
    } else {
      reason = "<b>" + d.agree + " of " + d.needed + "</b> windows agree on <b>" + d.label +
        "</b>, but the weakest confidence <b>" + d.minConf.toFixed(2) + "</b> is below τ " +
        S.tau.toFixed(2);
    }
    $("decisionReason").innerHTML = reason;
    $("decisionAction").textContent = d.state === "pending"
      ? "Nothing to act on yet."
      : (d.decided
        ? "The system acts on this label and records the confidence behind it."
        : "No action. It holds the last confident state, and asks for a check if the uncertainty persists.");
    if (prevState !== box.dataset.state && !S.reduced) {
      box.classList.remove("flash");
      void box.offsetWidth;
      box.classList.add("flash");
    }

    renderBars(w.p, predIdx);
    renderTimeline();
    renderTally();
    renderProfile(rec, S.win, predIdx);

    $("winCounter").innerHTML = "<b>" + (S.win + 1) + "</b> / " + rec.count;
    $("scrub").max = String(rec.count - 1);
    $("scrub").value = String(S.win);
  }

  function renderBars(p, top) {
    var ul = $("bars");
    if (!ul.children.length) {
      S.replay.classes.forEach(function (cname, k) {
        var li = el("li", "bar-row");
        li.dataset.k = k;
        var lab = el("span", "bar-label");
        var sw = el("i", "swatch");
        sw.style.background = CLASS_COLORS[k];
        lab.appendChild(sw);
        lab.appendChild(document.createTextNode(cname));
        var track = el("span", "bar-track");
        var fill = el("i", "bar-fill");
        fill.style.background = "linear-gradient(90deg," + CLASS_COLORS[k] + "cc," + CLASS_COLORS[k] + ")";
        track.appendChild(fill);
        var val = el("span", "bar-value", "0.00");
        li.appendChild(lab); li.appendChild(track); li.appendChild(val);
        ul.appendChild(li);
      });
    }
    Array.prototype.forEach.call(ul.children, function (li, k) {
      li.classList.toggle("is-top", k === top);
      li.querySelector(".bar-fill").style.width = (p[k] * 100).toFixed(2) + "%";
      li.querySelector(".bar-value").textContent = p[k].toFixed(2);
    });
  }

  function renderTimeline() {
    var replay = S.replay, ix = S.ix, rec = replay.recordings[S.rec];
    var wrap = $("timeline");
    if (wrap.children.length !== rec.count) {
      wrap.innerHTML = "";
      for (var i = 0; i < rec.count; i++) {
        var b = el("button", "cell");
        b.type = "button";
        b.dataset.i = i;
        b.setAttribute("aria-label", "window " + (i + 1));
        b.addEventListener("click", function (e) {
          stop();
          S.win = parseInt(e.currentTarget.dataset.i, 10);
          renderMonitor();
        });
        wrap.appendChild(b);
      }
    }
    for (var k = 0; k < rec.count; k++) {
      var gi = rec.start + k, cell = wrap.children[k];
      var d = RP.decideAt(ix, replay, gi, S.n, S.tau);
      var kind = d.state === "pending" ? "pending"
        : (!d.decided ? "abstain" : (ix.pred[gi] === replay.windows[gi].y ? "ok" : "wrong"));
      cell.dataset.k = kind;
      cell.classList.toggle("is-current", k === S.win);
      cell.title = "window " + (k + 1) + " · " +
        (d.state === "pending" ? "not scored" : (d.decided ? "decision: " + d.label : "abstained"));
    }
  }

  function renderTally() {
    var replay = S.replay, ix = S.ix, rec = replay.recordings[S.rec];
    var decided = 0, abstained = 0, correct = 0, windowCorrect = 0;
    for (var k = 0; k < rec.count; k++) {
      var gi = rec.start + k;
      var d = RP.decideAt(ix, replay, gi, S.n, S.tau);
      if (ix.pred[gi] === replay.windows[gi].y) windowCorrect++;
      if (d.state === "pending") continue;
      if (d.decided) { decided++; if (ix.pred[gi] === replay.windows[gi].y) correct++; }
      else abstained++;
    }
    $("tallyDecided").innerHTML = decided + " <small>of " + (decided + abstained) + "</small>";
    $("tallyAbstained").innerHTML = abstained + " <small>" +
      (decided + abstained ? pct(abstained / (decided + abstained)) : "—") + "</small>";
    $("tallyCorrect").innerHTML = correct + " <small>of " + decided + "</small>";
    $("tallyAcc").textContent = windowCorrect + " / " + rec.count;
  }

  /* ------------------------------------------------------------------ profile chart */
  function loadProfile(rec, cb) {
    var key = rec.name;
    if (S.ampCache[key]) { cb(S.ampCache[key]); return; }
    fetch("data/amp/" + key.replace(".csv", "") + ".json")
      .then(function (r) { return r.json(); })
      .then(function (j) { S.ampCache[key] = j; cb(j); })
      .catch(function () { cb(null); });
  }

  function renderProfile(rec, win, predIdx) {
    var svg = $("profileSvg");
    loadProfile(rec, function (data) {
      if (!data) { $("profileNote").textContent = "profile data unavailable"; return; }
      var cur = data.mean[win].map(function (v) { return v / 10; });
      var refName = S.replay.classes[predIdx];
      var ref = S.classProfile[refName].mean.map(function (v) { return v / 10; });
      var W = 720, H = 132, padL = 34, padR = 6, padT = 8, padB = 18;
      // the dataset has 26 subcarriers that carry no energy at all: they are pinned to the
      // bottom edge so they do not flatten the scale of the ones that do
      var live = cur.concat(ref).filter(function (v) { return v > 0.5; });
      var lo = Math.min.apply(null, live), hi = Math.max.apply(null, live);
      var pad = Math.max(2, (hi - lo) * 0.12);
      lo = Math.max(0, lo - pad); hi = hi + pad;
      var x = function (i) { return padL + (i / (cur.length - 1)) * (W - padL - padR); };
      var y = function (v) {
        var yy = H - padB - ((v - lo) / (hi - lo)) * (H - padT - padB);
        return Math.max(padT, Math.min(H - padB, yy));
      };

      var grid = "", ticks = 3, i, t;
      var step = (hi - lo) / ticks;
      var mag = Math.pow(10, Math.floor(Math.log10(step)));
      var nice = [1, 2, 2.5, 5, 10].map(function (m) { return m * mag; })
        .filter(function (v) { return v >= step; })[0] || step;
      for (t = Math.ceil(lo / nice) * nice; t <= hi; t += nice) {
        grid += '<line x1="' + padL + '" x2="' + (W - padR) + '" y1="' + y(t).toFixed(1) +
          '" y2="' + y(t).toFixed(1) + '" stroke="#1f2c48" stroke-width="1"/>' +
          '<text x="' + (padL - 6) + '" y="' + (y(t) + 3).toFixed(1) +
          '" fill="#5e6e8c" font-size="9" font-family="monospace" text-anchor="end">' +
          (nice < 1 ? t.toFixed(1) : t.toFixed(0)) + "</text>";
      }
      var path = function (arr) {
        return arr.map(function (v, k) { return (k ? "L" : "M") + x(k).toFixed(1) + " " + y(v).toFixed(1); }).join(" ");
      };
      var svgBits =
        grid +
        '<path d="' + path(ref) + '" fill="none" stroke="#5e6e8c" stroke-width="1.3" stroke-dasharray="4 3" ' +
        'vector-effect="non-scaling-stroke" opacity=".9"/>' +
        '<path id="profileCur" d="' + path(cur) + '" fill="none" stroke="' + CLASS_COLORS[predIdx] +
        '" stroke-width="1.9" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>' +
        '<text x="' + padL + '" y="' + (H - 4) + '" fill="#5e6e8c" font-size="9" font-family="monospace">subcarrier 0</text>' +
        '<text x="' + (W - padR) + '" y="' + (H - 4) + '" fill="#5e6e8c" font-size="9" font-family="monospace" text-anchor="end">191</text>';
      svg.innerHTML = svgBits;

      var curPath = $("profileCur");
      if (!S.reduced) {
        var len = curPath.getTotalLength();
        curPath.style.transition = "none";
        curPath.style.strokeDasharray = len;
        curPath.style.strokeDashoffset = len;
        requestAnimationFrame(function () {
          curPath.style.transition = "stroke-dashoffset 620ms cubic-bezier(.25,.7,.3,1)";
          curPath.style.strokeDashoffset = 0;
        });
        // the resting state must not depend on the animation finishing
        setTimeout(function () {
          curPath.style.transition = "none";
          curPath.style.strokeDasharray = "none";
          curPath.style.strokeDashoffset = 0;
        }, 720);
      }
      $("profileHint").textContent = "mean amplitude · 192 subcarriers";
      $("profileNote").textContent = "solid: this window · dashed: the " + refName +
        " average across the dataset · fluctuation " + (data.fluct[win] / 10).toFixed(1) +
        " against " + (S.classProfile[refName].fluct / 10).toFixed(1) +
        " · 26 subcarriers carry no energy in this dataset and sit on the floor";
    });
  }

  /* ------------------------------------------------------------------ facts */
  function renderFacts() {
    var run = S.provenance.run;
    $("factModel").textContent = "logistic regression";
    $("factAcc").textContent = num(run.pooledAccuracy, 4) + " (" + run.correct + "/" + run.windows + ")";
    $("factWindows").textContent = comma(run.windows);
    $("factRecs").textContent = run.recordings;
    $("factFeatures").textContent = run.features + " per window";
    $("factNote").textContent = "Grouped 5-fold cross-validation on the recording id: every window is scored by " +
      "a model that never saw its own recording. Fold accuracies " +
      run.perFoldAccuracy.map(function (a) { return a.toFixed(3); }).join(" / ") + ".";
  }

  function renderAbout() {
    var p = S.provenance, run = p.run;
    var rows = [
      ["built", p.builtAt],
      ["dataset", "ESP32-S3 WiFi CSI HAR (2025), CC-BY-4.0"],
      ["source", "huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025"],
      ["python", run.environment.python],
      ["numpy", run.environment.numpy],
      ["scikit-learn", run.environment["scikit-learn"]],
      ["replay.npz", p.artifactHashes["replay.npz"].slice(0, 16) + "…"],
      ["model.joblib", p.artifactHashes["model.joblib"].slice(0, 16) + "…"],
      ["meta.json", p.artifactHashes["meta.json"].slice(0, 16) + "…"]
    ];
    var ul = $("provenance");
    ul.innerHTML = "";
    rows.forEach(function (r) {
      var li = document.createElement("li");
      var a = document.createElement("span");
      a.textContent = r[0];
      var b = document.createElement("span");
      b.textContent = r[1];
      li.appendChild(a); li.appendChild(b);
      ul.appendChild(li);
    });
  }

  /* ------------------------------------------------------------------ metrics */
  function renderMetrics() {
    var replay = S.replay, ix = S.ix;
    var cur = RP.settingMetrics(ix, replay, S.n, S.tau);
    var noLayer = RP.settingMetrics(ix, replay, 1, 0.40);
    var cls = RP.classification(ix, replay);
    var rows = RP.sweep(ix, replay);
    var best = RP.cheapest(rows);

    // stat cards
    var stats = [
      { k: "Pooled accuracy", v: num(cls.accuracy, 4), s: comma(cls.correct) + " of " + comma(cls.windows) +
          " windows · macro F1 " + num(cls.macroF1, 4), accent: false },
      { k: "Coverage", v: num(cur.coverage, 3), s: comma(cur.decided) + " of " + comma(cur.total) +
          " scored windows get a decision", accent: false },
      { k: "Accuracy on decided", v: num(cur.accuracy, 3), s: comma(cur.wrong) + " false alarms of " +
          comma(cur.decided) + " decisions", accent: true },
      { k: "Expected cost / window", v: num(cur.cost, 3), s: num(noLayer.cost, 3) + " with no decision layer",
        accent: true }
    ];
    var grid = $("statGrid");
    grid.innerHTML = "";
    stats.forEach(function (s) {
      var card = el("article", "card stat");
      card.appendChild(el("span", "kicker", s.k));
      var v = el("div", "num" + (s.accent ? " accent" : ""), s.v);
      card.appendChild(v);
      card.appendChild(el("div", "sub", s.s));
      grid.appendChild(card);
    });

    // confusion matrix
    var cm = $("confusion");
    cm.innerHTML = "";
    cm.appendChild(el("div", "cm-head", ""));
    replay.classes.forEach(function (c) { cm.appendChild(el("div", "cm-head", c)); });
    var maxCell = 0;
    cls.cm.forEach(function (row) { row.forEach(function (v) { if (v > maxCell) maxCell = v; }); });
    cls.cm.forEach(function (row, r) {
      cm.appendChild(el("div", "cm-head row", replay.classes[r]));
      row.forEach(function (v, c) {
        var cell = el("div", "cm-cell", comma(v));
        var a = v / maxCell;
        var base = r === c ? "79,209,165" : "247,118,142";
        cell.style.background = "rgba(" + base + "," + (0.08 + 0.72 * a).toFixed(3) + ")";
        if (r === c) cell.style.color = "#eafff7";
        cm.appendChild(cell);
      });
    });
    $("confusionNote").textContent = "Rows are the true activity, columns the predicted one. " +
      "Standing and walking exchange " +
      (cls.cm[2][3] + cls.cm[3][2]) + " windows: the two postures look alike to the radio.";

    // per class table
    var tb = $("perClass");
    tb.innerHTML = "";
    cls.per.forEach(function (p, k) {
      var tr = document.createElement("tr");
      var td = el("td", "name");
      var sw = el("i", "swatch");
      sw.style.cssText = "display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;background:" +
        CLASS_COLORS[k];
      td.appendChild(sw);
      td.appendChild(document.createTextNode(p.name));
      tr.appendChild(td);
      tr.appendChild(el("td", "", num(p.precision, 3)));
      tr.appendChild(el("td", "", num(p.recall, 3)));
      tr.appendChild(el("td", "", num(p.f1, 3)));
      tr.appendChild(el("td", "", comma(p.support)));
      tb.appendChild(tr);
    });
    $("perClassNote").textContent = "Macro F1 " + num(cls.macroF1, 4) + " over " +
      replay.classes.length + " classes, chance level 0.25.";

    // charts
    var Ns = RP.N_GRID, colors = { 1: "#6fa8ff", 2: "#4fd1a5", 3: "#b197fc", 5: "#f7768e" };
    var covSeries = Ns.map(function (n) {
      var pts = rows.filter(function (r) { return r.n === n; })
        .map(function (r) { return [r.coverage, r.accuracy]; });
      return { pts: pts, color: colors[n], name: "N = " + n };
    });
    drawChart($("chartCoverage"), {
      series: covSeries,
      xDomain: [0.66, 1.005], yDomain: [0.90, 1.0],
      xLabel: "coverage", yLabel: "accuracy on decided",
      xTicks: [0.7, 0.8, 0.9, 1.0], yTicks: [0.9, 0.95, 1.0],
      xFmt: function (v) { return v.toFixed(2); }, yFmt: function (v) { return v.toFixed(2); },
      marker: [cur.coverage, cur.accuracy]
    });
    $("legendCoverage").innerHTML = Ns.map(function (n) {
      return '<span><i style="background:' + colors[n] + '"></i>N = ' + n + "</span>";
    }).join("") + '<span><i style="background:#f2b54b"></i>current setting</span>';

    var costSeries = Ns.map(function (n) {
      var pts = rows.filter(function (r) { return r.n === n; })
        .map(function (r) { return [r.tau, r.cost]; });
      return { pts: pts, color: colors[n], name: "N = " + n };
    });
    drawChart($("chartCost"), {
      series: costSeries,
      xDomain: [0.38, 0.97], yDomain: [0, Math.max(noLayer.cost * 1.12, 0.9)],
      xLabel: "confidence threshold τ", yLabel: "expected cost / window",
      xTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0, 0.2, 0.4, 0.6, 0.8],
      xFmt: function (v) { return v.toFixed(2); }, yFmt: function (v) { return v.toFixed(2); },
      marker: [cur.tau, cur.cost],
      hline: { y: noLayer.cost, label: "no layer" }
    });
    $("legendCost").innerHTML = Ns.map(function (n) {
      return '<span><i style="background:' + colors[n] + '"></i>N = ' + n + "</span>";
    }).join("") + '<span><i style="background:#f2b54b"></i>current setting</span>';

    // prose
    $("metricsProse").innerHTML =
      "<p>At <b>N = " + S.n + ", τ = " + S.tau.toFixed(2) + "</b> the layer decides on <b>" +
      comma(cur.decided) + "</b> of the " + comma(cur.total) + " scored windows (" + pct(cur.coverage) +
      ") and is right on <b>" + pct(cur.accuracy) + "</b> of those decisions. With no layer at all the same " +
      "classifier is right on " + pct(noLayer.accuracy) + " of every window and raises " +
      comma(noLayer.wrong) + " false alarms instead of " + comma(cur.wrong) + ".</p>" +
      "<p>Cost is priced per window: a correct decision 0, a false alarm 1, a missed event 10, a wrong confident " +
      "decision 11 because it is both, and an abstention 1 because it hands the window to a bounded fallback. " +
      "That ten-to-one ratio is an assumption, not a measurement. Under it the cheapest setting in the sweep is " +
      "<b>N = " + best.n + ", τ = " + best.tau.toFixed(2) + "</b> at " + num(best.cost, 3) +
      " per window; the current setting costs " + num(cur.cost, 3) + ".</p>" +
      "<p>The scored set is the " + comma(cur.total) + " windows that have at least four predecessors inside their " +
      "own recording, so every setting shares one denominator. The sweep is the report's, recomputed here in the " +
      "browser from the saved out-of-fold probabilities.</p>";
  }

  /* ------------------------------------------------------------------ chart helper */
  function drawChart(svg, cfg) {
    var W = 460, H = 230, pad = { l: 46, r: 12, t: 12, b: 30 };
    var x0 = cfg.xDomain[0], x1 = cfg.xDomain[1], y0 = cfg.yDomain[0], y1 = cfg.yDomain[1];
    var X = function (v) { return pad.l + ((v - x0) / (x1 - x0)) * (W - pad.l - pad.r); };
    var Y = function (v) { return H - pad.b - ((v - y0) / (y1 - y0)) * (H - pad.t - pad.b); };
    var out = "";

    cfg.yTicks.forEach(function (t) {
      out += '<line x1="' + pad.l + '" x2="' + (W - pad.r) + '" y1="' + Y(t).toFixed(1) + '" y2="' +
        Y(t).toFixed(1) + '" stroke="#1b2743" stroke-width="1"/>' +
        '<text x="' + (pad.l - 7) + '" y="' + (Y(t) + 3).toFixed(1) +
        '" fill="#5e6e8c" font-size="9.5" font-family="monospace" text-anchor="end">' +
        cfg.yFmt(t) + "</text>";
    });
    cfg.xTicks.forEach(function (t) {
      out += '<text x="' + X(t).toFixed(1) + '" y="' + (H - pad.b + 14) +
        '" fill="#5e6e8c" font-size="9.5" font-family="monospace" text-anchor="middle">' +
        cfg.xFmt(t) + "</text>";
    });
    out += '<line x1="' + pad.l + '" x2="' + (W - pad.r) + '" y1="' + (H - pad.b) + '" y2="' + (H - pad.b) +
      '" stroke="#2b3c5f" stroke-width="1"/>';

    if (cfg.hline) {
      out += '<line x1="' + pad.l + '" x2="' + (W - pad.r) + '" y1="' + Y(cfg.hline.y).toFixed(1) + '" y2="' +
        Y(cfg.hline.y).toFixed(1) + '" stroke="#5e6e8c" stroke-width="1" stroke-dasharray="5 4"/>' +
        '<text x="' + (W - pad.r) + '" y="' + (Y(cfg.hline.y) - 5).toFixed(1) +
        '" fill="#5e6e8c" font-size="9" font-family="monospace" text-anchor="end">' + cfg.hline.label + "</text>";
    }

    cfg.series.forEach(function (s) {
      var d = s.pts.map(function (p, i) {
        return (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1);
      }).join(" ");
      out += '<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="1.6" ' +
        'vector-effect="non-scaling-stroke" stroke-linejoin="round"/>';
      s.pts.forEach(function (p) {
        out += '<circle cx="' + X(p[0]).toFixed(1) + '" cy="' + Y(p[1]).toFixed(1) +
          '" r="2.1" fill="' + s.color + '"/>';
      });
    });

    if (cfg.marker) {
      var mx = X(cfg.marker[0]), my = Y(cfg.marker[1]);
      out += '<path d="M' + mx + " " + (my - 6) + "L" + (mx + 6) + " " + my + "L" + mx + " " + (my + 6) +
        "L" + (mx - 6) + " " + my + 'Z" fill="#f2b54b" stroke="#0b1322" stroke-width="1.2"/>';
    }

    out += '<text x="' + (pad.l + (W - pad.l - pad.r) / 2) + '" y="' + (H - 2) +
      '" fill="#8595b3" font-size="9.5" font-family="monospace" text-anchor="middle">' + cfg.xLabel + "</text>";
    out += '<text x="12" y="' + (pad.t + (H - pad.t - pad.b) / 2) +
      '" fill="#8595b3" font-size="9.5" font-family="monospace" text-anchor="middle" transform="rotate(-90 12 ' +
      (pad.t + (H - pad.t - pad.b) / 2) + ')">' + cfg.yLabel + "</text>";

    svg.innerHTML = out;
  }

  /* ------------------------------------------------------------------ capture */
  function runCapture(text, sourceName) {
    var status = $("captureStatus");
    status.textContent = "reading " + sourceName + "…";
    if (!S.model) {
      fetch("data/model.json").then(function (r) { return r.json(); }).then(function (m) {
        S.model = m;
        doCapture(text, sourceName);
      });
    } else {
      doCapture(text, sourceName);
    }
  }

  function doCapture(text, sourceName) {
    var status = $("captureStatus");
    try {
      var amp = RP.parseCapture(text);
      var feats = RP.featuresFromAmplitude(amp, S.replay.windowPackets, S.replay.stepPackets);
      if (!feats.length) throw new Error("fewer than " + S.replay.windowPackets + " packets, no window fits");
      var probs = RP.scoreFeatures(feats, S.model);
      var preds = probs.map(function (p) {
        var best = 0;
        for (var k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
        return best;
      });
      S.capture = { amp: amp, probs: probs, preds: preds, name: sourceName };
      status.textContent = amp.length + " packets · " + amp[0].length + " subcarriers · " +
        feats.length + " windows";
      renderHeatmap(amp);
      renderCaptureChart();
      renderCaptureTable();
      $("captureMeta").textContent = sourceName + " · amplitude per packet after the I/Q conversion, 0 to " +
        maxOf(amp).toFixed(1) + " · the dark columns are subcarriers that carry no usable energy";
    } catch (err) {
      status.textContent = "could not read that file: " + err.message;
    }
  }

  function maxOf(amp) {
    var m = 0;
    for (var i = 0; i < amp.length; i++) for (var j = 0; j < amp[i].length; j++) if (amp[i][j] > m) m = amp[i][j];
    return m;
  }

  function renderHeatmap(amp) {
    var cv = $("heat"), ctx = cv.getContext("2d");
    var rows = amp.length, cols = amp[0].length;
    var m = maxOf(amp) || 1;
    cv.width = cols; cv.height = rows;
    var img = ctx.createImageData(cols, rows);
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        var v = Math.min(1, amp[r][c] / m);
        var idx = (r * cols + c) * 4;
        img.data[idx] = Math.round(15 + v * 240);          // navy -> gold
        img.data[idx + 1] = Math.round(25 + v * 165);
        img.data[idx + 2] = Math.round(45 + v * 30);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    $("heatHint").textContent = rows + " packets × " + cols + " subcarriers";
  }

  function renderCaptureChart() {
    var cap = S.capture;
    if (!cap) return;
    var conf = cap.probs.map(function (p) { return Math.max.apply(null, p); });
    var decided = conf.map(function (c, i) { return i >= S.n - 1 && c >= S.tau; });
    var pts = conf.map(function (c, i) { return [i + 1, c]; });
    var series = [{ pts: pts, color: "#6fa8ff", name: "max probability" }];
    drawChart($("chartCapture"), {
      series: series,
      xDomain: [0.6, conf.length + 0.4], yDomain: [0, 1],
      xLabel: "window", yLabel: "max probability",
      xTicks: [1, Math.round(conf.length / 2), conf.length],
      yTicks: [0, 0.25, 0.5, 0.75, 1],
      xFmt: function (v) { return String(Math.round(v)); }, yFmt: function (v) { return v.toFixed(2); },
      hline: { y: S.tau, label: "τ " + S.tau.toFixed(2) }
    });
    var nd = decided.filter(Boolean).length;
    $("captureVerdict").textContent = nd + " of " + decided.length + " windows clear N = " + S.n +
      ", τ = " + S.tau.toFixed(2) + ". Nothing here is a measured result: the model has never been " +
      "validated on this hardware.";
    $("rollHint").textContent = "decision layer applied";
  }

  function renderCaptureTable() {
    var cap = S.capture, tb = $("captureTable");
    tb.innerHTML = "";
    var start = Math.max(0, cap.preds.length - 12);
    if (start === cap.preds.length) {
      tb.innerHTML = '<tr><td colspan="4" class="empty">No windows</td></tr>';
      return;
    }
    for (var i = start; i < cap.preds.length; i++) {
      var tr = document.createElement("tr");
      tr.appendChild(el("td", "", String(i + 1)));
      var td = el("td", "name");
      var sw = el("i");
      sw.style.cssText = "display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;background:" +
        CLASS_COLORS[cap.preds[i]];
      td.appendChild(sw);
      td.appendChild(document.createTextNode(S.model.classes[cap.preds[i]]));
      tr.appendChild(td);
      tr.appendChild(el("td", "", Math.max.apply(null, cap.probs[i]).toFixed(3)));
      var conf = Math.max.apply(null, cap.probs[i]);
      var ok = i >= S.n - 1 && conf >= S.tau;
      tr.appendChild(el("td", "", ok ? "decision" : "abstained"));
      tb.appendChild(tr);
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
