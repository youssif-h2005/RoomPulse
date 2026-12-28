/* RoomPulse - pure computation, no DOM.
 *
 * Everything here works on data/replay.json, which build_data.py writes from
 * artifacts/replay.npz: the grouped 5-fold out-of-fold probabilities of the logistic
 * regression. No number in the interface is typed by hand; all of them come from
 * these arrays.
 *
 * Exposed as window.RP in the browser and module.exports in node, so the same code
 * that draws the page is the code that is tested against numpy.
 */
(function (root) {
  "use strict";

  var COST = { correct: 0, falseAlarm: 1, missedEvent: 10, wrongConfident: 11, abstention: 1 };
  var N_GRID = [1, 2, 3, 5];
  var TAU_GRID = (function () {
    var out = [];
    for (var i = 0; i < 12; i++) out.push(Math.round((0.4 + 0.05 * i) * 100) / 100);
    return out;
  })();

  /* per-window prediction, confidence, recording index and position in that recording */
  function index(replay) {
    var w = replay.windows, n = w.length, classes = replay.classes;
    var pred = new Int32Array(n), conf = new Float64Array(n);
    var recOf = new Int32Array(n), pos = new Int32Array(n), scored = new Uint8Array(n);
    var i, j = 0, best, k;
    for (i = 0; i < n; i++) {
      best = 0;
      for (k = 1; k < classes.length; k++) if (w[i].p[k] > w[i].p[best]) best = k;
      pred[i] = best;
      conf[i] = w[i].p[best];
    }
    for (j = 0; j < replay.recordings.length; j++) {
      var r = replay.recordings[j];
      for (i = r.start; i < r.start + r.count; i++) {
        recOf[i] = j;
        pos[i] = i - r.start;
        scored[i] = pos[i] >= 4 ? 1 : 0;   // the report scores windows with 4 predecessors
      }
    }
    return { pred: pred, conf: conf, recOf: recOf, pos: pos, scored: scored };
  }

  /* the decision layer of the report: the last N windows of the same recording agree on the
     label and the smallest of their N confidences reaches tau, else abstain */
  function decideAt(ix, replay, i, nAgree, tau) {
    var classes = replay.classes;
    if (!ix.scored[i]) {
      return { state: "pending", decided: false, label: null, minConf: null, agree: 0,
               needed: nAgree };
    }
    var rec = ix.recOf[i];
    var label = ix.pred[i], agree = 0, minConf = Infinity, cur = i, k;
    for (k = 0; k < nAgree; k++) {
      if (ix.pred[cur] !== label) break;
      if (ix.conf[cur] < minConf) minConf = ix.conf[cur];
      agree++;
      if (k < nAgree - 1) {
        var next = cur - 1;
        if (next < 0 || ix.recOf[next] !== rec) break;
        cur = next;
      }
    }
    var decided = agree === nAgree && minConf >= tau;
    return { state: "scored", decided: decided, label: classes[label], minConf: minConf,
             agree: agree, needed: nAgree };
  }

  /* one pass over the scored windows for one (N, tau) setting */
  function settingMetrics(ix, replay, nAgree, tau) {
    var n = replay.windows.length, decided = 0, correct = 0, abstained = 0, total = 0, i;
    for (i = 0; i < n; i++) {
      if (!ix.scored[i]) continue;
      total++;
      var d = decideAt(ix, replay, i, nAgree, tau);
      if (!d.decided) { abstained++; continue; }
      decided++;
      if (ix.pred[i] === replay.windows[i].y) correct++;
    }
    var wrong = decided - correct;
    return {
      n: nAgree, tau: tau, total: total, decided: decided, abstained: abstained, correct: correct,
      wrong: wrong,
      coverage: total ? decided / total : NaN,
      accuracy: decided ? correct / decided : NaN,
      falseAlarmRate: decided ? wrong / decided : NaN,
      cost: total ? (COST.wrongConfident * wrong + COST.abstention * abstained) / total : NaN
    };
  }

  function sweep(ix, replay) {
    var rows = [];
    for (var a = 0; a < N_GRID.length; a++)
      for (var b = 0; b < TAU_GRID.length; b++)
        rows.push(settingMetrics(ix, replay, N_GRID[a], TAU_GRID[b]));
    return rows;
  }

  function cheapest(rows) {
    var best = rows[0];
    for (var i = 1; i < rows.length; i++) if (rows[i].cost < best.cost) best = rows[i];
    return best;
  }

  /* pooled confusion matrix and per-class scores over every window of the artifact */
  function classification(ix, replay) {
    var k = replay.classes.length, n = replay.windows.length;
    var cm = [], i, j;
    for (i = 0; i < k; i++) { cm.push(new Array(k).fill(0)); }
    var correct = 0;
    for (i = 0; i < n; i++) {
      cm[replay.windows[i].y][ix.pred[i]]++;
      if (replay.windows[i].y === ix.pred[i]) correct++;
    }
    var per = [];
    for (j = 0; j < k; j++) {
      var tp = cm[j][j], support = 0, predicted = 0;
      for (i = 0; i < k; i++) { support += cm[j][i]; predicted += cm[i][j]; }
      var precision = predicted ? tp / predicted : NaN;
      var recall = support ? tp / support : NaN;
      var f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : NaN;
      per.push({ name: replay.classes[j], precision: precision, recall: recall, f1: f1,
                 support: support });
    }
    var macroF1 = per.reduce(function (s, p) { return s + p.f1; }, 0) / k;
    return { cm: cm, per: per, correct: correct, windows: n,
             accuracy: correct / n, macroF1: macroF1 };
  }

  /* ---------------- capture scoring: the same features as export_artifacts.py ------------
     amplitude per packet -> windows of 20 packets at 50% overlap -> mean and standard
     deviation per subcarrier -> standardise -> multinomial logistic regression */
  function featuresFromAmplitude(amp, windowPackets, stepPackets) {
    var nPackets = amp.length, nSub = amp[0].length, out = [], start, p, s;
    for (start = 0; start + windowPackets <= nPackets; start += stepPackets) {
      var mean = new Float64Array(nSub), std = new Float64Array(nSub);
      for (s = 0; s < nSub; s++) {
        var sum = 0;
        for (p = 0; p < windowPackets; p++) sum += amp[start + p][s];
        var m = sum / windowPackets, v = 0;
        for (p = 0; p < windowPackets; p++) {
          var d = amp[start + p][s] - m;
          v += d * d;
        }
        mean[s] = m;
        std[s] = Math.sqrt(v / windowPackets);   // numpy's default ddof=0
      }
      var f = new Float64Array(nSub * 2);
      f.set(mean, 0);
      f.set(std, nSub);
      out.push(f);
    }
    return out;
  }

  function scoreFeatures(features, model) {
    var rows = [], i, k, j;
    for (i = 0; i < features.length; i++) {
      var x = features[i], z = new Float64Array(x.length);
      for (j = 0; j < x.length; j++) z[j] = (x[j] - model.mean[j]) / model.scale[j];
      var logits = new Float64Array(model.classes.length), max = -Infinity;
      for (k = 0; k < model.classes.length; k++) {
        var acc = model.intercept[k];
        var row = model.coef[k];
        for (j = 0; j < z.length; j++) acc += row[j] * z[j];
        logits[k] = acc;
        if (acc > max) max = acc;
      }
      var sum = 0;
      for (k = 0; k < logits.length; k++) { logits[k] = Math.exp(logits[k] - max); sum += logits[k]; }
      var p = [];
      for (k = 0; k < logits.length; k++) p.push(logits[k] / sum);
      rows.push(p);
    }
    return rows;
  }

  /* ESP32 CSI export: 25 columns, the last one a JSON array of interleaved I/Q integers */
  function parseCapture(text) {
    var lines = text.split(/\r?\n/).filter(function (l) { return l.trim().length; });
    if (lines.length < 2) throw new Error("the file has no data rows");
    var header = splitCsvLine(lines[0]).map(function (h) { return h.trim().toLowerCase(); });
    var col = header.indexOf("data");
    if (col < 0) col = header.length - 1;
    var amp = [];
    for (var i = 1; i < lines.length; i++) {
      var cells = splitCsvLine(lines[i]);
      if (cells.length <= col) continue;
      var raw = cells[col].trim();
      var vals;
      try { vals = JSON.parse(raw); }
      catch (e) { vals = raw.replace(/^\[|\]$/g, "").split(",").map(Number); }
      if (!vals || !vals.length) continue;
      var nPairs = Math.floor(vals.length / 2), row = new Float64Array(nPairs);
      for (var p = 0; p < nPairs; p++) {
        row[p] = Math.hypot(Number(vals[2 * p]), Number(vals[2 * p + 1]));
      }
      amp.push(row);
    }
    if (!amp.length) throw new Error("no packet rows could be read from the file");
    var width = amp[0].length;
    amp = amp.filter(function (r) { return r.length === width; });
    return amp;
  }

  function splitCsvLine(line) {
    var out = [], cur = "", q = false;
    for (var i = 0; i < line.length; i++) {
      var c = line[i];
      if (q) {
        if (c === '"') {
          if (line[i + 1] === '"') { cur += '"'; i++; } else q = false;
        } else cur += c;
      } else if (c === '"') q = true;
      else if (c === ",") { out.push(cur); cur = ""; }
      else cur += c;
    }
    out.push(cur);
    return out;
  }

  var api = {
    COST: COST, N_GRID: N_GRID, TAU_GRID: TAU_GRID,
    index: index, decideAt: decideAt, settingMetrics: settingMetrics, sweep: sweep,
    cheapest: cheapest, classification: classification,
    featuresFromAmplitude: featuresFromAmplitude, scoreFeatures: scoreFeatures,
    parseCapture: parseCapture, splitCsvLine: splitCsvLine
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RP = api;
})(typeof window !== "undefined" ? window : globalThis);
