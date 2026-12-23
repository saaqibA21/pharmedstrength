/* PharmaStability AI — Client-side GitHub Pages Application
 * Zero emojis, zero pills/capsules. Clinical QA/QC design.
 * Mirrors backend/validation.py, backend/ml_engine.py, and frontend_charts.py.
 */

(function () {
  "use strict";

  const STORAGE_KEY = "pharma_stability_ai_v1";
  const BATCH_PALETTE = [
    "#0F766E", "#1D4ED8", "#7C3AED", "#0369A1",
    "#0D9488", "#4F46E5", "#2563EB", "#059669"
  ];

  const FORECAST_PARAMS = ["Assay", "Dissolution", "Impurities", "Hardness", "Friability", "Disintegration"];

  const COLUMN_ALIASES = {
    batch_id: "batch_id", batch: "batch_id", batch_no: "batch_id", batch_number: "batch_id", lot_no: "batch_id",
    product_id: "product_id", product: "product_id",
    storage_condition: "storage_condition", condition: "storage_condition", storage: "storage_condition", temp_rh: "storage_condition",
    time_point_month: "time_point_month", time_point: "time_point_month", month: "time_point_month", months: "time_point_month", time_months: "time_point_month", timepoint: "time_point_month",
    assay: "assay", assay_pct: "assay", assay_percent: "assay", potency: "assay",
    dissolution: "dissolution", dissolution_pct: "dissolution", dissolution_percent: "dissolution",
    hardness: "hardness", hardness_kgcm2: "hardness", hardness_kg: "hardness",
    friability: "friability", friability_pct: "friability", friability_percent: "friability",
    disintegration: "disintegration", disintegration_time: "disintegration", disintegration_min: "disintegration", dt: "disintegration",
    impurities: "impurities", total_impurities: "impurities", total_impurity: "impurities",
    tested_date: "tested_date", test_date: "tested_date", date: "tested_date",
    notes: "notes", remarks: "notes", comment: "notes", comments: "notes"
  };

  let defaultData = null;
  let db = null;
  let state = {
    page: "predictor",
    productId: null,
    selectedBatches: [],
    conditionFilter: null,
    predMode: "existing",
    predCond: null,
    predBatch: null,
    predModel: "linear",
    predHorizonMax: 36,
    predActiveTab: "Assay",
    compareSplit: false,
    compareParam: "Assay",
    masterTab: "products",
    manualPoints: [
      { time_point_month: 0, assay: 99.8, dissolution: 94.0, impurities: 0.14, hardness: 6.4, friability: 0.28, disintegration: 5.5 },
      { time_point_month: 3, assay: 99.1, dissolution: 92.5, impurities: 0.21, hardness: 6.7, friability: 0.32, disintegration: 6.0 },
      { time_point_month: 6, assay: 98.4, dissolution: 90.8, impurities: 0.29, hardness: 7.0, friability: 0.38, disintegration: 6.8 },
      { time_point_month: 12, assay: 97.1, dissolution: 87.9, impurities: 0.45, hardness: 7.5, friability: 0.46, disintegration: 7.9 }
    ],
    uploadPreview: null
  };

  // ---------------- Utilities ----------------
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function mdBoldToHtml(str) {
    return esc(str).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function saveDb() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(db));
    } catch (e) {
      console.warn("Could not save to localStorage:", e);
    }
  }

  function isNum(v) {
    return v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v));
  }

  function fmtNum(v, d = 2) {
    return isNum(v) ? Number(v).toFixed(d) : "—";
  }

  function mean(arr) {
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  }

  function stdSample(arr) {
    if (arr.length < 2) return 0;
    const m = mean(arr);
    const v = arr.reduce((a, x) => a + (x - m) ** 2, 0) / (arr.length - 1);
    return Math.sqrt(v);
  }

  // Student-t 97.5th percentile lookup for 95% two-sided interval
  function tCrit95(df) {
    const table = {
      1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
      9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000
    };
    const d = Math.max(1, Math.round(df));
    if (table[d]) return table[d];
    const keys = Object.keys(table).map(Number).sort((a, b) => a - b);
    if (d > keys[keys.length - 1]) return 1.96;
    for (let i = 1; i < keys.length; i++) {
      if (d < keys[i]) {
        const k0 = keys[i - 1], k1 = keys[i];
        return table[k0] + ((d - k0) / (k1 - k0)) * (table[k1] - table[k0]);
      }
    }
    return 2.0;
  }

  function linearFit(xs, ys) {
    const xm = mean(xs);
    const ym = mean(ys);
    let sxx = 0, sxy = 0;
    for (let i = 0; i < xs.length; i++) {
      sxx += (xs[i] - xm) ** 2;
      sxy += (xs[i] - xm) * (ys[i] - ym);
    }
    const slope = sxx > 1e-12 ? sxy / sxx : 0;
    const intercept = ym - slope * xm;
    let sse = 0, sst = 0;
    for (let i = 0; i < xs.length; i++) {
      const p = intercept + slope * xs[i];
      sse += (ys[i] - p) ** 2;
      sst += (ys[i] - ym) ** 2;
    }
    const r2 = sst > 1e-12 ? Math.max(-1, Math.min(1, 1 - sse / sst)) : 1;
    const mae = xs.reduce((a, x, i) => a + Math.abs(ys[i] - (intercept + slope * x)), 0) / xs.length;
    const sErr = Math.sqrt(sse / Math.max(1, xs.length - 2));
    return { slope, intercept, r2, mae, sErr, xm, sxx: sxx || 1 };
  }

  function solve3x3(A, b) {
    // Gaussian elimination with partial pivoting for 3x3 ridge quadratic
    const M = A.map((row, i) => [...row, b[i]]);
    for (let i = 0; i < 3; i++) {
      let maxRow = i;
      for (let k = i + 1; k < 3; k++) {
        if (Math.abs(M[k][i]) > Math.abs(M[maxRow][i])) maxRow = k;
      }
      [M[i], M[maxRow]] = [M[maxRow], M[i]];
      if (Math.abs(M[i][i]) < 1e-12) return [b[0], 0, 0];
      for (let k = i + 1; k < 3; k++) {
        const f = M[k][i] / M[i][i];
        for (let j = i; j < 4; j++) M[k][j] -= f * M[i][j];
      }
    }
    const x = [0, 0, 0];
    for (let i = 2; i >= 0; i--) {
      let s = M[i][3];
      for (let j = i + 1; j < 3; j++) s -= M[i][j] * x[j];
      x[i] = s / M[i][i];
    }
    return x;
  }

  function poly2RidgeFit(xs, ys, lambda = 1.0) {
    const scale = Math.max(...xs.map(Math.abs), 1);
    const Z = xs.map(x => {
      const s = x / scale;
      return [1, s, s * s];
    });
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const b = [0, 0, 0];
    for (let i = 0; i < Z.length; i++) {
      for (let r = 0; r < 3; r++) {
        b[r] += Z[i][r] * ys[i];
        for (let c = 0; c < 3; c++) A[r][c] += Z[i][r] * Z[i][c];
      }
    }
    A[1][1] += lambda;
    A[2][2] += lambda;
    const coef = solve3x3(A, b);
    const predict = x => {
      const s = x / scale;
      return coef[0] + coef[1] * s + coef[2] * s * s;
    };
    const ym = mean(ys);
    let sse = 0, sst = 0, sae = 0;
    for (let i = 0; i < xs.length; i++) {
      const p = predict(xs[i]);
      sse += (ys[i] - p) ** 2;
      sae += Math.abs(ys[i] - p);
      sst += (ys[i] - ym) ** 2;
    }
    const r2 = sst > 1e-12 ? Math.max(-1, Math.min(1, 1 - sse / sst)) : 1;
    const mae = sae / xs.length;
    const sErr = Math.sqrt(sse / Math.max(1, xs.length - 3));
    return { predict, r2, mae, sErr };
  }

  // ---------------- Data Helpers ----------------
  function getProduct(pid) {
    return db.products.find(p => p.product_id === pid) || null;
  }

  function getSpecMap(pid) {
    const map = {};
    for (const s of db.specifications) {
      if (s.product_id === pid) {
        map[s.test_name] = { lower_limit: s.lower_limit, upper_limit: s.upper_limit, unit: s.unit };
      }
    }
    return map;
  }

  function formatSpecLimit(spec) {
    if (!spec) return "Not set";
    const lo = spec.lower_limit, hi = spec.upper_limit, u = spec.unit;
    if (lo !== null && lo !== undefined && hi !== null && hi !== undefined) {
      if (lo === 0) return `≤ ${hi} ${u}`;
      if (u === "%" && hi === 100) return `≥ ${lo}%`;
      return `${lo}–${hi} ${u}`;
    }
    if (lo !== null && lo !== undefined) return `≥ ${lo} ${u}`;
    if (hi !== null && hi !== undefined) return `≤ ${hi} ${u}`;
    return "Not set";
  }

  function getProductBatches(pid) {
    return db.batches.filter(b => b.product_id === pid).sort((a, b) => a.batch_id.localeCompare(b.batch_id));
  }

  function checkSpec(value, lower, upper) {
    if (!isNum(value)) return ["NA", null];
    const v = Number(value);
    if (lower !== null && lower !== undefined && v < lower) {
      return ["FAIL", `Below LSL (${v.toFixed(2)} < ${Number(lower).toFixed(2)})`];
    }
    if (upper !== null && upper !== undefined && v > upper) {
      return ["FAIL", `Above USL (${v.toFixed(2)} > ${Number(upper).toFixed(2)})`];
    }
    return ["PASS", null];
  }

  function loadValidatedRows(pid, batchIds, conditionFilter) {
    const specMap = getSpecMap(pid);
    const allBatchIds = new Set(getProductBatches(pid).map(b => b.batch_id));
    const histRows = db.results.filter(r => allBatchIds.has(r.batch_id));

    let rows = histRows.filter(r => {
      if (batchIds && batchIds.length && !batchIds.includes(r.batch_id)) return false;
      if (conditionFilter && conditionFilter !== "All" && r.storage_condition !== conditionFilter) return false;
      return true;
    }).map(r => clone(r));

    rows.sort((a, b) =>
      a.batch_id.localeCompare(b.batch_id) ||
      a.storage_condition.localeCompare(b.storage_condition) ||
      a.time_point_month - b.time_point_month
    );

    // 1. OOS check
    for (const r of rows) {
      const fails = [];
      let any = false;
      r.statuses = {};
      for (const [tname, meta] of Object.entries(db.test_parameters)) {
        const col = meta.column;
        const sp = specMap[tname];
        const [st, reason] = sp ? checkSpec(r[col], sp.lower_limit, sp.upper_limit) : (isNum(r[col]) ? ["PASS", null] : ["NA", null]);
        r.statuses[col] = st;
        if (st !== "NA") any = true;
        if (st === "FAIL" && reason) fails.push(`${tname}: ${reason}`);
      }
      r.overall_status = !any ? "NA" : (fails.length ? "FAIL" : "PASS");
      r.oos_details = fails.join("; ");
      r.oot_flag = false;
      r.oot_columns = [];
      r._ootReasons = [];
    }

    // 2. OOT baseline stats
    const baselines = {};
    for (const [tname, meta] of Object.entries(db.test_parameters)) {
      const col = meta.column;
      const groups = {};
      for (const hr of histRows) {
        if (!isNum(hr[col])) continue;
        const k = `${hr.storage_condition}||${hr.time_point_month}`;
        if (!groups[k]) groups[k] = [];
        groups[k].push(Number(hr[col]));
      }
      for (const [k, vals] of Object.entries(groups)) {
        if (vals.length >= 3) {
          const s = stdSample(vals);
          if (s > 1e-6) baselines[`${k}||${col}`] = { m: mean(vals), s, n: vals.length };
        }
      }
    }

    // Group rows by batch+condition
    const bcGroups = {};
    for (const r of rows) {
      const k = `${r.batch_id}||${r.storage_condition}`;
      if (!bcGroups[k]) bcGroups[k] = [];
      bcGroups[k].push(r);
    }

    for (const grp of Object.values(bcGroups)) {
      grp.sort((a, b) => a.time_point_month - b.time_point_month);
      for (const [tname, meta] of Object.entries(db.test_parameters)) {
        const col = meta.column;
        const dir = meta.direction;
        const thresh = Number(meta.oot_step_threshold);
        const steep = thresh * 0.28;
        let prevV = null, prevM = null, streak = 0;

        for (const r of grp) {
          if (!isNum(r[col])) continue;
          const v = Number(r[col]);
          const m = Number(r.time_point_month);
          if (prevV !== null) {
            const delta = v - prevV;
            let sudden = false;
            if (dir === "higher_better" && delta <= -thresh) sudden = true;
            else if (dir === "lower_better" && delta >= thresh) sudden = true;
            else if (dir === "range" && Math.abs(delta) >= thresh) sudden = true;
            if (sudden) {
              r.oot_flag = true;
              r.oot_columns.push(col);
              r._ootReasons.push(`${tname} sudden shift ${delta >= 0 ? "+" : ""}${delta.toFixed(2)} ${meta.unit} (M${prevM}->M${m})`);
            }
            if (dir === "higher_better" && delta < -steep) streak++;
            else if (dir === "lower_better" && delta > steep) streak++;
            else streak = 0;
            if (streak >= 3) {
              r.oot_flag = true;
              r.oot_columns.push(col);
              r._ootReasons.push(`${tname} accelerated ${streak}-step unfavorable drift`);
            }
          }
          const bl = baselines[`${r.storage_condition}||${m}||${col}`];
          if (bl) {
            const z = (v - bl.m) / bl.s;
            if ((dir === "higher_better" && z <= -2.0) || (dir === "lower_better" && z >= 2.0) || (dir === "range" && Math.abs(z) >= 2.2)) {
              r.oot_flag = true;
              r.oot_columns.push(col);
              r._ootReasons.push(`${tname} historical outlier (z=${z >= 0 ? "+" : ""}${z.toFixed(1)} vs ${bl.n} batches)`);
            }
          }
          prevV = v;
          prevM = m;
        }
      }
    }

    for (const r of rows) {
      r.oot_details = [...new Set(r._ootReasons)].join("; ");
      r.oot_columns = [...new Set(r.oot_columns)];
      delete r._ootReasons;
    }

    return { rows, specMap };
  }

  function findCrossing(months, vals, lower, upper, dir) {
    for (let i = 1; i < months.length; i++) {
      const m0 = months[i - 1], m1 = months[i];
      const v0 = vals[i - 1], v1 = vals[i];
      if ((dir === "higher_better" || dir === "range") && lower !== null && lower !== undefined) {
        if (v0 >= lower && v1 < lower) {
          const frac = Math.abs(v0 - v1) > 1e-9 ? (v0 - lower) / (v0 - v1) : 0;
          return Number((m0 + frac * (m1 - m0)).toFixed(1));
        }
      }
      if ((dir === "lower_better" || dir === "range") && upper !== null && upper !== undefined) {
        if (v0 <= upper && v1 > upper) {
          const frac = Math.abs(v1 - v0) > 1e-9 ? (upper - v0) / (v1 - v0) : 0;
          return Number((m0 + frac * (m1 - m0)).toFixed(1));
        }
      }
    }
    if (vals.length > 0) {
      if (lower !== null && lower !== undefined && vals[0] < lower) return months[0];
      if (upper !== null && upper !== undefined && vals[0] > upper) return months[0];
    }
    return null;
  }

  // ---------------- Prediction Engine ----------------
  function forecastParam(tname, histRows, batchPts, spec, horizons, modelType, shelfLife) {
    const meta = db.test_parameters[tname];
    const col = meta.column;
    const dir = meta.direction;
    const lower = spec ? spec.lower_limit : null;
    const upper = spec ? spec.upper_limit : null;

    const hSub = histRows.filter(r => isNum(r[col])).map(r => ({
      batch_id: r.batch_id,
      x: Number(r.time_point_month),
      y: Number(r[col])
    }));
    const bSub = batchPts.filter(r => isNum(r[col])).map(r => ({
      x: Number(r.time_point_month),
      y: Number(r[col])
    })).sort((a, b) => a.x - b.x);

    if (hSub.length < 2 && bSub.length < 2) {
      return { test_name: tname, column: col, unit: meta.unit, available: false };
    }

    const latestM = bSub.length ? Math.max(...bSub.map(p => p.x)) : 0;
    const gridMax = Math.max(...horizons, shelfLife, 36, latestM + 12);
    const grid = [];
    for (let m = 0; m <= gridMax; m++) grid.push(m);

    const floorErr = (col === "friability" || col === "impurities") ? 0.02 : 0.08;
    let curveMean, sErr, nEff, xMean, sxx, effSlope, histSlope, modelLabel, mae, r2, nPts, nBatches, calNote;

    if (hSub.length < 2) {
      const xs = bSub.map(p => p.x), ys = bSub.map(p => p.y);
      const fit = linearFit(xs, ys);
      effSlope = fit.slope;
      histSlope = fit.slope;
      sErr = Math.max(fit.sErr, floorErr);
      nEff = xs.length;
      xMean = fit.xm;
      sxx = fit.sxx;
      modelLabel = "linear (batch-only)";
      mae = fit.mae;
      r2 = fit.r2;
      nPts = xs.length;
      nBatches = 1;
      curveMean = grid.map(m => fit.intercept + fit.slope * m);
      calNote = "Limited historical batches for this product; fitted ICH Q1E-style linear kinetic regression directly on this batch.";
    } else {
      const hxs = hSub.map(p => p.x), hys = hSub.map(p => p.y);
      const lin = linearFit(hxs, hys);
      histSlope = lin.slope;
      nPts = hSub.length;
      nBatches = new Set(hSub.map(p => p.batch_id)).size;

      let chosen = modelType;
      if (chosen === "auto") chosen = (nPts >= 8 ? "linear" : "linear");
      let poly = null;
      if (chosen === "ridge_poly" || (modelType === "auto" && nPts >= 8)) {
        poly = poly2RidgeFit(hxs, hys, 1.0);
        if (modelType === "auto" && poly.mae * 1.05 < lin.mae) chosen = "ridge_poly";
      }
      if (chosen === "ridge_poly" && poly) {
        modelLabel = "ridge_poly";
        mae = poly.mae;
        r2 = poly.r2;
      } else {
        chosen = "linear";
        modelLabel = "linear";
        mae = lin.mae;
        r2 = lin.r2;
      }
      const histPred = x => chosen === "ridge_poly" && poly ? poly.predict(x) : (lin.intercept + lin.slope * x);
      const histSErr = Math.max(chosen === "ridge_poly" && poly ? poly.sErr : lin.sErr, floorErr);

      if (bSub.length > 0) {
        const bxs = bSub.map(p => p.x), bys = bSub.map(p => p.y);
        const levelOffset = mean(bys.map((y, i) => y - histPred(bxs[i])));
        const span = Math.max(...bxs) - Math.min(...bxs);
        if (bSub.length >= 2 && span >= 3.0) {
          const bf = linearFit(bxs, bys);
          const wBatch = Math.min(0.80, Math.max(0.25, span / 18.0 + 0.15));
          effSlope = wBatch * bf.slope + (1 - wBatch) * histSlope;
          const ax = mean(bxs), ay = mean(bys);
          if (chosen === "linear") {
            curveMean = grid.map(m => ay + effSlope * (m - ax));
          } else {
            const slopeDelta = effSlope - histSlope;
            curveMean = grid.map(m => histPred(m) + levelOffset + slopeDelta * (m - ax));
          }
          const bResid = bxs.map((x, i) => bys[i] - (ay + effSlope * (x - ax)));
          const bSErr = bSub.length > 2 ? Math.sqrt(mean(bResid.map(r => r * r))) : histSErr;
          sErr = Math.max(0.55 * histSErr + 0.45 * bSErr, floorErr);
          calNote = `Calibrated ${modelLabel.replace("_", " ")} model trained on ${nBatches} historical batch(es) using ${bSub.length} point(s) from this batch (batch weight ${Math.round(wBatch * 100)}%, slope ${bf.slope >= 0 ? "+" : ""}${bf.slope.toFixed(3)}/mo vs historical ${histSlope >= 0 ? "+" : ""}${histSlope.toFixed(3)}/mo).`;
        } else {
          effSlope = histSlope;
          curveMean = grid.map(m => histPred(m) + levelOffset);
          sErr = histSErr;
          calNote = `Offset-anchored ${modelLabel.replace("_", " ")} model from ${nBatches} historical batch(es).`;
        }
      } else {
        effSlope = histSlope;
        curveMean = grid.map(m => histPred(m));
        sErr = histSErr;
        calNote = `Pure historical ${modelLabel.replace("_", " ")} forecast from ${nBatches} previous batch(es) (${nPts} points).`;
      }
      nEff = Math.max(nPts, 4);
      xMean = lin.xm;
      sxx = lin.sxx;
    }

    // Physical domain clipping
    curveMean = curveMean.map(v => {
      if (col === "assay") return Math.max(0, Math.min(120, v));
      if (col === "dissolution") return Math.max(0, Math.min(105, v));
      if (col === "impurities") return Math.max(0, Math.min(100, v));
      if (col === "friability") return Math.max(0, Math.min(20, v));
      if (col === "disintegration") return Math.max(0, Math.min(120, v));
      return Math.max(0.5, Math.min(40, v));
    });

    const tc = tCrit95(Math.max(1, nEff - 2));
    const lo95 = [], hi95 = [];
    for (let i = 0; i < grid.length; i++) {
      const m = grid[i];
      let se = sErr * Math.sqrt(1 + 1 / nEff + ((m - xMean) ** 2) / sxx);
      if (bSub.length) se += 0.015 * sErr * Math.max(0, m - latestM);
      let lo = curveMean[i] - tc * se;
      let hi = curveMean[i] + tc * se;
      if (col === "friability" || col === "disintegration" || col === "impurities") lo = Math.max(0, lo);
      if (col === "dissolution") hi = Math.min(100, hi);
      lo95.push(lo);
      hi95.push(hi);
    }

    const horizonPreds = [...new Set(horizons)].sort((a, b) => a - b).map(h => {
      const idx = Math.min(grid.length - 1, Math.max(0, Math.round(h)));
      const mv = curveMean[idx], lov = lo95[idx], hiv = hi95[idx];
      let status = "PASS";
      if (lower !== null && lower !== undefined && mv < lower) status = "FAIL";
      else if (upper !== null && upper !== undefined && mv > upper) status = "FAIL";
      else if (lower !== null && lower !== undefined && lov < lower) status = "AT RISK";
      else if (upper !== null && upper !== undefined && hiv > upper) status = "AT RISK";
      return { month: h, predicted: mv, lower_95: lov, upper_95: hiv, status };
    });

    const meanCross = findCrossing(grid, curveMean, lower, upper, dir);
    let consCross = null;
    if (dir === "higher_better") consCross = findCrossing(grid, lo95, lower, null, "higher_better");
    else if (dir === "lower_better") consCross = findCrossing(grid, hi95, null, upper, "lower_better");
    else {
      const c1 = findCrossing(grid, lo95, lower, null, "higher_better");
      const c2 = findCrossing(grid, hi95, null, upper, "lower_better");
      const cands = [c1, c2].filter(v => v !== null);
      consCross = cands.length ? Math.min(...cands) : null;
    }

    const slopeRatio = Math.abs(histSlope) > 1e-4 ? Math.abs(effSlope) / Math.abs(histSlope) : 1.0;

    return {
      test_name: tname, column: col, unit: meta.unit, direction: dir, available: true,
      model_used: modelLabel, n_points: nPts, n_batches: nBatches, mae, r2,
      slope_per_month: effSlope, hist_slope_per_month: histSlope, slope_ratio: slopeRatio,
      lower_limit: lower, upper_limit: upper,
      mean_crossing_month: meanCross, conservative_95_crossing_month: consCross,
      horizon_predictions: horizonPreds,
      curve: { months: grid, mean: curveMean, lower_95: lo95, upper_95: hi95 },
      observed: { months: bSub.map(p => p.x), values: bSub.map(p => p.y) },
      calibration_note: calNote
    };
  }

  function computeAccelComparison(product, batchId, assayLtSlope) {
    if (!batchId) return { available: false };
    const slopeFor = (cond, col) => {
      const pts = db.results
        .filter(r => r.batch_id === batchId && r.storage_condition === cond && isNum(r[col]))
        .map(r => ({ x: Number(r.time_point_month), y: Number(r[col]) }));
      if (pts.length < 2) return null;
      const xs = pts.map(p => p.x);
      if (Math.max(...xs) - Math.min(...xs) < 1) return null;
      return linearFit(xs, pts.map(p => p.y)).slope;
    };
    const sAcc = slopeFor(product.accelerated_condition, "assay");
    const sLt = assayLtSlope !== null ? assayLtSlope : slopeFor(product.long_term_condition, "assay");
    if (sAcc !== null && sLt !== null && Math.abs(sLt) >= 1e-4 && sAcc < 0 && sLt < 0) {
      return { available: true, metric: "Assay degradation", accel_slope: sAcc, lt_slope: sLt, accel_factor: Math.abs(sAcc) / Math.abs(sLt) };
    }
    const iAcc = slopeFor(product.accelerated_condition, "impurities");
    const iLt = slopeFor(product.long_term_condition, "impurities");
    if (iAcc !== null && iLt !== null && iLt > 1e-4 && iAcc > 0) {
      return { available: true, metric: "Total Impurities growth", accel_slope: iAcc, lt_slope: iLt, accel_factor: iAcc / iLt };
    }
    return { available: false };
  }

  function runPrediction(pid, cond, batchId, manualPts, horizons, modelType) {
    const product = getProduct(pid);
    if (!product) return { ok: false, error: "Product not found." };
    const specMap = getSpecMap(pid);
    const pBatchIds = new Set(getProductBatches(pid).map(b => b.batch_id));
    const allCond = db.results.filter(r => pBatchIds.has(r.batch_id) && r.storage_condition === cond);

    let batchPts = [], histRows = [], inputLabel = "";
    if (manualPts) {
      batchPts = manualPts;
      histRows = allCond;
      inputLabel = "Manual What-If Input";
    } else if (batchId) {
      batchPts = allCond.filter(r => r.batch_id === batchId);
      histRows = allCond.filter(r => r.batch_id !== batchId);
      inputLabel = batchId;
    } else {
      batchPts = [];
      histRows = allCond;
      inputLabel = "Product Average (All Historical Batches)";
    }

    if (!histRows.length && !batchPts.length) {
      return { ok: false, error: `No stability data found for ${product.product_name} (${cond}).` };
    }

    const forecasts = {};
    for (const p of FORECAST_PARAMS) {
      forecasts[p] = forecastParam(p, histRows, batchPts, specMap[p], horizons, modelType, product.shelf_life_months);
    }

    const sl = product.shelf_life_months;
    let score = 8;
    const factors = [];
    for (const name of ["Assay", "Dissolution", "Impurities"]) {
      const fc = forecasts[name];
      if (!fc || !fc.available) continue;
      const w = name === "Assay" ? 1.0 : (name === "Impurities" ? 0.9 : 0.8);
      if (fc.mean_crossing_month !== null && fc.mean_crossing_month <= sl) {
        score += Math.round(42 * w);
        factors.push(`${name} mean trend crosses spec at Month ${Math.round(fc.mean_crossing_month)} (≤ ${sl}m)`);
      } else if (fc.conservative_95_crossing_month !== null && fc.conservative_95_crossing_month <= sl) {
        score += Math.round(26 * w);
        factors.push(`${name} 95% bound crosses spec at Month ${Math.round(fc.conservative_95_crossing_month)} (≤ ${sl}m)`);
      } else if (fc.conservative_95_crossing_month !== null && fc.conservative_95_crossing_month <= sl + 6) {
        score += Math.round(14 * w);
        factors.push(`${name} approaching limit near Month ${Math.round(fc.conservative_95_crossing_month)}`);
      }
      if (fc.slope_ratio >= 1.5) {
        score += Math.round(18 * w);
        factors.push(`${name} changing ${fc.slope_ratio.toFixed(1)}× faster than product baseline`);
      } else if (fc.slope_ratio >= 1.25) {
        score += Math.round(10 * w);
        factors.push(`${name} slightly faster than baseline (${fc.slope_ratio.toFixed(1)}×)`);
      }
    }
    score = Math.min(100, Math.max(0, score));
    const riskLevel = score >= 60 ? "High" : (score >= 30 ? "Medium" : "Low");
    if (!factors.length) factors.push("All parameters remain well inside product-specific limits.");

    const meanCrossings = ["Assay", "Dissolution", "Impurities"]
      .map(p => forecasts[p]?.mean_crossing_month).filter(v => v !== null && v !== undefined);
    const consCrossings = ["Assay", "Dissolution", "Impurities"]
      .map(p => forecasts[p]?.conservative_95_crossing_month).filter(v => v !== null && v !== undefined);
    const latestM = batchPts.length ? Math.max(...batchPts.map(p => Number(p.time_point_month))) : 0;
    const estMean = meanCrossings.length ? Math.min(...meanCrossings) : null;
    const estCons = consCrossings.length ? Math.min(...consCrossings) : null;

    const assayLtSlope = forecasts.Assay?.available && cond === product.long_term_condition ? forecasts.Assay.slope_per_month : null;
    const accel = computeAccelComparison(product, manualPts ? null : batchId, assayLtSlope);

    // Explainability
    const subject = manualPts ? "Manual input" : (batchId ? `Batch **${batchId}**` : `**${product.product_name} ${product.strength}**`);
    const how = [], why = [], prevent = [];
    const afc = forecasts.Assay, dfc = forecasts.Dissolution, ifc = forecasts.Impurities, hfc = forecasts.Hardness, ffc = forecasts.Friability;

    if (afc?.available) {
      if (afc.slope_per_month < -0.05) {
        const sp = afc.slope_ratio >= 1.25 && afc.hist_slope_per_month < -0.02
          ? ` (${afc.slope_ratio.toFixed(1)}× faster than historical ${afc.hist_slope_per_month.toFixed(3)}%/mo)` : "";
        how.push(`${subject} is losing active potency (Assay) at **${Math.abs(afc.slope_per_month).toFixed(3)}%/month** (~**${(Math.abs(afc.slope_per_month) * 24).toFixed(1)}% drop over 24m**)${sp} under ${cond}.`);
        if (afc.conservative_95_crossing_month !== null && afc.conservative_95_crossing_month <= sl) {
          how.push(`Conservative 95% lower bound crosses the **${afc.lower_limit}%** floor around **Month ${Math.round(afc.conservative_95_crossing_month)}** (labeled shelf life: ${sl} months).`);
        }
        if (riskLevel !== "Low" || afc.slope_ratio >= 1.2) {
          why.push(`**Chemical Degradation (Hydrolysis / Oxidation):** Elevated humidity/temperature drives water-vapor ingress through blister seals, degrading the API and reducing tablet strength.`);
          prevent.push(`**Upgrade Barrier Packaging:** Move moisture-sensitive lots from PVC/Alu to **Alu-Alu cold-form blister** or **HDPE bottles with desiccant**.`);
          prevent.push(`**Control Formulation & Storage:** Evaluate low-moisture excipients, antioxidants if oxidation-prone, and keep storage excursions below 30°C / 75% RH.`);
        }
      } else {
        how.push(`Assay shows stable potency retention (**${afc.slope_per_month >= 0 ? "+" : ""}${afc.slope_per_month.toFixed(3)}%/mo**) under ${cond}.`);
      }
    }

    if (dfc?.available && dfc.slope_per_month < -0.15) {
      how.push(`Dissolution is declining at **${Math.abs(dfc.slope_per_month).toFixed(2)}%/month** (~**${(Math.abs(dfc.slope_per_month) * 24).toFixed(1)}% drop over 24m**).`);
      if (hfc?.available && hfc.slope_per_month > 0.03) {
        why.push(`**Post-Compression Hardening:** Rising tablet hardness correlates with falling dissolution (binder curing, recrystallization, or hydrophobic lubricant migration).`);
        prevent.push(`**Optimize Disintegrant & Compression:** Review superdisintegrant level (SSG / croscarmellose sodium), lubricant blending time, and compression force.`);
      } else {
        why.push(`**Film-Coat Aging or Wettability Shift:** Polymer cross-linking or surface hydrophobicity slows drug release during storage.`);
        prevent.push(`**Stabilize Coating & Granulation:** Verify coating curing parameters and moisture-barrier polymer thickness.`);
      }
    }

    if (ifc?.available) {
      if (ifc.slope_per_month > 0.008) {
        how.push(`Total Impurities are rising at **+${ifc.slope_per_month.toFixed(4)}%/month** (~**+${(ifc.slope_per_month * 24).toFixed(2)}% over 24m**) — a direct, low-noise indicator of chemical breakdown.`);
        why.push(`**Progressive Degradation Product Formation:** Impurities (such as p-aminophenol in paracetamol or salicylic acid in aspirin) can grow steadily even when Assay appears noisy or flat.`);
        prevent.push(`**Target Impurity Root Cause Early:** Run stability-indicating HPLC/LC-MS to identify the dominant degradant, tighten residual moisture (LOD), and consider desiccant or nitrogen-flushed Alu-Alu packaging.`);
      } else {
        how.push(`Total Impurities show a flat trajectory (**${ifc.slope_per_month >= 0 ? "+" : ""}${ifc.slope_per_month.toFixed(4)}%/mo**), confirming strong chemical stability.`);
      }
    }

    if (ffc?.available && ffc.slope_per_month > 0.012) {
      how.push(`Friability is creeping upward (**+${ffc.slope_per_month.toFixed(3)}%/mo**), indicating mild mechanical weakening.`);
      prevent.push(`**Review Compression & Tooling:** Check punch/die wear, pre-compression force, and binder uniformity.`);
    }

    if (accel.available) {
      how.push(`Comparing **40°C/75% RH** vs long-term storage shows an acceleration factor of **${accel.accel_factor.toFixed(1)}×** for ${accel.metric} (${accel.accel_slope.toFixed(4)}%/mo vs ${accel.lt_slope.toFixed(4)}%/mo).`);
      if (accel.accel_factor >= 2.5) {
        why.push(`**High Temperature Sensitivity:** Elevated heat during transit or warehouse storage can disproportionately shorten shelf life.`);
        prevent.push(`**Cool-Chain Transit Caution:** Protect distribution from prolonged heat excursions (>35°C).`);
      }
    }

    if (!why.length) why.push(`**Minimal Environmental Stress:** Observed drift reflects normal solid-oral-dosage aging under controlled storage.`);
    if (!prevent.length) prevent.push(`**Maintain Current Controls:** Continue routine ICH pull schedules and monitor packaging integrity and warehouse climate logs.`);

    return {
      ok: true,
      product_id: pid,
      product_name: `${product.product_name} ${product.strength} (${product.dosage_form})`,
      storage_condition: cond,
      batch_id: batchId,
      input_label: inputLabel,
      labeled_shelf_life_months: sl,
      latest_observed_month: latestM,
      historical_batches_used: new Set(histRows.map(r => r.batch_id)).size,
      historical_rows_used: histRows.length,
      estimated_shelf_life_mean_months: estMean,
      estimated_shelf_life_95_months: estCons,
      remaining_shelf_life_95_months: estCons !== null ? Math.max(0, estCons - latestM) : null,
      risk_level: riskLevel,
      risk_score: score,
      risk_factors: factors,
      forecasts,
      histRows,
      accelerated_comparison: accel,
      explanation: {
        summary: riskLevel === "Low"
          ? `Low stability risk: ${subject} is predicted to stay within product specifications through ${sl} months at ${cond}.`
          : `${riskLevel} stability risk detected for ${subject} at ${cond}.`,
        how_it_happened: how,
        why_it_happened: why,
        how_to_prevent: prevent
      }
    };
  }

  // ---------------- Plotly Chart Builders ----------------
  function baseLayout(title, yTitle, height = 370) {
    return {
      title: { text: title, font: { size: 14, color: "#0F172A" }, x: 0.01 },
      xaxis: {
        title: { text: "Storage Time (Months)", font: { color: "#1E293B", size: 12 } },
        tickfont: { color: "#334155", size: 11 },
        gridcolor: "#E2E8F0", linecolor: "#CBD5E1", zeroline: false, dtick: 3
      },
      yaxis: {
        title: { text: yTitle, font: { color: "#1E293B", size: 12 } },
        tickfont: { color: "#334155", size: 11 },
        gridcolor: "#E2E8F0", linecolor: "#CBD5E1", zeroline: false
      },
      height: height + 36,
      margin: { l: 58, r: 22, t: 46, b: 96 },
      plot_bgcolor: "#FFFFFF",
      paper_bgcolor: "#FFFFFF",
      hovermode: "x unified",
      legend: {
        orientation: "h", yanchor: "top", y: -0.22, xanchor: "left", x: 0,
        font: { size: 11, color: "#1E293B" }
      },
      font: { family: "Inter, Segoe UI, sans-serif", color: "#1E293B" }
    };
  }

  function renderTrendChart(divId, rows, tname, spec, condLabel, height = 340) {
    const el = document.getElementById(divId);
    if (!el) return;
    const meta = db.test_parameters[tname];
    const col = meta.column;
    const unit = spec ? spec.unit : meta.unit;
    const valid = rows.filter(r => isNum(r[col]));
    if (!valid.length) {
      Plotly.newPlot(el, [], Object.assign(baseLayout(`${tname} vs Time — No Data`, `${tname} (${unit})`, height), {
        annotations: [{ text: "No measurements available for current filter.", xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false, font: { color: "#64748B", size: 13 } }]
      }), { responsive: true });
      return;
    }

    const traces = [];
    const multiCond = new Set(valid.map(r => r.storage_condition)).size > 1;
    const groups = {};
    for (const r of valid) {
      const k = `${r.batch_id}||${r.storage_condition}`;
      if (!groups[k]) groups[k] = [];
      groups[k].push(r);
    }
    let idx = 0;
    for (const [k, g] of Object.entries(groups).sort()) {
      g.sort((a, b) => a.time_point_month - b.time_point_month);
      const [bid, cond] = k.split("||");
      const color = BATCH_PALETTE[idx++ % BATCH_PALETTE.length];
      traces.push({
        x: g.map(r => r.time_point_month),
        y: g.map(r => Number(r[col])),
        mode: "lines+markers",
        name: multiCond ? `${bid} (${cond})` : bid,
        line: { color, width: 2.2, dash: cond.includes("30") || cond.includes("25") ? "solid" : "dash" },
        marker: { size: 7, color },
        hovertemplate: `<b>${esc(bid)}</b> | ${esc(cond)}<br>Month %{x}<br>${tname}: <b>%{y:.2f} ${unit}</b><extra></extra>`
      });
    }

    const oot = valid.filter(r => r.oot_columns.includes(col));
    if (oot.length) {
      traces.push({
        x: oot.map(r => r.time_point_month), y: oot.map(r => Number(r[col])),
        mode: "markers", name: "Out-of-Trend (OOT)",
        marker: { symbol: "diamond-open", size: 13, color: "#D97706", line: { width: 2.5, color: "#D97706" } },
        text: oot.map(r => `<b>OOT — ${esc(r.batch_id)}</b> (M${r.time_point_month})<br>${esc(r.oot_details)}`),
        hovertemplate: "%{text}<extra></extra>"
      });
    }

    const oos = valid.filter(r => r.statuses[col] === "FAIL");
    if (oos.length) {
      traces.push({
        x: oos.map(r => r.time_point_month), y: oos.map(r => Number(r[col])),
        mode: "markers", name: "Out-of-Spec (FAIL)",
        marker: { symbol: "x", size: 12, color: "#DC2626", line: { width: 2.5, color: "#DC2626" } },
        text: oos.map(r => `<b>FAIL (OOS) — ${esc(r.batch_id)}</b> (M${r.time_point_month})<br>${esc(r.oos_details)}`),
        hovertemplate: "%{text}<extra></extra>"
      });
    }

    const xMin = Math.max(0, Math.min(...valid.map(r => r.time_point_month)) - 0.5);
    const xMax = Math.max(...valid.map(r => r.time_point_month)) + 1.0;
    const lo = spec ? spec.lower_limit : null;
    const hi = spec ? spec.upper_limit : null;
    const hideLo = (tname === "Friability" || tname === "Disintegration" || tname === "Impurities") && lo === 0;
    const hideHi = tname === "Dissolution" && hi === 100;

    if (lo !== null && lo !== undefined && !hideLo) {
      traces.push({ x: [xMin, xMax], y: [lo, lo], mode: "lines", name: `LSL (${lo} ${unit})`, line: { color: "#DC2626", width: 1.8, dash: "dot" }, hoverinfo: "skip" });
    }
    if (hi !== null && hi !== undefined && !hideHi) {
      traces.push({ x: [xMin, xMax], y: [hi, hi], mode: "lines", name: `USL (${hi} ${unit})`, line: { color: "#B91C1C", width: 1.8, dash: "dashdot" }, hoverinfo: "skip" });
    }

    const ys = valid.map(r => Number(r[col]));
    if (lo !== null && lo !== undefined && !hideLo) ys.push(Number(lo));
    if (hi !== null && hi !== undefined && !hideHi) ys.push(Number(hi));
    const yLo = Math.min(...ys), yHi = Math.max(...ys);
    const pad = Math.max((yHi - yLo) * 0.14, (tname === "Friability" || tname === "Impurities") ? 0.08 : 0.25);

    const layout = baseLayout(`${tname} vs Time (${condLabel})`, `${tname} (${unit})`, height);
    layout.yaxis.range = [yLo - pad, yHi + pad];
    if (lo !== null && hi !== null && lo !== undefined && hi !== undefined) {
      layout.shapes = [{ type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: lo, y1: hi, fillcolor: "rgba(16,185,129,0.08)", line: { width: 0 }, layer: "below" }];
    }
    Plotly.newPlot(el, traces, layout, { responsive: true });
  }

  function renderForecastChart(divId, fc, shelfLife, cond, inputLabel, histRows) {
    const el = document.getElementById(divId);
    if (!el) return;
    const ms = fc.curve.months, mn = fc.curve.mean, lo95 = fc.curve.lower_95, hi95 = fc.curve.upper_95;
    const unit = fc.unit, col = fc.column, tname = fc.test_name;
    const traces = [];

    const hValid = histRows.filter(r => isNum(r[col]));
    if (hValid.length) {
      traces.push({
        x: hValid.map(r => r.time_point_month), y: hValid.map(r => Number(r[col])),
        mode: "markers", name: "Historical Batches (Training)",
        marker: { size: 6, color: "rgba(100,116,139,0.45)" },
        hovertemplate: `Historical point<br>Month %{x}<br>${tname}: %{y:.2f} ${unit}<extra></extra>`
      });
    }

    traces.push({
      x: [...ms, ...[...ms].reverse()],
      y: [...hi95, ...[...lo95].reverse()],
      fill: "toself", fillcolor: "rgba(15,118,110,0.14)",
      line: { color: "rgba(0,0,0,0)" }, hoverinfo: "skip", name: "95% Prediction Band"
    });

    traces.push({
      x: ms, y: mn, mode: "lines", name: "Predicted Trend (Mean)",
      line: { color: "#0F766E", width: 3.0 },
      hovertemplate: `<b>Month %{x}</b><br>Predicted ${tname}: %{y:.2f} ${unit}<extra></extra>`
    });

    if (fc.direction === "higher_better") {
      traces.push({ x: ms, y: lo95, mode: "lines", name: "Conservative 95% LCB", line: { color: "#0D9488", width: 1.4, dash: "dot" }, hovertemplate: `Month %{x}<br>95% Lower: %{y:.2f} ${unit}<extra></extra>` });
    } else if (fc.direction === "lower_better") {
      traces.push({ x: ms, y: hi95, mode: "lines", name: "Conservative 95% UCB", line: { color: "#0D9488", width: 1.4, dash: "dot" }, hovertemplate: `Month %{x}<br>95% Upper: %{y:.2f} ${unit}<extra></extra>` });
    }

    if (fc.observed.months.length) {
      traces.push({
        x: fc.observed.months, y: fc.observed.values,
        mode: "markers+lines", name: `Observed (${inputLabel})`,
        line: { color: "#1D4ED8", width: 2.2 },
        marker: { size: 9, color: "#1D4ED8", line: { width: 1.5, color: "#FFFFFF" } },
        hovertemplate: `<b>Observed</b><br>Month %{x}<br>${tname}: %{y:.2f} ${unit}<extra></extra>`
      });
    }

    const hp = fc.horizon_predictions;
    traces.push({
      x: hp.map(p => p.month), y: hp.map(p => p.predicted),
      mode: "markers", name: "Forecast Checkpoints",
      marker: {
        size: 11, symbol: "diamond", line: { width: 1.5, color: "#FFFFFF" },
        color: hp.map(p => p.status === "PASS" ? "#15803D" : (p.status === "AT RISK" ? "#D97706" : "#DC2626"))
      },
      text: hp.map(p => `<b>Forecast Month ${p.month}</b><br>Predicted: ${p.predicted.toFixed(2)} ${unit}<br>95% CI: [${p.lower_95.toFixed(2)}, ${p.upper_95.toFixed(2)}]<br>Status: ${p.status}`),
      hovertemplate: "%{text}<extra></extra>"
    });

    const lo = fc.lower_limit, hi = fc.upper_limit;
    const hideLo = (tname === "Friability" || tname === "Disintegration" || tname === "Impurities") && lo === 0;
    const hideHi = tname === "Dissolution" && hi === 100;
    if (lo !== null && lo !== undefined && !hideLo) {
      traces.push({ x: [ms[0], ms[ms.length - 1]], y: [lo, lo], mode: "lines", name: `Spec LSL (${lo} ${unit})`, line: { color: "#DC2626", width: 2, dash: "dash" }, hoverinfo: "skip" });
    }
    if (hi !== null && hi !== undefined && !hideHi) {
      traces.push({ x: [ms[0], ms[ms.length - 1]], y: [hi, hi], mode: "lines", name: `Spec USL (${hi} ${unit})`, line: { color: "#B91C1C", width: 2, dash: "dashdot" }, hoverinfo: "skip" });
    }

    const ys = [...lo95, ...hi95, ...fc.observed.values];
    if (lo !== null && lo !== undefined && !hideLo) ys.push(Number(lo));
    if (hi !== null && hi !== undefined && !hideHi) ys.push(Number(hi));
    const yLo = Math.min(...ys), yHi = Math.max(...ys);
    const pad = Math.max((yHi - yLo) * 0.12, (tname === "Friability" || tname === "Impurities") ? 0.08 : 0.3);

    const layout = baseLayout(`AI ${tname} Forecast — ${inputLabel} (${cond})`, `${tname} (${unit})`, 390);
    layout.xaxis.dtick = 6;
    layout.yaxis.range = [yLo - pad, yHi + pad];
    layout.shapes = [{ type: "line", x0: shelfLife, x1: shelfLife, xref: "x", yref: "paper", y0: 0, y1: 1, line: { color: "#475569", width: 1.5, dash: "dot" } }];
    layout.annotations = [{
      x: shelfLife, y: 1.0, xref: "x", yref: "paper", text: `Labeled Shelf Life (${shelfLife}m)`,
      showarrow: false, xanchor: "left", yanchor: "top", font: { size: 10, color: "#334155" }, bgcolor: "rgba(255,255,255,0.8)"
    }];
    if (fc.conservative_95_crossing_month !== null && fc.conservative_95_crossing_month <= ms[ms.length - 1]) {
      const ly = (fc.direction === "higher_better" || fc.direction === "range") && lo !== null && lo !== undefined ? lo : hi;
      if (ly !== null && ly !== undefined) {
        layout.annotations.push({
          x: fc.conservative_95_crossing_month, y: ly, text: `95% bound crosses @ M${Math.round(fc.conservative_95_crossing_month)}`,
          showarrow: true, arrowhead: 2, arrowcolor: "#B45309",
          font: { color: "#92400E", size: 11 }, bgcolor: "#FEF3C7", bordercolor: "#F59E0B", borderwidth: 1
        });
      }
    }
    Plotly.newPlot(el, traces, layout, { responsive: true });
  }

  // ---------------- CSV Parsing ----------------
  function normalizeHeader(h) {
    const clean = String(h).trim().toLowerCase().replace(/\([^)]*\)/g, "").replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    return COLUMN_ALIASES[clean] || clean;
  }

  function normalizeCond(c) {
    const s = String(c ?? "").trim();
    const low = s.toLowerCase().replace(/\s+/g, "");
    if (low.includes("40") && low.includes("75")) return "40°C / 75% RH";
    if (low.includes("30") && low.includes("75")) return "30°C / 75% RH";
    if (low.includes("30") && low.includes("65")) return "30°C / 65% RH";
    if (low.includes("25") && low.includes("60")) return "25°C / 60% RH";
    return s;
  }

  function parseCsv(text) {
    const lines = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n").filter(l => l.trim() !== "");
    if (lines.length < 2) return [];
    const splitLine = line => {
      const out = []; let cur = "", q = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') { q = !q; continue; }
        if (ch === "," && !q) { out.push(cur.trim()); cur = ""; continue; }
        cur += ch;
      }
      out.push(cur.trim());
      return out;
    };
    const headers = splitLine(lines[0]).map(normalizeHeader);
    return lines.slice(1).map(l => {
      const vals = splitLine(l);
      const obj = {};
      headers.forEach((h, i) => { obj[h] = vals[i] !== undefined ? vals[i] : ""; });
      return obj;
    });
  }

  function downloadFile(name, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
  }

  // ---------------- Sidebar & Header ----------------
  function renderSidebar() {
    const pSel = document.getElementById("product-select");
    pSel.innerHTML = db.products.map(p =>
      `<option value="${esc(p.product_id)}" ${p.product_id === state.productId ? "selected" : ""}>${esc(p.product_name)} ${esc(p.strength)} [${esc(p.product_id)}]</option>`
    ).join("");

    const batches = getProductBatches(state.productId);
    const bWrap = document.getElementById("batch-checkboxes");
    bWrap.innerHTML = batches.map(b => {
      const chk = state.selectedBatches.includes(b.batch_id) ? "checked" : "";
      return `<label class="side-batch-item"><input type="checkbox" value="${esc(b.batch_id)}" ${chk}/> <span>${esc(b.batch_id)}</span></label>`;
    }).join("") || `<span style="color:#94A3B8;font-size:0.8rem;">No batches</span>`;

    bWrap.querySelectorAll("input[type=checkbox]").forEach(cb => {
      cb.addEventListener("change", () => {
        state.selectedBatches = [...bWrap.querySelectorAll("input:checked")].map(x => x.value);
        renderPage();
      });
    });

    const prod = getProduct(state.productId);
    const cSel = document.getElementById("condition-filter");
    const conds = prod ? [prod.long_term_condition, prod.accelerated_condition, "All"] : ["All"];
    if (!conds.includes(state.conditionFilter)) state.conditionFilter = conds[0];
    cSel.innerHTML = conds.map(c =>
      `<option value="${esc(c)}" ${c === state.conditionFilter ? "selected" : ""}>${esc(c)}</option>`
    ).join("");

    document.querySelectorAll("#nav-list .nav-btn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.page === state.page);
    });
  }

  function renderActiveProductBar() {
    const bar = document.getElementById("active-product-bar");
    const prod = getProduct(state.productId);
    if (!prod) { bar.innerHTML = ""; return; }
    const spMap = getSpecMap(prod.product_id);
    const specLine = Object.entries(spMap).map(([t, s]) =>
      `<strong>${esc(t)}:</strong> ${esc(formatSpecLimit(s))}`
    ).join(`<span class="spec-sep">|</span>`);
    bar.innerHTML = `
      <div class="active-meta">
        <strong>Active Product:</strong> ${esc(prod.product_id)} — <strong>${esc(prod.product_name)} ${esc(prod.strength)} (${esc(prod.dosage_form)})</strong>
        | Packaging: <strong>${esc(prod.packaging_type)}</strong>
        | Labeled Shelf Life: <strong>${prod.shelf_life_months} months</strong>
      </div>
      <div class="spec-line"><strong>Approved Specifications:</strong>&nbsp;&nbsp;${specLine}</div>
    `;
  }

  function kpiHtml(label, value, sub, cls = "") {
    return `<div class="kpi-card"><div class="kpi-label">${esc(label)}</div><div class="kpi-val ${cls}">${esc(value)}</div><div class="kpi-sub">${esc(sub)}</div></div>`;
  }

  // ---------------- Page 1: Overview & Alerts ----------------
  function renderOverview(container) {
    const prod = getProduct(state.productId);
    const { rows } = loadValidatedRows(state.productId, state.selectedBatches, state.conditionFilter);
    const passCnt = rows.filter(r => r.overall_status === "PASS").length;
    const oosCnt = rows.filter(r => r.overall_status === "FAIL").length;
    const ootCnt = rows.filter(r => r.oot_flag).length;
    const passRate = (passCnt + oosCnt) ? (passCnt / (passCnt + oosCnt) * 100) : 100;

    const alerts = rows.filter(r => r.overall_status === "FAIL" || r.oot_flag);
    const condRisk = state.conditionFilter === "All" ? prod.long_term_condition : state.conditionFilter;
    const riskRows = getProductBatches(prod.product_id).map(b => {
      const pr = runPrediction(prod.product_id, condRisk, b.batch_id, null, [24], "auto");
      if (!pr.ok) return null;
      const a24 = pr.forecasts.Assay?.horizon_predictions?.find(h => h.month === 24);
      const d24 = pr.forecasts.Dissolution?.horizon_predictions?.find(h => h.month === 24);
      const i24 = pr.forecasts.Impurities?.horizon_predictions?.find(h => h.month === 24);
      return {
        batch_id: b.batch_id, latest: pr.latest_observed_month,
        a24: a24 ? `${a24.predicted.toFixed(2)}%` : "—",
        d24: d24 ? `${d24.predicted.toFixed(1)}%` : "—",
        i24: i24 ? `${i24.predicted.toFixed(2)}%` : "—",
        sl: pr.estimated_shelf_life_95_months !== null ? `${Math.round(pr.estimated_shelf_life_95_months)} mo` : `>${Math.max(36, prod.shelf_life_months)} mo`,
        score: pr.risk_score, level: pr.risk_level
      };
    }).filter(Boolean);

    container.innerHTML = `
      <div class="grid-6">
        ${kpiHtml("Products", String(db.products.length), "Tablet Master")}
        ${kpiHtml("Batches (View)", String(state.selectedBatches.length), `of ${getProductBatches(prod.product_id).length} for product`)}
        ${kpiHtml("Test Points", String(rows.length), state.conditionFilter)}
        ${kpiHtml("Pass Rate", `${passRate.toFixed(1)}%`, "Product-specific limits", passRate >= 95 ? "text-pass" : (passRate >= 85 ? "text-warn" : "text-fail"))}
        ${kpiHtml("OOS Flags", String(oosCnt), "Spec breaches (FAIL)", oosCnt > 0 ? "text-fail" : "text-pass")}
        ${kpiHtml("OOT Alerts", String(ootCnt), "Sudden shifts / outliers", ootCnt > 0 ? "text-warn" : "text-pass")}
      </div>

      <h3 class="section-title">Active Quality Alerts (OOS &amp; OOT)</h3>
      ${alerts.length === 0 ? `<div class="notice success">All selected measurements are PASS and within normal historical trends.</div>` : `
        <div class="table-wrap"><table>
          <thead><tr><th>Batch</th><th>Condition</th><th>Month</th><th>Status</th><th>Assay (%)</th><th>Diss. (%)</th><th>Impurities (%)</th><th>OOS Reason</th><th>OOT Warning</th></tr></thead>
          <tbody>${alerts.map(r => `<tr>
            <td><strong>${esc(r.batch_id)}</strong></td><td>${esc(r.storage_condition)}</td><td>${r.time_point_month}</td>
            <td class="${r.overall_status === "FAIL" ? "text-fail" : "text-warn"}">${esc(r.overall_status)}</td>
            <td>${fmtNum(r.assay)}</td><td>${fmtNum(r.dissolution)}</td><td>${fmtNum(r.impurities)}</td>
            <td class="wrap-cell">${esc(r.oos_details || "—")}</td><td class="wrap-cell">${esc(r.oot_details || "—")}</td>
          </tr>`).join("")}</tbody>
        </table></div>
      `}

      <h3 class="section-title">Batch Risk Snapshot (${esc(condRisk)})</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Batch ID</th><th>Latest Month</th><th>Pred. Assay @24m</th><th>Pred. Diss. @24m</th><th>Pred. Imp. @24m</th><th>Est. Shelf Life (95% LCB)</th><th>Risk Score</th><th>Risk Level</th></tr></thead>
        <tbody>${riskRows.map(r => `<tr>
          <td><strong>${esc(r.batch_id)}</strong></td><td>${r.latest}</td><td>${r.a24}</td><td>${r.d24}</td><td>${r.i24}</td><td>${r.sl}</td><td>${r.score}/100</td>
          <td class="${r.level === "Low" ? "text-pass" : (r.level === "Medium" ? "text-warn" : "text-fail")}">${r.level}</td>
        </tr>`).join("")}</tbody>
      </table></div>

      <details style="margin-top:14px;">
        <summary>View Complete Validated Results Table (${rows.length} rows)</summary>
        <div class="table-wrap" style="margin-top:10px;"><table>
          <thead><tr><th>Batch</th><th>Condition</th><th>Month</th><th>Assay</th><th>Diss.</th><th>Imp.</th><th>Hardness</th><th>Fria.</th><th>DT</th><th>Status</th><th>OOT</th><th>Notes</th></tr></thead>
          <tbody>${rows.map(r => `<tr>
            <td>${esc(r.batch_id)}</td><td>${esc(r.storage_condition)}</td><td>${r.time_point_month}</td>
            <td>${fmtNum(r.assay)}</td><td>${fmtNum(r.dissolution)}</td><td>${fmtNum(r.impurities)}</td>
            <td>${fmtNum(r.hardness)}</td><td>${fmtNum(r.friability)}</td><td>${fmtNum(r.disintegration)}</td>
            <td class="${r.overall_status === "FAIL" ? "text-fail" : "text-pass"}">${r.overall_status}</td>
            <td>${r.oot_flag ? "Yes" : "No"}</td><td class="wrap-cell">${esc(r.notes || "")}</td>
          </tr>`).join("")}</tbody>
        </table></div>
      </details>
    `;
  }

  // ---------------- Page 2: Trend Charts ----------------
  function renderTrends(container) {
    const prod = getProduct(state.productId);
    const { rows, specMap } = loadValidatedRows(state.productId, state.selectedBatches, state.conditionFilter);

    container.innerHTML = `
      <h3 class="section-title">Interactive Stability Trend Charts</h3>
      <p class="section-sub">Product-specific specification limits (dotted/dashed red lines), red X marker = Out-of-Spec (FAIL), amber hollow diamond = Out-of-Trend (OOT).</p>
      <div class="controls-panel" style="display:flex;gap:18px;align-items:center;flex-wrap:wrap;">
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-weight:600;">
          <input type="checkbox" id="chk-split" ${state.compareSplit ? "checked" : ""} />
          Side-by-side Long-Term vs Accelerated comparison
        </label>
        ${state.compareSplit ? `<div class="field" style="width:200px;"><select id="sel-cmp-param">${FORECAST_PARAMS.map(p => `<option ${p === state.compareParam ? "selected" : ""}>${p}</option>`).join("")}</select></div>` : ""}
      </div>
      <div id="charts-area"></div>
    `;

    document.getElementById("chk-split").addEventListener("change", e => {
      state.compareSplit = e.target.checked;
      renderTrends(container);
    });
    const cp = document.getElementById("sel-cmp-param");
    if (cp) cp.addEventListener("change", e => { state.compareParam = e.target.value; renderTrends(container); });

    const area = document.getElementById("charts-area");
    if (state.compareSplit) {
      area.innerHTML = `<div class="grid-2"><div class="chart-box" id="ch-lt"></div><div class="chart-box" id="ch-ac"></div></div>`;
      const lt = loadValidatedRows(prod.product_id, state.selectedBatches, prod.long_term_condition);
      const ac = loadValidatedRows(prod.product_id, state.selectedBatches, prod.accelerated_condition);
      renderTrendChart("ch-lt", lt.rows, state.compareParam, specMap[state.compareParam], prod.long_term_condition, 380);
      renderTrendChart("ch-ac", ac.rows, state.compareParam, specMap[state.compareParam], prod.accelerated_condition, 380);
    } else {
      area.innerHTML = `
        <div class="grid-2"><div class="chart-box" id="ch-assay"></div><div class="chart-box" id="ch-diss"></div></div>
        <div class="grid-2"><div class="chart-box" id="ch-hard"></div><div class="chart-box" id="ch-fria"></div></div>
        <div class="grid-2"><div class="chart-box" id="ch-dt"></div><div class="chart-box" id="ch-imp"></div></div>
      `;
      renderTrendChart("ch-assay", rows, "Assay", specMap.Assay, state.conditionFilter);
      renderTrendChart("ch-diss", rows, "Dissolution", specMap.Dissolution, state.conditionFilter);
      renderTrendChart("ch-hard", rows, "Hardness", specMap.Hardness, state.conditionFilter);
      renderTrendChart("ch-fria", rows, "Friability", specMap.Friability, state.conditionFilter);
      renderTrendChart("ch-dt", rows, "Disintegration", specMap.Disintegration, state.conditionFilter);
      renderTrendChart("ch-imp", rows, "Impurities", specMap.Impurities, state.conditionFilter);
    }
  }

  // ---------------- Page 3: AI Effectiveness Predictor ----------------
  function renderPredictor(container) {
    const prod = getProduct(state.productId);
    const condOpts = [prod.long_term_condition, prod.accelerated_condition];
    if (!condOpts.includes(state.predCond)) state.predCond = condOpts[0];

    const batches = getProductBatches(prod.product_id).map(b => b.batch_id);
    if (state.predBatch === null || (state.predBatch !== "" && !batches.includes(state.predBatch))) {
      state.predBatch = batches.find(b => b.includes("2601") || b.includes("2501")) || batches[0] || "";
    }

    const horizons = [12, 18, 24, 30, 36, 42, 48].filter(m => m <= state.predHorizonMax);
    const targetBatch = state.predMode === "existing" ? (state.predBatch || null) : null;
    const manualPts = state.predMode === "manual" ? state.manualPoints.filter(p => isNum(p.time_point_month)) : null;

    const res = runPrediction(prod.product_id, state.predCond, targetBatch, manualPts, horizons, state.predModel);

    let html = `
      <h3 class="section-title">AI Medicine Strength &amp; Shelf-Life Predictor</h3>
      <p class="section-sub">Strictly isolated per product: trains only on historical <strong>${esc(prod.product_name)} ${esc(prod.strength)}</strong> batches under the chosen storage condition.</p>
      <div class="controls-panel">
        <div class="grid-4" style="margin-bottom:8px;">
          <div class="field">
            <label>Input Mode</label>
            <div class="radio-row">
              <label><input type="radio" name="pmode" value="existing" ${state.predMode === "existing" ? "checked" : ""}/> Existing Batch</label>
              <label><input type="radio" name="pmode" value="manual" ${state.predMode === "manual" ? "checked" : ""}/> Manual 6–12m</label>
            </div>
          </div>
          <div class="field">
            <label for="pred-cond">Storage Condition</label>
            <select id="pred-cond">${condOpts.map(c => `<option value="${esc(c)}" ${c === state.predCond ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>
          </div>
          <div class="field">
            <label for="pred-model">Model Type</label>
            <select id="pred-model">
              <option value="auto" ${state.predModel === "auto" ? "selected" : ""}>Auto (Best CV)</option>
              <option value="linear" ${state.predModel === "linear" ? "selected" : ""}>Linear Kinetics (ICH Q1E)</option>
              <option value="ridge_poly" ${state.predModel === "ridge_poly" ? "selected" : ""}>Ridge Polynomial (Deg 2)</option>
            </select>
          </div>
          <div class="field">
            <label for="pred-horizon">Predict up to: ${state.predHorizonMax} Months</label>
            <input type="range" id="pred-horizon" min="24" max="48" step="6" value="${state.predHorizonMax}" />
          </div>
        </div>
        ${state.predMode === "existing" ? `
          <div class="field" style="max-width:360px;">
            <label for="pred-batch">Select Batch to Predict</label>
            <select id="pred-batch">
              <option value="" ${state.predBatch === "" ? "selected" : ""}>(Product Average)</option>
              ${batches.map(b => `<option value="${esc(b)}" ${b === state.predBatch ? "selected" : ""}>${esc(b)}</option>`).join("")}
            </select>
          </div>
        ` : `
          <div class="table-wrap"><table>
            <thead><tr><th>Month</th><th>Assay (%)</th><th>Dissolution (%)</th><th>Impurities (%)</th><th>Hardness</th><th>Friability (%)</th><th>DT (min)</th><th></th></tr></thead>
            <tbody id="manual-tbody">${state.manualPoints.map((pt, i) => `<tr>
              <td><input data-i="${i}" data-k="time_point_month" type="number" value="${pt.time_point_month ?? ""}"/></td>
              <td><input data-i="${i}" data-k="assay" type="number" step="0.1" value="${pt.assay ?? ""}"/></td>
              <td><input data-i="${i}" data-k="dissolution" type="number" step="0.1" value="${pt.dissolution ?? ""}"/></td>
              <td><input data-i="${i}" data-k="impurities" type="number" step="0.01" value="${pt.impurities ?? ""}"/></td>
              <td><input data-i="${i}" data-k="hardness" type="number" step="0.1" value="${pt.hardness ?? ""}"/></td>
              <td><input data-i="${i}" data-k="friability" type="number" step="0.01" value="${pt.friability ?? ""}"/></td>
              <td><input data-i="${i}" data-k="disintegration" type="number" step="0.1" value="${pt.disintegration ?? ""}"/></td>
              <td><button class="btn btn-sm btn-danger" data-del="${i}">Remove</button></td>
            </tr>`).join("")}</tbody>
          </table></div>
          <div style="margin-top:8px;display:flex;gap:8px;">
            <button class="btn btn-sm" id="btn-add-pt">Add Time Point</button>
            <button class="btn btn-sm btn-primary" id="btn-run-manual">Recalculate Prediction</button>
          </div>
        `}
      </div>
    `;

    if (!res.ok) {
      html += `<div class="notice error">${esc(res.error)}</div>`;
      container.innerHTML = html;
      bindPredControls(container);
      return;
    }

    const avail = FORECAST_PARAMS.filter(p => res.forecasts[p]?.available);
    if (!avail.includes(state.predActiveTab)) state.predActiveTab = avail[0] || "Assay";

    const a24 = res.forecasts.Assay?.horizon_predictions?.find(h => h.month === 24);
    const d24 = res.forecasts.Dissolution?.horizon_predictions?.find(h => h.month === 24);
    const i24 = res.forecasts.Impurities?.horizon_predictions?.find(h => h.month === 24);
    const rCls = res.risk_level === "Low" ? "text-pass" : (res.risk_level === "Medium" ? "text-warn" : "text-fail");

    html += `
      <div class="summary-bar">
        <strong>Prediction Summary:</strong> <span class="${rCls}">${res.risk_level} Risk (${res.risk_score}/100)</span>
        &nbsp;|&nbsp; Trained on <strong>${res.historical_batches_used}</strong> historical <strong>${esc(res.product_id)}</strong> batch(es) (${res.historical_rows_used} points)
        &nbsp;|&nbsp; Latest input: <strong>Month ${res.latest_observed_month}</strong>
      </div>
      <div class="grid-5">
        ${kpiHtml("Pred. Assay @ 24m", a24 ? `${a24.predicted.toFixed(2)}%` : "—", a24 ? `95% CI [${a24.lower_95.toFixed(1)}, ${a24.upper_95.toFixed(1)}]` : "", a24?.status === "FAIL" ? "text-fail" : "")}
        ${kpiHtml("Pred. Impurities @ 24m", i24 ? `${i24.predicted.toFixed(2)}%` : "—", i24 && res.forecasts.Impurities.upper_limit !== null ? `Spec ≤ ${res.forecasts.Impurities.upper_limit}%` : "No impurity data", i24?.status === "FAIL" ? "text-fail" : (i24?.status === "AT RISK" ? "text-warn" : ""))}
        ${kpiHtml("Pred. Diss. @ 24m", d24 ? `${d24.predicted.toFixed(1)}%` : "—", d24 && res.forecasts.Dissolution.lower_limit !== null ? `Spec ≥ ${res.forecasts.Dissolution.lower_limit}%` : "No dissolution data", d24?.status === "FAIL" ? "text-fail" : "")}
        ${kpiHtml("Est. Shelf Life (95% LCB)", res.estimated_shelf_life_95_months !== null ? `${Math.round(res.estimated_shelf_life_95_months)} mo` : `>${state.predHorizonMax} mo`, res.estimated_shelf_life_mean_months !== null ? `Mean crossing: ${Math.round(res.estimated_shelf_life_mean_months)} mo` : `Labeled: ${res.labeled_shelf_life_months} mo`, rCls)}
        ${kpiHtml("Remaining Shelf Life", res.remaining_shelf_life_95_months !== null ? `${Math.round(res.remaining_shelf_life_95_months)} mo` : `>${Math.max(0, state.predHorizonMax - Math.round(res.latest_observed_month))} mo`, `From Month ${res.latest_observed_month} (conservative)`, rCls)}
      </div>

      <h3 class="section-title">Forecast Trajectory &amp; 95% Confidence Band</h3>
      <div class="tabs">${avail.map(p => `<button class="tab-btn ${p === state.predActiveTab ? "active" : ""}" data-ptab="${p}">${p}</button>`).join("")}</div>
      <div class="chart-box" id="forecast-chart"></div>
      <div id="forecast-meta"></div>

      <h3 class="section-title">Explanation: How It Happened, Why It Happened &amp; How to Prevent It</h3>
      <p style="margin-top:0;"><strong>Executive Summary:</strong> ${mdBoldToHtml(res.explanation.summary)}</p>
      <div class="grid-3">
        <div class="explain-card"><h4>How It Happened</h4><ul>${res.explanation.how_it_happened.map(p => `<li>${mdBoldToHtml(p)}</li>`).join("")}</ul></div>
        <div class="explain-card why"><h4>Why It Happened</h4><ul>${res.explanation.why_it_happened.map(p => `<li>${mdBoldToHtml(p)}</li>`).join("")}</ul></div>
        <div class="explain-card prevent"><h4>How to Prevent It (CAPA)</h4><ul>${res.explanation.how_to_prevent.map(p => `<li>${mdBoldToHtml(p)}</li>`).join("")}</ul></div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap;">
        <details style="flex:1;min-width:260px;margin:0;">
          <summary>View Risk Score Factor Breakdown</summary>
          <ul style="margin:8px 0 0 0;padding-left:18px;">${res.risk_factors.map(f => `<li>${esc(f)}</li>`).join("")}</ul>
        </details>
        <button class="btn btn-primary" id="btn-dl-report">Download Prediction Report (.md)</button>
      </div>
    `;

    container.innerHTML = html;
    bindPredControls(container, res);
    renderForecastTab(res);
  }

  function renderForecastTab(res) {
    const fc = res.forecasts[state.predActiveTab];
    if (!fc) return;
    renderForecastChart("forecast-chart", fc, res.labeled_shelf_life_months, res.storage_condition, res.input_label, res.histRows);
    const metaDiv = document.getElementById("forecast-meta");
    if (!metaDiv) return;
    metaDiv.innerHTML = `
      <div class="grid-4">
        ${kpiHtml("Model Selected", fc.model_used.replace("_", " "), `${fc.n_batches} historical batch(es)`)}
        ${kpiHtml("Fit R² Score", fc.r2.toFixed(3), "Historical per-product fit")}
        ${kpiHtml("Fit MAE", `${fc.mae.toFixed(3)} ${fc.unit}`, "Mean absolute error")}
        ${kpiHtml("Change Rate", `${fc.slope_per_month >= 0 ? "+" : ""}${fc.slope_per_month.toFixed(4)} ${fc.unit}/mo`, "Batch-calibrated slope")}
      </div>
      <p class="section-sub">${esc(fc.calibration_note)}</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Month</th><th>Predicted (${esc(fc.unit)})</th><th>95% Lower</th><th>95% Upper</th><th>Projected Status</th></tr></thead>
        <tbody>${fc.horizon_predictions.map(h => `<tr>
          <td><strong>${h.month}</strong></td><td>${h.predicted.toFixed(2)}</td><td>${h.lower_95.toFixed(2)}</td><td>${h.upper_95.toFixed(2)}</td>
          <td class="${h.status === "PASS" ? "text-pass" : (h.status === "AT RISK" ? "text-warn" : "text-fail")}">${h.status}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    `;
  }

  function bindPredControls(container, res) {
    container.querySelectorAll("input[name=pmode]").forEach(r => r.addEventListener("change", e => {
      state.predMode = e.target.value; renderPredictor(container);
    }));
    const cSel = document.getElementById("pred-cond");
    if (cSel) cSel.addEventListener("change", e => { state.predCond = e.target.value; renderPredictor(container); });
    const mSel = document.getElementById("pred-model");
    if (mSel) mSel.addEventListener("change", e => { state.predModel = e.target.value; renderPredictor(container); });
    const hInp = document.getElementById("pred-horizon");
    if (hInp) hInp.addEventListener("input", e => { state.predHorizonMax = Number(e.target.value); renderPredictor(container); });
    const bSel = document.getElementById("pred-batch");
    if (bSel) bSel.addEventListener("change", e => { state.predBatch = e.target.value; renderPredictor(container); });

    container.querySelectorAll("#manual-tbody input").forEach(inp => {
      inp.addEventListener("change", e => {
        const i = Number(e.target.dataset.i), k = e.target.dataset.k;
        state.manualPoints[i][k] = e.target.value === "" ? null : Number(e.target.value);
      });
    });
    container.querySelectorAll("[data-del]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.manualPoints.splice(Number(btn.dataset.del), 1);
        renderPredictor(container);
      });
    });
    const addBtn = document.getElementById("btn-add-pt");
    if (addBtn) addBtn.addEventListener("click", () => {
      const lastM = state.manualPoints.length ? Number(state.manualPoints[state.manualPoints.length - 1].time_point_month || 0) : -3;
      state.manualPoints.push({ time_point_month: lastM + 6, assay: null, dissolution: null, impurities: null, hardness: null, friability: null, disintegration: null });
      renderPredictor(container);
    });
    const runBtn = document.getElementById("btn-run-manual");
    if (runBtn) runBtn.addEventListener("click", () => renderPredictor(container));

    container.querySelectorAll("[data-ptab]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.predActiveTab = btn.dataset.ptab;
        container.querySelectorAll("[data-ptab]").forEach(b => b.classList.toggle("active", b === btn));
        if (res) renderForecastTab(res);
      });
    });

    const dlBtn = document.getElementById("btn-dl-report");
    if (dlBtn && res) {
      dlBtn.addEventListener("click", () => {
        const lines = [
          `# PharmaStability AI — Prediction Report`,
          `**Product:** ${res.product_name} (${res.product_id})`,
          `**Input:** ${res.input_label}`,
          `**Storage Condition:** ${res.storage_condition}`,
          `**Risk:** ${res.risk_level} (${res.risk_score}/100)`,
          ``, `## Forecasts`, `| Parameter | Month | Predicted | 95% CI | Status |`, `|---|---:|---:|---:|---|`
        ];
        for (const p of FORECAST_PARAMS) {
          const fc = res.forecasts[p];
          if (!fc?.available) continue;
          for (const h of fc.horizon_predictions) {
            lines.push(`| ${p} (${fc.unit}) | ${h.month} | ${h.predicted.toFixed(2)} | [${h.lower_95.toFixed(2)}, ${h.upper_95.toFixed(2)}] | ${h.status} |`);
          }
        }
        lines.push(``, `## How It Happened`, ...res.explanation.how_it_happened.map(x => `- ${x}`));
        lines.push(``, `## Why It Happened`, ...res.explanation.why_it_happened.map(x => `- ${x}`));
        lines.push(``, `## How to Prevent It (CAPA)`, ...res.explanation.how_to_prevent.map(x => `- ${x}`));
        downloadFile(`${res.product_id}_${res.batch_id || "forecast"}_report.md`, lines.join("\n"), "text/markdown");
      });
    }
  }

  // ---------------- Page 4: Upload CSV ----------------
  function renderUpload(container) {
    const prod = getProduct(state.productId);
    const batches = getProductBatches(prod.product_id).map(b => b.batch_id);
    const spMap = getSpecMap(prod.product_id);

    container.innerHTML = `
      <h3 class="section-title">Upload Stability Data — ${esc(prod.product_id)} (${esc(prod.product_name)})</h3>
      <p class="section-sub">Upload a CSV file directly in your browser. Headers like <code>Batch No</code>, <code>Assay (%)</code>, <code>Month</code>, <code>Condition</code> are automatically mapped and validated against this product's exact specifications. Saved locally in browser storage.</p>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:14px;">
        <button class="btn" id="btn-dl-tpl">Download CSV Template</button>
        <input type="file" id="csv-file" accept=".csv" />
      </div>
      <div id="upload-preview"></div>

      <h3 class="section-title" style="margin-top:22px;">Quick Manual Single Entry</h3>
      <form id="manual-entry-form" class="card">
        <div class="grid-4">
          <div class="field"><label>Batch</label><select id="me-batch">${batches.map(b => `<option>${esc(b)}</option>`).join("")}</select></div>
          <div class="field"><label>Condition</label><select id="me-cond"><option>${esc(prod.long_term_condition)}</option><option>${esc(prod.accelerated_condition)}</option></select></div>
          <div class="field"><label>Month</label><input id="me-month" type="number" step="1" min="0" value="18" required /></div>
          <div class="field"><label>Tested Date</label><input id="me-date" type="date" value="${new Date().toISOString().slice(0, 10)}" /></div>
        </div>
        <div class="grid-6">
          <div class="field"><label>Assay (%)</label><input id="me-assay" type="number" step="0.01" value="98.5" /></div>
          <div class="field"><label>Dissolution (%)</label><input id="me-diss" type="number" step="0.01" value="91.0" /></div>
          <div class="field"><label>Impurities (%)</label><input id="me-imp" type="number" step="0.01" value="0.35" /></div>
          <div class="field"><label>Hardness</label><input id="me-hard" type="number" step="0.01" value="6.8" /></div>
          <div class="field"><label>Friability (%)</label><input id="me-fria" type="number" step="0.01" value="0.35" /></div>
          <div class="field"><label>DT (min)</label><input id="me-dt" type="number" step="0.01" value="6.5" /></div>
        </div>
        <div class="field" style="margin-bottom:10px;"><label>Notes</label><input id="me-notes" type="text" placeholder="e.g., 18-month scheduled stability pull" /></div>
        <button class="btn btn-primary" type="submit">Save Measurement</button>
        <div id="me-msg"></div>
      </form>
    `;

    document.getElementById("btn-dl-tpl").addEventListener("click", () => {
      const csv = [
        "product_id,batch_id,storage_condition,time_point_month,assay,dissolution,impurities,hardness,friability,disintegration,notes",
        `${prod.product_id},${prod.product_id}-NEW01,${prod.long_term_condition},0,99.8,94.2,0.12,6.4,0.28,5.5,Initial release`,
        `${prod.product_id},${prod.product_id}-NEW01,${prod.long_term_condition},6,98.7,91.8,0.25,6.7,0.34,6.4,6m pull`,
        `${prod.product_id},${prod.product_id}-NEW01,${prod.long_term_condition},12,97.6,89.5,0.40,6.9,0.39,7.1,12m pull`
      ].join("\n");
      downloadFile(`${prod.product_id}_stability_template.csv`, csv, "text/csv");
    });

    document.getElementById("csv-file").addEventListener("change", async e => {
      const file = e.target.files[0];
      if (!file) return;
      const parsed = parseCsv(await file.text());
      state.uploadPreview = parsed;
      const prevDiv = document.getElementById("upload-preview");
      if (!parsed.length || !("batch_id" in parsed[0]) || !("time_point_month" in parsed[0])) {
        prevDiv.innerHTML = `<div class="notice error">CSV must contain at least batch_id, storage_condition, and time_point_month columns.</div>`;
        return;
      }
      const checked = parsed.map(r => {
        const fails = [];
        for (const [tname, meta] of Object.entries(db.test_parameters)) {
          const sp = spMap[tname];
          if (sp && isNum(r[meta.column])) {
            const [st, reason] = checkSpec(r[meta.column], sp.lower_limit, sp.upper_limit);
            if (st === "FAIL") fails.push(`${tname}: ${reason}`);
          }
        }
        return { ...r, _status: fails.length ? "FAIL (OOS)" : "PASS", _notes: fails.join("; ") };
      });
      prevDiv.innerHTML = `
        <div class="notice success">Loaded ${checked.length} rows from <strong>${esc(file.name)}</strong>. Review validation below and commit.</div>
        <div class="table-wrap"><table>
          <thead><tr><th>Status</th><th>Batch</th><th>Condition</th><th>Month</th><th>Assay</th><th>Diss.</th><th>Imp.</th><th>Issues</th></tr></thead>
          <tbody>${checked.map(r => `<tr>
            <td class="${r._status === "PASS" ? "text-pass" : "text-fail"}">${r._status}</td>
            <td>${esc(r.batch_id)}</td><td>${esc(normalizeCond(r.storage_condition))}</td><td>${esc(r.time_point_month)}</td>
            <td>${esc(r.assay || "—")}</td><td>${esc(r.dissolution || "—")}</td><td>${esc(r.impurities || "—")}</td><td class="wrap-cell">${esc(r._notes)}</td>
          </tr>`).join("")}</tbody>
        </table></div>
        <button class="btn btn-primary" id="btn-commit-csv" style="margin-top:10px;">Commit Validated Data</button>
      `;
      document.getElementById("btn-commit-csv").addEventListener("click", () => {
        let ins = 0, upd = 0;
        for (const r of parsed) {
          const bid = String(r.batch_id || "").trim();
          const cond = normalizeCond(r.storage_condition || prod.long_term_condition);
          const m = Number(r.time_point_month);
          if (!bid || !Number.isFinite(m)) continue;
          if (!db.batches.find(b => b.batch_id === bid)) {
            db.batches.push({ batch_id: bid, product_id: prod.product_id, manufacturing_date: new Date().toISOString().slice(0, 10), expiry_date: "", batch_size: "Uploaded", packaging_type: prod.packaging_type, notes: "Created via CSV upload" });
          }
          const rec = {
            batch_id: bid, storage_condition: cond, time_point_month: m,
            assay: isNum(r.assay) ? Number(r.assay) : null,
            dissolution: isNum(r.dissolution) ? Number(r.dissolution) : null,
            impurities: isNum(r.impurities) ? Number(r.impurities) : null,
            hardness: isNum(r.hardness) ? Number(r.hardness) : null,
            friability: isNum(r.friability) ? Number(r.friability) : null,
            disintegration: isNum(r.disintegration) ? Number(r.disintegration) : null,
            tested_date: r.tested_date || null, notes: r.notes || "CSV upload"
          };
          const ex = db.results.find(x => x.batch_id === bid && x.storage_condition === cond && x.time_point_month === m);
          if (ex) { Object.assign(ex, rec); upd++; } else { db.results.push(rec); ins++; }
        }
        saveDb();
        state.selectedBatches = getProductBatches(prod.product_id).map(b => b.batch_id);
        renderSidebar();
        prevDiv.innerHTML = `<div class="notice success">Committed! Inserted: <strong>${ins}</strong> | Updated: <strong>${upd}</strong>. Switch to Overview or AI Predictor to inspect.</div>`;
      });
    });

    document.getElementById("manual-entry-form").addEventListener("submit", e => {
      e.preventDefault();
      const bid = document.getElementById("me-batch").value;
      const cond = document.getElementById("me-cond").value;
      const m = Number(document.getElementById("me-month").value);
      const valOrNull = id => { const v = document.getElementById(id).value; return v === "" ? null : Number(v); };
      const rec = {
        batch_id: bid, storage_condition: cond, time_point_month: m,
        assay: valOrNull("me-assay"), dissolution: valOrNull("me-diss"), impurities: valOrNull("me-imp"),
        hardness: valOrNull("me-hard"), friability: valOrNull("me-fria"), disintegration: valOrNull("me-dt"),
        tested_date: document.getElementById("me-date").value || null,
        notes: document.getElementById("me-notes").value || "Manual entry"
      };
      const ex = db.results.find(x => x.batch_id === bid && x.storage_condition === cond && x.time_point_month === m);
      if (ex) Object.assign(ex, rec); else db.results.push(rec);
      saveDb();
      document.getElementById("me-msg").innerHTML = `<div class="notice success">Saved Month ${m} result for <strong>${esc(bid)}</strong> (${esc(cond)}).</div>`;
    });
  }

  // ---------------- Page 5: Product & Batch Master ----------------
  function renderMaster(container) {
    const prod = getProduct(state.productId);
    const spMap = getSpecMap(prod.product_id);
    const batches = getProductBatches(prod.product_id);

    container.innerHTML = `
      <div class="tabs">
        <button class="tab-btn ${state.masterTab === "products" ? "active" : ""}" data-mtab="products">Product Master</button>
        <button class="tab-btn ${state.masterTab === "specs" ? "active" : ""}" data-mtab="specs">Specification Master</button>
        <button class="tab-btn ${state.masterTab === "batches" ? "active" : ""}" data-mtab="batches">Batch Master</button>
      </div>
      <div id="master-area"></div>
    `;

    container.querySelectorAll("[data-mtab]").forEach(btn => btn.addEventListener("click", () => {
      state.masterTab = btn.dataset.mtab; renderMaster(container);
    }));

    const area = document.getElementById("master-area");
    if (state.masterTab === "products") {
      area.innerHTML = `
        <h3 class="section-title">Existing Products</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>ID</th><th>Name</th><th>Strength</th><th>Form</th><th>Packaging</th><th>Shelf Life</th><th>Long-Term</th><th>Accelerated</th></tr></thead>
          <tbody>${db.products.map(p => `<tr>
            <td><strong>${esc(p.product_id)}</strong></td><td>${esc(p.product_name)}</td><td>${esc(p.strength)}</td>
            <td>${esc(p.dosage_form)}</td><td>${esc(p.packaging_type)}</td><td>${p.shelf_life_months} mo</td>
            <td>${esc(p.long_term_condition)}</td><td>${esc(p.accelerated_condition)}</td>
          </tr>`).join("")}</tbody>
        </table></div>
        <h3 class="section-title">Add New Product</h3>
        <form id="add-prod-form" class="card">
          <div class="grid-3">
            <div class="field"><label>Product ID*</label><input id="np-id" placeholder="e.g., AML-5" required /></div>
            <div class="field"><label>Product Name*</label><input id="np-name" placeholder="e.g., Amlodipine" required /></div>
            <div class="field"><label>Strength*</label><input id="np-str" placeholder="e.g., 5 mg" required /></div>
          </div>
          <div class="grid-4">
            <div class="field"><label>Packaging</label><input id="np-pack" value="Alu-Alu Blister" /></div>
            <div class="field"><label>Shelf Life (Months)</label><input id="np-sl" type="number" value="24" min="6" /></div>
            <div class="field"><label>Assay LSL / USL (%)</label><div style="display:flex;gap:4px;"><input id="np-alo" type="number" step="0.5" value="95" /><input id="np-ahi" type="number" step="0.5" value="105" /></div></div>
            <div class="field"><label>Diss. LSL / Imp. USL (%)</label><div style="display:flex;gap:4px;"><input id="np-dlo" type="number" step="1" value="80" /><input id="np-ihi" type="number" step="0.1" value="2.0" /></div></div>
          </div>
          <button class="btn btn-primary" type="submit">Create Product &amp; Specifications</button>
          <div id="np-msg"></div>
        </form>
      `;
      document.getElementById("add-prod-form").addEventListener("submit", e => {
        e.preventDefault();
        const pid = document.getElementById("np-id").value.trim().toUpperCase();
        if (getProduct(pid)) {
          document.getElementById("np-msg").innerHTML = `<div class="notice error">Product ID ${esc(pid)} already exists.</div>`;
          return;
        }
        db.products.push({
          product_id: pid, product_name: document.getElementById("np-name").value.trim(),
          strength: document.getElementById("np-str").value.trim(), dosage_form: "Tablet",
          packaging_type: document.getElementById("np-pack").value.trim(),
          shelf_life_months: Number(document.getElementById("np-sl").value),
          long_term_condition: "30°C / 75% RH", accelerated_condition: "40°C / 75% RH", description: "User-added product"
        });
        db.specifications.push(
          { product_id: pid, test_name: "Assay", lower_limit: Number(document.getElementById("np-alo").value), upper_limit: Number(document.getElementById("np-ahi").value), unit: "%" },
          { product_id: pid, test_name: "Dissolution", lower_limit: Number(document.getElementById("np-dlo").value), upper_limit: 100, unit: "%" },
          { product_id: pid, test_name: "Impurities", lower_limit: 0, upper_limit: Number(document.getElementById("np-ihi").value), unit: "%" },
          { product_id: pid, test_name: "Hardness", lower_limit: 5, upper_limit: 8, unit: "kg/cm²" },
          { product_id: pid, test_name: "Friability", lower_limit: 0, upper_limit: 1, unit: "%" },
          { product_id: pid, test_name: "Disintegration", lower_limit: 0, upper_limit: 15, unit: "min" }
        );
        saveDb();
        state.productId = pid;
        state.selectedBatches = [];
        renderSidebar(); renderActiveProductBar(); renderMaster(container);
      });
    } else if (state.masterTab === "specs") {
      const specs = Object.entries(spMap);
      area.innerHTML = `
        <h3 class="section-title">Edit Specifications — ${esc(prod.product_id)}</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Test Name</th><th>Lower Limit (LSL)</th><th>Upper Limit (USL)</th><th>Unit</th></tr></thead>
          <tbody id="spec-tbody">${specs.map(([t, s], i) => `<tr>
            <td><strong>${esc(t)}</strong></td>
            <td><input data-si="${i}" data-sk="lower_limit" type="number" step="0.1" value="${s.lower_limit ?? ""}" /></td>
            <td><input data-si="${i}" data-sk="upper_limit" type="number" step="0.1" value="${s.upper_limit ?? ""}" /></td>
            <td>${esc(s.unit)}</td>
          </tr>`).join("")}</tbody>
        </table></div>
        <button class="btn btn-primary" id="btn-save-specs" style="margin-top:10px;">Save Updated Specifications</button>
        <div id="sp-msg"></div>
      `;
      document.getElementById("btn-save-specs").addEventListener("click", () => {
        specs.forEach(([t, s], i) => {
          const loEl = area.querySelector(`input[data-si="${i}"][data-sk="lower_limit"]`);
          const hiEl = area.querySelector(`input[data-si="${i}"][data-sk="upper_limit"]`);
          const target = db.specifications.find(x => x.product_id === prod.product_id && x.test_name === t);
          if (target) {
            target.lower_limit = loEl.value === "" ? null : Number(loEl.value);
            target.upper_limit = hiEl.value === "" ? null : Number(hiEl.value);
          }
        });
        saveDb();
        renderActiveProductBar();
        document.getElementById("sp-msg").innerHTML = `<div class="notice success">Specifications updated!</div>`;
      });
    } else {
      area.innerHTML = `
        <h3 class="section-title">Batches for ${esc(prod.product_id)}</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Batch ID</th><th>Mfg Date</th><th>Expiry Date</th><th>Batch Size</th><th>Packaging</th><th>Notes</th></tr></thead>
          <tbody>${batches.map(b => `<tr>
            <td><strong>${esc(b.batch_id)}</strong></td><td>${esc(b.manufacturing_date)}</td><td>${esc(b.expiry_date)}</td>
            <td>${esc(b.batch_size || "")}</td><td>${esc(b.packaging_type)}</td><td class="wrap-cell">${esc(b.notes || "")}</td>
          </tr>`).join("")}</tbody>
        </table></div>
        <h3 class="section-title">Register New Batch</h3>
        <form id="add-batch-form" class="card">
          <div class="grid-3">
            <div class="field"><label>Batch ID*</label><input id="nb-id" placeholder="e.g., ${esc(prod.product_id)}-2602" required /></div>
            <div class="field"><label>Mfg Date</label><input id="nb-mfg" type="date" value="${new Date().toISOString().slice(0, 10)}" /></div>
            <div class="field"><label>Batch Size</label><input id="nb-size" value="400,000 tablets" /></div>
          </div>
          <button class="btn btn-primary" type="submit">Add Batch</button>
        </form>
      `;
      document.getElementById("add-batch-form").addEventListener("submit", e => {
        e.preventDefault();
        const bid = document.getElementById("nb-id").value.trim();
        if (!bid || db.batches.find(b => b.batch_id === bid)) return;
        db.batches.push({ batch_id: bid, product_id: prod.product_id, manufacturing_date: document.getElementById("nb-mfg").value, expiry_date: "", batch_size: document.getElementById("nb-size").value, packaging_type: prod.packaging_type, notes: "User-registered batch" });
        saveDb();
        state.selectedBatches = getProductBatches(prod.product_id).map(b => b.batch_id);
        renderSidebar(); renderMaster(container);
      });
    }
  }

  function renderPage() {
    renderActiveProductBar();
    const container = document.getElementById("page-content");
    if (state.page === "overview") renderOverview(container);
    else if (state.page === "trends") renderTrends(container);
    else if (state.page === "predictor") renderPredictor(container);
    else if (state.page === "upload") renderUpload(container);
    else if (state.page === "master") renderMaster(container);
  }

  // ---------------- Boot ----------------
  async function init() {
    try {
      const resp = await fetch("data.json");
      defaultData = await resp.json();
      const saved = localStorage.getItem(STORAGE_KEY);
      db = saved ? JSON.parse(saved) : clone(defaultData);
      if (!db.products || !db.products.length) db = clone(defaultData);

      state.productId = db.products[0].product_id;
      state.selectedBatches = getProductBatches(state.productId).map(b => b.batch_id);
      state.conditionFilter = db.products[0].long_term_condition;

      document.querySelectorAll("#nav-list .nav-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          state.page = btn.dataset.page;
          renderSidebar();
          renderPage();
        });
      });

      document.getElementById("product-select").addEventListener("change", e => {
        state.productId = e.target.value;
        state.selectedBatches = getProductBatches(state.productId).map(b => b.batch_id);
        state.conditionFilter = getProduct(state.productId).long_term_condition;
        state.predCond = null;
        state.predBatch = null;
        renderSidebar();
        renderPage();
      });

      document.getElementById("condition-filter").addEventListener("change", e => {
        state.conditionFilter = e.target.value;
        renderPage();
      });

      document.getElementById("btn-reset-db").addEventListener("click", () => {
        localStorage.removeItem(STORAGE_KEY);
        db = clone(defaultData);
        state.productId = db.products[0].product_id;
        state.selectedBatches = getProductBatches(state.productId).map(b => b.batch_id);
        state.conditionFilter = db.products[0].long_term_condition;
        state.predCond = null;
        state.predBatch = null;
        renderSidebar();
        renderPage();
      });

      renderSidebar();
      renderPage();
    } catch (err) {
      document.getElementById("page-content").innerHTML = `<div class="notice error">Failed to load data.json: ${esc(err.message)}</div>`;
    }
  }

  init();
})();
