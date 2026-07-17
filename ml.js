/* =====================================================================
 * ml.js — 纯 JavaScript 机器学习核心
 * 与 spec.ipynb 的 sklearn 流程保持一致：
 *   标准化 → Pearson 相关性特征选择 → 时间序列划分 →
 *   逻辑回归 / 决策树 / 随机森林 → 评估(Acc/Prec/Rec/F1/AUC/ROC/混淆矩阵)
 * 所有实现均为浏览器可运行的原生 JS，无第三方依赖。
 * ===================================================================== */
(function (global) {
  "use strict";

  /* -------------------- 通用工具 -------------------- */
  function mean(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s / a.length; }
  function std(a, m) {
    m = (m === undefined) ? mean(a) : m;
    let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - m; s += d * d; }
    return Math.sqrt(s / a.length);
  }

  // 简单可重复随机数生成器 (mulberry32)
  function makeRng(seed) {
    let t = seed >>> 0;
    return function () {
      t += 0x6D2B79F5;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* -------------------- 特征选择：Pearson 相关性 -------------------- */
  function pearson(x, y) {
    const n = x.length;
    const mx = mean(x), my = mean(y);
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      const a = x[i] - mx, b = y[i] - my;
      num += a * b; dx += a * a; dy += b * b;
    }
    const den = Math.sqrt(dx * dy);
    return den === 0 ? 0 : num / den;
  }

  // rows: number[][], labels: number[], featureNames: string[]
  // 返回 { correlations:[{name,r,absr,idx}], selected:[idx...], threshold }
  function selectFeatures(rows, labels, featureNames, threshold) {
    const nFeat = featureNames.length;
    const cors = [];
    for (let j = 0; j < nFeat; j++) {
      const col = new Array(rows.length);
      for (let i = 0; i < rows.length; i++) col[i] = rows[i][j];
      const r = pearson(col, labels);
      cors.push({ name: featureNames[j], r: r, absr: Math.abs(r), idx: j });
    }
    cors.sort((a, b) => b.absr - a.absr);
    const selected = cors.filter(c => c.absr >= threshold).map(c => c.idx);
    return { correlations: cors, selected: selected.length ? selected : cors.slice(0, 5).map(c => c.idx), threshold: threshold };
  }

  /* -------------------- 时间序列划分 -------------------- */
  // dates 已按升序排列(数据准备阶段已排序)。前 trainRatio 的“日期”作为训练集。
  function timeSeriesSplit(rows, labels, dates, selectedIdx, trainRatio) {
    // 提取所选特征
    const X = rows.map(r => selectedIdx.map(j => r[j]));
    const uniqueDates = Array.from(new Set(dates)); // 已排序
    const cut = Math.max(1, Math.floor(uniqueDates.length * trainRatio));
    const trainDates = new Set(uniqueDates.slice(0, cut));
    const Xtr = [], ytr = [], Xte = [], yte = [], teDates = [];
    for (let i = 0; i < X.length; i++) {
      if (trainDates.has(dates[i])) { Xtr.push(X[i]); ytr.push(labels[i]); }
      else { Xte.push(X[i]); yte.push(labels[i]); teDates.push(dates[i]); }
    }
    return {
      Xtr, ytr, Xte, yte, teDates,
      trainDateRange: [uniqueDates[0], uniqueDates[cut - 1]],
      testDateRange: [uniqueDates[cut], uniqueDates[uniqueDates.length - 1]],
      trainDates: uniqueDates.slice(0, cut),
      testDatesList: uniqueDates.slice(cut)
    };
  }

  /* -------------------- 标准化 -------------------- */
  function fitScaler(X) {
    const nf = X[0].length;
    const mu = new Array(nf).fill(0), sd = new Array(nf).fill(1);
    for (let j = 0; j < nf; j++) {
      const col = X.map(r => r[j]);
      mu[j] = mean(col);
      const s = std(col, mu[j]);
      sd[j] = s === 0 ? 1 : s;
    }
    return { mu, sd };
  }
  function applyScaler(X, sc) {
    return X.map(r => r.map((v, j) => (v - sc.mu[j]) / sc.sd[j]));
  }

  /* -------------------- 逻辑回归 (批量梯度下降) -------------------- */
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  function LogisticRegression(opts) {
    opts = opts || {};
    this.lr = opts.lr || 0.1;
    this.iters = opts.iters || 400;
    this.l2 = opts.l2 || 0.01;
    this.w = null; this.b = 0;
  }
  LogisticRegression.prototype.fit = function (X, y) {
    const n = X.length, nf = X[0].length;
    this.w = new Array(nf).fill(0); this.b = 0;
    for (let it = 0; it < this.iters; it++) {
      const gw = new Array(nf).fill(0); let gb = 0;
      for (let i = 0; i < n; i++) {
        let z = this.b;
        const xi = X[i];
        for (let j = 0; j < nf; j++) z += this.w[j] * xi[j];
        const p = sigmoid(z);
        const err = p - y[i];
        for (let j = 0; j < nf; j++) gw[j] += err * xi[j];
        gb += err;
      }
      for (let j = 0; j < nf; j++) {
        this.w[j] -= this.lr * (gw[j] / n + this.l2 * this.w[j]);
      }
      this.b -= this.lr * (gb / n);
    }
    return this;
  };
  LogisticRegression.prototype.predictProba = function (X) {
    return X.map(xi => {
      let z = this.b;
      for (let j = 0; j < xi.length; j++) z += this.w[j] * xi[j];
      return sigmoid(z);
    });
  };
  LogisticRegression.prototype.coef = function () { return this.w.slice(); };

  /* -------------------- 决策树 (CART, Gini) -------------------- */
  function gini(counts, total) {
    if (total === 0) return 0;
    const p0 = counts[0] / total, p1 = counts[1] / total;
    return 1 - p0 * p0 - p1 * p1;
  }

  function DecisionTree(opts) {
    opts = opts || {};
    this.maxDepth = opts.maxDepth || 8;
    this.minSamples = opts.minSamples || 10;
    this.featureSubset = opts.featureSubset || null; // 整数：每次分裂随机选的特征数
    this.rng = opts.rng || Math.random;
    this.nFeatImportance = null;
    this.root = null;
  }
  DecisionTree.prototype._build = function (idx, X, y, depth) {
    const n = idx.length;
    let c0 = 0, c1 = 0;
    for (let k = 0; k < n; k++) { if (y[idx[k]] === 0) c0++; else c1++; }
    const proba = n ? c1 / n : 0.5;
    const node = { leaf: true, proba: proba };
    if (depth >= this.maxDepth || n < this.minSamples || c0 === 0 || c1 === 0) return node;

    const nf = X[0].length;
    let featIdxs = [];
    if (this.featureSubset && this.featureSubset < nf) {
      const all = [];
      for (let j = 0; j < nf; j++) all.push(j);
      // 洗牌取前 featureSubset 个
      for (let j = all.length - 1; j > 0; j--) {
        const r = Math.floor(this.rng() * (j + 1));
        const tmp = all[j]; all[j] = all[r]; all[r] = tmp;
      }
      featIdxs = all.slice(0, this.featureSubset);
    } else {
      for (let j = 0; j < nf; j++) featIdxs.push(j);
    }

    const parentImp = gini([c0, c1], n);
    let best = null;

    for (let fi = 0; fi < featIdxs.length; fi++) {
      const j = featIdxs[fi];
      // 按该特征排序索引
      const sorted = idx.slice().sort((a, b) => X[a][j] - X[b][j]);
      let l0 = 0, l1 = 0;
      for (let k = 0; k < n - 1; k++) {
        const yi = y[sorted[k]];
        if (yi === 0) l0++; else l1++;
        const lv = X[sorted[k]][j], rv = X[sorted[k + 1]][j];
        if (lv === rv) continue;
        const lt = k + 1, rt = n - lt;
        if (lt < 1 || rt < 1) continue;
        const r0 = c0 - l0, r1 = c1 - l1;
        const gl = gini([l0, l1], lt), gr = gini([r0, r1], rt);
        const gain = parentImp - (lt / n) * gl - (rt / n) * gr;
        if (!best || gain > best.gain) {
          best = { gain: gain, feature: j, threshold: (lv + rv) / 2 };
        }
      }
    }

    if (!best || best.gain <= 1e-9) return node;

    // 记录特征重要性（用增益 * 样本比例）
    this._imp[best.feature] += best.gain * (n / this._N);

    const leftIdx = [], rightIdx = [];
    for (let k = 0; k < n; k++) {
      const i = idx[k];
      if (X[i][best.feature] <= best.threshold) leftIdx.push(i); else rightIdx.push(i);
    }
    return {
      leaf: false, feature: best.feature, threshold: best.threshold,
      left: this._build(leftIdx, X, y, depth + 1),
      right: this._build(rightIdx, X, y, depth + 1)
    };
  };
  DecisionTree.prototype.fit = function (X, y) {
    const nf = X[0].length;
    this._imp = new Array(nf).fill(0);
    this._N = X.length;
    const idx = []; for (let i = 0; i < X.length; i++) idx.push(i);
    this.root = this._build(idx, X, y, 0);
    // 归一化重要性
    const s = this._imp.reduce((a, b) => a + b, 0);
    this.importances = s > 0 ? this._imp.map(v => v / s) : this._imp;
    return this;
  };
  DecisionTree.prototype._one = function (xi, node) {
    while (!node.leaf) node = (xi[node.feature] <= node.threshold) ? node.left : node.right;
    return node.proba;
  };
  DecisionTree.prototype.predictProba = function (X) {
    return X.map(xi => this._one(xi, this.root));
  };

  /* -------------------- 随机森林 -------------------- */
  function RandomForest(opts) {
    opts = opts || {};
    this.nEstimators = opts.nEstimators || 100;
    this.maxDepth = opts.maxDepth || 10;
    this.minSamples = opts.minSamples || 10;
    this.seed = opts.seed || 42;
    this.trees = [];
    this.importances = null;
  }
  RandomForest.prototype.fit = function (X, y, onProgress) {
    const n = X.length, nf = X[0].length;
    const featSubset = Math.max(1, Math.round(Math.sqrt(nf)));
    const rng = makeRng(this.seed);
    this.trees = [];
    const impAgg = new Array(nf).fill(0);
    for (let t = 0; t < this.nEstimators; t++) {
      // bootstrap 采样
      const bx = new Array(n), by = new Array(n);
      for (let i = 0; i < n; i++) {
        const r = Math.floor(rng() * n);
        bx[i] = X[r]; by[i] = y[r];
      }
      const tree = new DecisionTree({
        maxDepth: this.maxDepth, minSamples: this.minSamples,
        featureSubset: featSubset, rng: rng
      });
      tree.fit(bx, by);
      this.trees.push(tree);
      for (let j = 0; j < nf; j++) impAgg[j] += tree.importances[j];
      if (onProgress && (t % 5 === 0 || t === this.nEstimators - 1)) onProgress((t + 1) / this.nEstimators);
    }
    const s = impAgg.reduce((a, b) => a + b, 0);
    this.importances = s > 0 ? impAgg.map(v => v / s) : impAgg;
    return this;
  };
  RandomForest.prototype.predictProba = function (X) {
    const n = X.length, T = this.trees.length;
    const out = new Array(n).fill(0);
    for (let t = 0; t < T; t++) {
      const p = this.trees[t].predictProba(X);
      for (let i = 0; i < n; i++) out[i] += p[i];
    }
    return out.map(v => v / T);
  };

  /* -------------------- 4. KNN (K-最近邻) -------------------- */
  function KNN(opts) {
    opts = opts || {};
    this.k = opts.k || 5;
    this.X = null; this.y = null;
  }
  KNN.prototype.fit = function (X, y) { this.X = X; this.y = y; return this; };
  function dist(a, b) { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return Math.sqrt(s); }
  KNN.prototype.predictProba = function (X) {
    const k = Math.min(this.k, this.X.length);
    return X.map(x => {
      const q = this.X.map((xi, i) => ({ d: dist(xi, x), y: this.y[i] }));
      q.sort((a, b) => a.d - b.d);
      let s = 0; for (let i = 0; i < k; i++) s += q[i].y;
      return s / k;
    });
  };

  /* -------------------- 5. 高斯朴素贝叶斯 -------------------- */
  function GaussianNB(opts) {
    opts = opts || {};
    this.eps = opts.eps || 1e-9;
    this.prior = null; this.mean = null; this.var = null;
  }
  function logGauss(x, mu, v, eps) { eps = eps || 1e-9; v = v < eps ? eps : v; return -0.5 * Math.log(2 * Math.PI * v) - ((x - mu) * (x - mu)) / (2 * v); }
  GaussianNB.prototype.fit = function (X, y) {
    const n = X.length, nf = X[0].length;
    const idx0 = [], idx1 = [];
    for (let i = 0; i < n; i++) { if (y[i] === 0) idx0.push(i); else idx1.push(i); }
    const prior = [idx0.length / n, idx1.length / n];
    const calc = idx => {
      const mu = new Array(nf).fill(0), va = new Array(nf).fill(0);
      for (let j = 0; j < nf; j++) {
        let s = 0; for (let k = 0; k < idx.length; k++) s += X[idx[k]][j]; mu[j] = s / idx.length;
        let q = 0; for (let k = 0; k < idx.length; k++) { const d = X[idx[k]][j] - mu[j]; q += d * d; } va[j] = q / idx.length;
      }
      return { mu, va };
    };
    this.prior = prior; this.mean = [calc(idx0).mu, calc(idx1).mu]; this.var = [calc(idx0).va, calc(idx1).va];
    return this;
  };
  GaussianNB.prototype.predictProba = function (X) {
    const nf = X[0].length, eps = this.eps;
    return X.map(x => {
      let logp0 = Math.log(this.prior[0] + 1e-9), logp1 = Math.log(this.prior[1] + 1e-9);
      for (let j = 0; j < nf; j++) {
        logp0 += logGauss(x[j], this.mean[0][j], this.var[0][j], eps);
        logp1 += logGauss(x[j], this.mean[1][j], this.var[1][j], eps);
      }
      const p1 = 1 / (1 + Math.exp(logp0 - logp1));
      return p1;
    });
  };

  /* -------------------- 6. 线性 SVM (SGD + Hinge) -------------------- */
  function LinearSVM(opts) {
    opts = opts || {};
    this.C = opts.C || 1.0;
    this.lr = opts.lr || 0.01;
    this.epochs = opts.epochs || 300;
    this.w = null; this.b = 0;
  }
  LinearSVM.prototype.fit = function (X, y) {
    const n = X.length, nf = X[0].length;
    this.w = new Array(nf).fill(0); this.b = 0;
    const y2 = y.map(v => v === 1 ? 1 : -1);
    for (let e = 0; e < this.epochs; e++) {
      for (let i = 0; i < n; i++) {
        let z = this.b; for (let j = 0; j < nf; j++) z += this.w[j] * X[i][j];
        const margin = y2[i] * z;
        if (margin < 1) {
          for (let j = 0; j < nf; j++) this.w[j] += this.lr * (this.C * y2[i] * X[i][j] - this.w[j] / n);
          this.b += this.lr * this.C * y2[i];
        } else {
          for (let j = 0; j < nf; j++) this.w[j] -= this.lr * (this.w[j] / n);
        }
      }
    }
    return this;
  };
  LinearSVM.prototype.predictProba = function (X) {
    return X.map(x => {
      let z = this.b; for (let j = 0; j < x.length; j++) z += this.w[j] * x[j];
      return sigmoid(z); // 用 sigmoid 把决策值转成概率代理
    });
  };
  LinearSVM.prototype.coef = function () { return this.w.slice(); };

  /* -------------------- 7. GBDT 分类 (LogLoss) -------------------- */
  // 回归树桩/回归树，最小化平方误差拟合残差
  function RegTree(opts) {
    opts = opts || {};
    this.maxDepth = opts.maxDepth || 3;
    this.minSamples = opts.minSamples || 10;
    this.root = null; this.imp = null; this.N = 0;
  }
  RegTree.prototype._build = function (idx, X, y, depth) {
    const n = idx.length;
    let sum = 0; for (let k = 0; k < n; k++) sum += y[idx[k]];
    const node = { leaf: true, val: n ? sum / n : 0 };
    if (depth >= this.maxDepth || n < this.minSamples) return node;
    const nf = X[0].length, parentMSE = n ? y.slice().reduce((a, v) => a + v * v, 0) / n - (sum / n) * (sum / n) : 0;
    let best = null;
    for (let j = 0; j < nf; j++) {
      const sorted = idx.slice().sort((a, b) => X[a][j] - X[b][j]);
      let lSum = 0, lSq = 0;
      for (let k = 0; k < n - 1; k++) {
        const yi = y[sorted[k]]; lSum += yi; lSq += yi * yi;
        const lv = X[sorted[k]][j], rv = X[sorted[k + 1]][j];
        if (lv === rv) continue;
        const lt = k + 1, rt = n - lt;
        if (lt < 2 || rt < 2) continue;
        const rSum = sum - lSum, rSq = (y.slice().reduce((a, v) => a + v * v, 0) - lSq);
        const lMse = lSq / lt - (lSum / lt) * (lSum / lt);
        const rMse = rSq / rt - (rSum / rt) * (rSum / rt);
        const gain = parentMSE - (lt / n) * lMse - (rt / n) * rMse;
        if (!best || gain > best.gain) best = { gain, feature: j, threshold: (lv + rv) / 2 };
      }
    }
    if (!best || best.gain <= 1e-9) return node;
    this.imp[best.feature] += best.gain * (n / this.N);
    const left = [], right = [];
    for (let k = 0; k < n; k++) { const i = idx[k]; if (X[i][best.feature] <= best.threshold) left.push(i); else right.push(i); }
    return { leaf: false, feature: best.feature, threshold: best.threshold, left: this._build(left, X, y, depth + 1), right: this._build(right, X, y, depth + 1) };
  };
  RegTree.prototype.fit = function (X, y) {
    const nf = X[0].length; this.imp = new Array(nf).fill(0); this.N = X.length;
    const idx = []; for (let i = 0; i < X.length; i++) idx.push(i);
    this.root = this._build(idx, X, y, 0);
    const s = this.imp.reduce((a, b) => a + b, 0); this.importances = s > 0 ? this.imp.map(v => v / s) : this.imp;
    return this;
  };
  RegTree.prototype._pred = function (xi, node) { while (!node.leaf) node = (xi[node.feature] <= node.threshold) ? node.left : node.right; return node.val; };
  RegTree.prototype.predict = function (X) { return X.map(xi => this._pred(xi, this.root)); };

  function GBDT(opts) {
    opts = opts || {};
    this.nEstimators = opts.nEstimators || 50;
    this.maxDepth = opts.maxDepth || 3;
    this.lr = opts.lr || 0.1;
    this.minSamples = opts.minSamples || 10;
    this.trees = []; this.F0 = 0; this.importances = null;
  }
  GBDT.prototype.fit = function (X, y, onProgress) {
    const n = X.length;
    const p0 = y.reduce((a, b) => a + b, 0) / n;
    this.F0 = Math.log(p0 / (1 - p0 + 1e-9));
    const F = new Array(n).fill(this.F0);
    const impAgg = new Array(X[0].length).fill(0);
    for (let t = 0; t < this.nEstimators; t++) {
      const residuals = new Array(n);
      for (let i = 0; i < n; i++) { const p = sigmoid(F[i]); residuals[i] = y[i] - p; }
      const tree = new RegTree({ maxDepth: this.maxDepth, minSamples: this.minSamples });
      tree.fit(X, residuals);
      const preds = tree.predict(X);
      for (let i = 0; i < n; i++) F[i] += this.lr * preds[i];
      this.trees.push(tree);
      for (let j = 0; j < impAgg.length; j++) impAgg[j] += tree.importances[j];
      if (onProgress && (t % 5 === 0 || t === this.nEstimators - 1)) onProgress((t + 1) / this.nEstimators);
    }
    const s = impAgg.reduce((a, b) => a + b, 0); this.importances = s > 0 ? impAgg.map(v => v / s) : impAgg;
    return this;
  };
  GBDT.prototype.predictProba = function (X) {
    const n = X.length; const out = new Array(n).fill(this.F0);
    for (let t = 0; t < this.trees.length; t++) { const preds = this.trees[t].predict(X); for (let i = 0; i < n; i++) out[i] += this.lr * preds[i]; }
    return out.map(v => sigmoid(v));
  };

  /* -------------------- 评估指标 -------------------- */
  function confusionMatrix(yTrue, yPred) {
    let tn = 0, fp = 0, fn = 0, tp = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (yTrue[i] === 1 && yPred[i] === 1) tp++;
      else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
      else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
      else tn++;
    }
    return { tn, fp, fn, tp };
  }

  function metricsFrom(yTrue, proba, threshold) {
    threshold = threshold === undefined ? 0.5 : threshold;
    const yPred = proba.map(p => p >= threshold ? 1 : 0);
    const cm = confusionMatrix(yTrue, yPred);
    const acc = (cm.tp + cm.tn) / yTrue.length;
    const prec = (cm.tp + cm.fp) ? cm.tp / (cm.tp + cm.fp) : 0;
    const rec = (cm.tp + cm.fn) ? cm.tp / (cm.tp + cm.fn) : 0;
    const f1 = (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;
    const roc = rocCurve(yTrue, proba);
    return { acc, prec, rec, f1, auc: roc.auc, cm, yPred, roc };
  }

  // ROC 曲线 + AUC (梯形法)
  function rocCurve(yTrue, proba) {
    const pairs = proba.map((p, i) => ({ p: p, y: yTrue[i] }));
    pairs.sort((a, b) => b.p - a.p);
    let P = 0, N = 0;
    for (let i = 0; i < yTrue.length; i++) { if (yTrue[i] === 1) P++; else N++; }
    const pts = [{ fpr: 0, tpr: 0 }];
    let tp = 0, fp = 0;
    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i].y === 1) tp++; else fp++;
      pts.push({ fpr: N ? fp / N : 0, tpr: P ? tp / P : 0 });
    }
    // AUC
    let auc = 0;
    for (let i = 1; i < pts.length; i++) {
      auc += (pts[i].fpr - pts[i - 1].fpr) * (pts[i].tpr + pts[i - 1].tpr) / 2;
    }
    // 下采样点以便绘图（最多 ~200 点）
    let sampled = pts;
    if (pts.length > 200) {
      const step = Math.ceil(pts.length / 200);
      sampled = pts.filter((_, i) => i % step === 0);
      if (sampled[sampled.length - 1] !== pts[pts.length - 1]) sampled.push(pts[pts.length - 1]);
    }
    return { points: sampled, auc: auc };
  }

  /* -------------------- 导出 -------------------- */
  global.ML = {
    mean, std, makeRng, pearson,
    selectFeatures, timeSeriesSplit, fitScaler, applyScaler,
    LogisticRegression, DecisionTree, RandomForest, KNN, GaussianNB, LinearSVM, GBDT,
    confusionMatrix, metricsFrom, rocCurve
  };
})(window);
