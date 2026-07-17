/* =====================================================================
 * app.js — 交互工具编排：9 步导航、训练、绘图、导出
 * 依赖：Chart.js (vendor)、app_data.js (window.STOCK_DATA)、ml.js (window.ML)
 * ===================================================================== */
(function () {
  "use strict";
  const ML = window.ML;
  const DATA = window.STOCK_DATA;

  const STEPS = [
    { n: "0", lbl: "前置知识", sub: "Concepts" },
    { n: "1", lbl: "准备数据", sub: "Load Data" },
    { n: "2", lbl: "构造标签", sub: "Build Label" },
    { n: "3", lbl: "选择特征", sub: "Feature Select" },
    { n: "4", lbl: "时间序列划分", sub: "Time Split" },
    { n: "5", lbl: "训练模型", sub: "Train" },
    { n: "6", lbl: "预测", sub: "Predict" },
    { n: "7", lbl: "评估", sub: "Evaluate" },
    { n: "8", lbl: "特征重要性", sub: "Importance" },
    { n: "9", lbl: "保存结果", sub: "Export" }
  ];

  const MODEL_DEFS = [
    {
      id: "LR", name: "逻辑回归 LR", color: "#2563eb",
      desc: "线性基线，系数可解释",
      params: [
        { key: "iters", label: "迭代次数 (iters)", type: "number", default: 400, min: 50, max: 1000, step: 50, hint: "梯度下降迭代次数" },
        { key: "lr", label: "学习率 (lr)", type: "number", default: 0.1, min: 0.001, max: 1, step: 0.001, hint: "步长" },
        { key: "l2", label: "L2 正则化 (l2)", type: "number", default: 0.01, min: 0, max: 1, step: 0.001, hint: "L2 正则系数" }
      ]
    },
    {
      id: "DT", name: "决策树 DT", color: "#f59e0b",
      desc: "单树可解释，需控制深度防过拟合",
      params: [
        { key: "maxDepth", label: "最大深度 (max_depth)", type: "number", default: 8, min: 1, max: 20, step: 1, hint: "树的最大深度" },
        { key: "minSamples", label: "叶节点最小样本 (min_samples)", type: "number", default: 10, min: 2, max: 100, step: 1, hint: "停止分裂的最小样本数" }
      ]
    },
    {
      id: "RF", name: "随机森林 RF", color: "#16a34a",
      desc: "Bagging + 特征子采样，稳定但慢",
      params: [
        { key: "nEstimators", label: "树的数量 (n_estimators)", type: "number", default: 100, min: 10, max: 200, step: 10, hint: "森林中树的数量" },
        { key: "maxDepth", label: "最大深度 (max_depth)", type: "number", default: 10, min: 2, max: 20, step: 1, hint: "单棵树最大深度" },
        { key: "minSamples", label: "叶节点最小样本 (min_samples)", type: "number", default: 10, min: 2, max: 100, step: 1, hint: "停止分裂的最小样本数" }
      ]
    },
    {
      id: "KNN", name: "K 近邻 KNN", color: "#8b5cf6",
      desc: "惰性学习，非线性，K 值决定平滑程度",
      params: [
        { key: "k", label: "K 值 (k)", type: "number", default: 5, min: 1, max: 50, step: 1, hint: "近邻个数（奇数更稳）" }
      ]
    },
    {
      id: "NB", name: "朴素贝叶斯 NB", color: "#ec4899",
      desc: "高斯朴素贝叶斯，假设特征条件独立",
      params: [
        { key: "epsilon", label: "方差平滑 (eps)", type: "number", default: 1e-9, min: 1e-12, max: 1e-3, step: "any", hint: "防止零方差" }
      ]
    },
    {
      id: "SVM", name: "线性 SVM", color: "#06b6d4",
      desc: "最大间隔分类器，正则 C 控制间隔宽度",
      params: [
        { key: "C", label: "正则系数 (C)", type: "number", default: 1.0, min: 0.01, max: 10, step: 0.01, hint: "惩罚强度，越大对误分类越严格" },
        { key: "lr", label: "学习率 (lr)", type: "number", default: 0.01, min: 0.001, max: 0.5, step: 0.001, hint: "SGD 步长" },
        { key: "epochs", label: "迭代次数 (epochs)", type: "number", default: 300, min: 50, max: 1000, step: 50, hint: "训练轮数" }
      ]
    },
    {
      id: "GBDT", name: "梯度提升 GBDT", color: "#f97316",
      desc: "串行 boosting，弱学习器叠加",
      params: [
        { key: "nEstimators", label: "迭代次数 (n_estimators)", type: "number", default: 50, min: 10, max: 200, step: 10, hint: "弱学习器数量" },
        { key: "maxDepth", label: "树深度 (max_depth)", type: "number", default: 3, min: 1, max: 10, step: 1, hint: "单棵回归树深度" },
        { key: "lr", label: "学习率 (learning_rate)", type: "number", default: 0.1, min: 0.01, max: 0.5, step: 0.01, hint: "收缩系数，越小越稳" }
      ]
    }
  ];

  // 全局状态
  const S = {
    ds: "stock",
    step: 0,
    maxStep: 0,          // 已解锁到的最大步骤
    corrThreshold: 0.01,
    trainRatio: 0.7,
    selectedModels: { LR: true, DT: true, RF: true, KNN: false, NB: false, SVM: false, GBDT: false },
    focusModel: "RF",    // 当前参数面板聚焦的模型
    params: {},          // 各模型参数 { LR:{iters,lr,l2}, ... }
    fsRes: null, split: null, scaler: null,
    results: null,       // { LR:{...}, DT:{...}, RF:{...} }
    featNamesSel: null
  };

  const charts = {}; // 存放 Chart 实例以便销毁

  /* ---------------- 工具 ---------------- */
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const fmt = (x, d) => (x == null || isNaN(x)) ? "-" : Number(x).toFixed(d == null ? 4 : d);
  function curData() { return DATA[S.ds]; }

  /* ---------------- 导航 ---------------- */
  function buildNav() {
    const nav = $("#stepNav");
    nav.innerHTML = "";
    STEPS.forEach((st, i) => {
      const el = document.createElement("div");
      el.className = "step";
      el.dataset.step = i;
      el.innerHTML = `<div class="num">${st.n}</div><div class="lbl">${st.lbl}<small>${st.sub}</small></div>`;
      el.addEventListener("click", () => { if (i <= S.maxStep) goto(i); });
      nav.appendChild(el);
    });
    refreshNav();
  }
  function refreshNav() {
    $$("#stepNav .step").forEach((el, i) => {
      el.classList.toggle("active", i === S.step);
      el.classList.toggle("done", i < S.step);
      el.classList.toggle("locked", i > S.maxStep);
    });
  }

  function goto(i) {
    S.step = i;
    S.maxStep = Math.max(S.maxStep, i);
    $$(".panel").forEach(p => p.classList.toggle("active", +p.dataset.step === i));
    refreshNav();
    renderStep(i);
    window.scrollTo(0, 0);
  }

  function renderStep(i) {
    switch (i) {
      case 1: renderS1(); break;
      case 2: renderS2(); break;
      case 3: renderS3(); break;
      case 4: renderS4(); break;
      case 5: renderS5(); break;
      case 6: renderS6(); break;
      case 7: renderS7(); break;
      case 8: renderS8(); break;
      case 9: renderS9(); break;
    }
  }

  /* ---------------- 启动：初始化模型参数 ---------------- */
  function initModelParams() {
    MODEL_DEFS.forEach(m => {
      const p = {};
      m.params.forEach(pr => p[pr.key] = pr.default);
      S.params[m.id] = p;
    });
  }
  function switchDataset(ds) {
    if (ds === S.ds) return;
    S.ds = ds;
    // 重置分析状态
    S.fsRes = null; S.split = null; S.scaler = null; S.results = null;
    S.maxStep = Math.min(S.maxStep, 4); // 训练后结果失效
    $$("#dsSwitch button").forEach(b => b.classList.toggle("active", b.dataset.ds === ds));
    // 回到数据准备页
    goto(1);
  }

  /* ---------------- 模型参数读写 ---------------- */
  function focusDef(id) { return MODEL_DEFS.find(m => m.id === id); }
  function getParamsFromUI(id) {
    const def = focusDef(id);
    const out = {};
    def.params.forEach(p => {
      const el = $(`#param-${id}-${p.key}`);
      if (!el) { out[p.key] = p.default; return; }
      let v = p.type === "number" ? parseFloat(el.value) : el.value;
      if (isNaN(v)) v = p.default;
      out[p.key] = v;
    });
    return out;
  }

  /* ---------------- Step 1 ---------------- */
  function renderS1() {
    const d = curData();
    $("#s1Name").textContent = d.name;
    $("#s1Meta").textContent = `目标变量 ${d.target}｜正类含义：${d.pos_meaning}｜原始 ${d.n_total_full.toLocaleString()} 行，抽样 ${d.n_sampled.toLocaleString()} 行`;
    const c0 = d.class_dist[0] || 0, c1 = d.class_dist[1] || 0, tot = c0 + c1;
    $("#s1Stats").innerHTML = `
      <div class="stat"><div class="v">${d.n_sampled.toLocaleString()}</div><div class="l">样本数（抽样）</div></div>
      <div class="stat"><div class="v">${d.features.length}</div><div class="l">原始特征数</div></div>
      <div class="stat"><div class="v">${d.date_list.length}</div><div class="l">日期期数</div></div>
      <div class="stat"><div class="v">${(c1 / tot * 100).toFixed(1)}%</div><div class="l">正类占比</div></div>`;

    // 饼图
    destroyChart("s1Pie");
    charts.s1Pie = new Chart($("#s1Pie"), {
      type: "doughnut",
      data: { labels: ["负类 (0)", "正类 (1)"], datasets: [{ data: [c0, c1], backgroundColor: ["#16a34a", "#dc2626"], borderWidth: 0 }] },
      options: { plugins: { legend: { display: false } }, cutout: "58%" }
    });
    $("#s1Legend").innerHTML = `
      <div class="lg"><i style="background:#16a34a"></i>负类 (0)：${c0.toLocaleString()}（${(c0 / tot * 100).toFixed(1)}%）</div>
      <div class="lg"><i style="background:#dc2626"></i>正类 (1)：${c1.toLocaleString()}（${(c1 / tot * 100).toFixed(1)}%）</div>`;

    // 预览表
    const nShow = 8, nCol = Math.min(6, d.features.length);
    let h = "<table><thead><tr><th>Date</th>";
    for (let j = 0; j < nCol; j++) h += `<th>${d.features[j]}</th>`;
    h += "<th>label</th></tr></thead><tbody>";
    for (let i = 0; i < nShow; i++) {
      h += `<tr><td>${d.dates[i]}</td>`;
      for (let j = 0; j < nCol; j++) h += `<td>${d.rows[i][j]}</td>`;
      h += `<td><b>${d.labels[i]}</b></td></tr>`;
    }
    h += "</tbody></table>";
    $("#s1Preview").innerHTML = h;
  }

  /* ---------------- Step 2 ---------------- */
  function renderS2() {
    const d = curData();
    const isRet = S.ds === "ret";
    $("#s2Desc").innerHTML = isRet
      ? `收益率数据集目标 <b>Next_Ret</b> 为连续值，按 <b>Next_Ret &gt; 0</b> 转为二分类：<br>盈利 = 1，亏损或持平 = 0。`
      : `选股数据集目标 <b>Y</b> 为布尔值，直接转为二分类：<br>True → 1（选中/合格标的），False → 0。`;
    const c0 = d.class_dist[0] || 0, c1 = d.class_dist[1] || 0, tot = c0 + c1;
    $("#s2Stats").innerHTML = `
      <div class="stat"><div class="v">${c1.toLocaleString()}</div><div class="l">正类 (1) 数量</div></div>
      <div class="stat"><div class="v">${c0.toLocaleString()}</div><div class="l">负类 (0) 数量</div></div>
      <div class="stat"><div class="v">${(c1 / tot * 100).toFixed(1)}%</div><div class="l">正类占比</div></div>
      <div class="stat"><div class="v">${(c1 / c0).toFixed(2)}</div><div class="l">正负比</div></div>`;
  }

  /* ---------------- Step 3 ---------------- */
  function computeFS() {
    const d = curData();
    S.fsRes = ML.selectFeatures(d.rows, d.labels, d.features, S.corrThreshold);
    return S.fsRes;
  }
  function renderS3() {
    const d = curData();
    const fs = computeFS();
    $("#s3Total").textContent = d.features.length;
    $("#s3Count").textContent = fs.selected.length;
    $("#s3ThVal").textContent = S.corrThreshold;
    $("#s3Th").value = S.corrThreshold;

    const top = fs.correlations.slice(0, 15);
    const maxAbs = Math.max(...top.map(c => c.absr), 0.001);
    let h = "";
    top.forEach(c => {
      const w = (c.absr / maxAbs) * 100;
      const col = c.r >= 0 ? "#2563eb" : "#dc2626";
      const kept = c.absr >= S.corrThreshold;
      h += `<div class="bar-row" style="opacity:${kept ? 1 : .4}">
        <div class="bn" title="${c.name}">${c.name}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${col}"></div></div>
        <div class="bv">${c.r.toFixed(3)}</div></div>`;
    });
    $("#s3Bars").innerHTML = h;
  }

  /* ---------------- Step 4 ---------------- */
  function computeSplit() {
    const d = curData();
    if (!S.fsRes) computeFS();
    S.split = ML.timeSeriesSplit(d.rows, d.labels, d.dates, S.fsRes.selected, S.trainRatio);
    S.featNamesSel = S.fsRes.selected.map(idx => d.features[idx]);
    return S.split;
  }
  function renderS4() {
    const sp = computeSplit();
    $("#s4RatioVal").textContent = Math.round(S.trainRatio * 100) + "%";
    $("#s4Ratio").value = S.trainRatio;
    const p1tr = sp.ytr.reduce((a, b) => a + b, 0);
    const p1te = sp.yte.reduce((a, b) => a + b, 0);
    $("#s4Stats").innerHTML = `
      <div class="stat"><div class="v">${sp.Xtr.length.toLocaleString()}</div><div class="l">训练样本</div></div>
      <div class="stat"><div class="v">${sp.Xte.length.toLocaleString()}</div><div class="l">测试样本</div></div>
      <div class="stat"><div class="v">${sp.trainDateRange[0]}<br>~${sp.trainDateRange[1]}</div><div class="l">训练日期范围</div></div>
      <div class="stat"><div class="v">${sp.testDateRange[0]}<br>~${sp.testDateRange[1]}</div><div class="l">测试日期范围</div></div>`;
  }

  function updateS5Summary() {
    const chosen = MODEL_DEFS.filter(m => S.selectedModels[m.id]);
    $("#s5SelSummary").textContent = `已选 ${chosen.length} / ${MODEL_DEFS.length} 个模型`;
    // 简单耗时估算（相对比例）
    let cost = 0;
    chosen.forEach(m => {
      if (m.id === "RF") cost += 3;
      else if (m.id === "GBDT") cost += 2.5;
      else if (m.id === "SVM") cost += 2;
      else cost += 1;
    });
    const el = $("#s5Estimate");
    if (!chosen.length) {
      el.textContent = "请至少选择一个模型。";
      el.style.color = "var(--warn)";
    } else if (cost >= 6) {
      el.textContent = `已选 ${chosen.length} 个模型，含 RF/GBDT/SVM 等耗时模型，预计训练 ${(cost * 0.6).toFixed(1)} 秒，请耐心等待。`;
      el.style.color = "var(--warn)";
    } else {
      el.textContent = `已选 ${chosen.length} 个模型，预计训练较快，可直接开始。`;
      el.style.color = "var(--sub)";
    }
  }

  function setModelSelection(ids) {
    MODEL_DEFS.forEach(m => S.selectedModels[m.id] = ids.includes(m.id));
    renderS5();
  }

  /* ---------------- Step 5：训练 ---------------- */
  function renderS5() {
    const box = $("#s5Models");
    box.innerHTML = "";
    MODEL_DEFS.forEach(m => {
      const el = document.createElement("div");
      el.className = "model-card" + (S.selectedModels[m.id] ? " sel" : "") + (S.focusModel === m.id ? " focus" : "");
      el.dataset.mid = m.id;

      const tag = m.params.map(p => `${p.key}=${S.params[m.id][p.key]}`).join(", ");

      const check = document.createElement("div");
      check.className = "check-wrap";
      check.title = "勾选/取消训练";
      check.innerHTML = '<div class="check"></div>';
      check.addEventListener("click", e => {
        e.stopPropagation();
        S.selectedModels[m.id] = !S.selectedModels[m.id];
        S.focusModel = m.id;
        renderS5();
      });

      const body = document.createElement("div");
      body.className = "body";
      body.innerHTML = `<div class="name">${m.name}</div><div class="desc">${m.desc}</div><div class="tag">${tag}</div>`;
      body.addEventListener("click", () => {
        S.focusModel = m.id;
        renderS5();
      });

      el.appendChild(check);
      el.appendChild(body);
      box.appendChild(el);
    });
    updateS5Summary();
    renderS5Params();
  }

  function renderS5Params() {
    const def = focusDef(S.focusModel);
    $("#s5ParamsTitle").textContent = def.name + " 关键参数";
    let h = `<div class="inline-fields">`;
    def.params.forEach(p => {
      const v = S.params[S.focusModel][p.key];
      h += `<div class="field"><label>${p.label}</label>`;
      if (p.type === "number") {
        h += `<input type="number" id="param-${S.focusModel}-${p.key}" value="${v}" min="${p.min}" max="${p.max}" step="${p.step}">`;
      } else if (p.type === "range") {
        h += `<input type="range" id="param-${S.focusModel}-${p.key}" value="${v}" min="${p.min}" max="${p.max}" step="${p.step}">`;
      }
      h += `<div class="hint">${p.hint}</div></div>`;
    });
    h += `</div>`;
    if (!S.selectedModels[S.focusModel]) {
      h += `<div class="callout" style="margin-top:12px;">该模型未勾选，参数调整后需在卡片右上角勾选才会参与训练。</div>`;
    } else {
      h += `<div class="hint" style="margin-top:12px;">已勾选该模型，训练时将使用上述参数。</div>`;
    }
    $("#s5ParamsBody").innerHTML = h;
    // 绑定输入事件，实时回写 S.params
    def.params.forEach(p => {
      const el = $(`#param-${S.focusModel}-${p.key}`);
      if (!el) return;
      el.addEventListener("input", () => {
        S.params[S.focusModel] = getParamsFromUI(S.focusModel);
        renderS5(); // 刷新卡片 tag
      });
    });
  }

  function train() {
    // 先保存当前面板参数
    if (S.focusModel) S.params[S.focusModel] = getParamsFromUI(S.focusModel);
    const chosen = MODEL_DEFS.filter(m => S.selectedModels[m.id]);
    if (!chosen.length) { alert("请至少选择一个模型"); return; }

    computeSplit();
    // 标准化（fit on train）
    S.scaler = ML.fitScaler(S.split.Xtr);
    const Xtr = ML.applyScaler(S.split.Xtr, S.scaler);
    const Xte = ML.applyScaler(S.split.Xte, S.scaler);
    const ytr = S.split.ytr, yte = S.split.yte;

    const statusBox = $("#trainStatus");
    statusBox.classList.remove("hidden");
    const btn = $("#trainBtn");
    btn.disabled = true;
    S.results = {};

    // 逐个模型异步训练（避免阻塞 UI）
    let qi = 0;
    function next() {
      if (qi >= chosen.length) {
        setBar(100);
        $("#trainMsg").innerHTML = `<span style="color:var(--pos)">✓ 训练完成</span>，共 ${chosen.length} 个模型。`;
        btn.disabled = false;
        S.maxStep = Math.max(S.maxStep, 9);
        setTimeout(() => goto(6), 500);
        return;
      }
      const m = chosen[qi];
      $("#trainMsg").innerHTML = `正在训练 <b>${m.name}</b> … (${qi + 1}/${chosen.length})`;
      setBar((qi / chosen.length) * 100);

      setTimeout(() => {
        let model, proba, importances = null, coef = null;
        const P = S.params[m.id];
        if (m.id === "LR") {
          model = new ML.LogisticRegression({ iters: P.iters, lr: P.lr, l2: P.l2 }).fit(Xtr, ytr);
          proba = model.predictProba(Xte);
          coef = model.coef();
        } else if (m.id === "DT") {
          model = new ML.DecisionTree({ maxDepth: P.maxDepth, minSamples: P.minSamples }).fit(Xtr, ytr);
          proba = model.predictProba(Xte);
          importances = model.importances;
        } else if (m.id === "RF") {
          model = new ML.RandomForest({ nEstimators: P.nEstimators, maxDepth: P.maxDepth, minSamples: P.minSamples, seed: 42 })
            .fit(Xtr, ytr, p => setBar((qi / chosen.length + p / chosen.length) * 100));
          proba = model.predictProba(Xte);
          importances = model.importances;
        } else if (m.id === "KNN") {
          model = new ML.KNN({ k: P.k }).fit(Xtr, ytr);
          proba = model.predictProba(Xte);
        } else if (m.id === "NB") {
          model = new ML.GaussianNB().fit(Xtr, ytr);
          proba = model.predictProba(Xte);
        } else if (m.id === "SVM") {
          model = new ML.LinearSVM({ C: P.C, lr: P.lr, epochs: P.epochs }).fit(Xtr, ytr);
          proba = model.predictProba(Xte);
          coef = model.coef();
        } else if (m.id === "GBDT") {
          model = new ML.GBDT({ nEstimators: P.nEstimators, maxDepth: P.maxDepth, lr: P.lr, minSamples: 10 })
            .fit(Xtr, ytr, p => setBar((qi / chosen.length + p / chosen.length) * 100));
          proba = model.predictProba(Xte);
          importances = model.importances;
        }
        const met = ML.metricsFrom(yte, proba);
        S.results[m.id] = {
          id: m.id, name: m.name, color: m.color,
          proba: proba, metrics: met, importances: importances, coef: coef
        };
        qi++;
        next();
      }, 30);
    }
    next();
  }
  function setBar(p) { $("#trainBar").style.width = Math.min(100, p) + "%"; }

  /* ---------------- Step 6：预测 ---------------- */
  function renderS6() {
    if (!S.results) { $("#s6Preview").innerHTML = "<div class='callout'>请先在 Step 5 训练模型。</div>"; return; }
    const ids = Object.keys(S.results);
    const yte = S.split.yte, teDates = S.split.teDates;
    $("#s6Meta").textContent = `测试集共 ${yte.length} 条，展示前 12 条（含各模型正类概率与预测标签）。`;
    let h = "<table><thead><tr><th>#</th><th>Date</th><th>真实</th>";
    ids.forEach(id => h += `<th>${id} 概率</th><th>${id} 预测</th>`);
    h += "</tr></thead><tbody>";
    for (let i = 0; i < Math.min(12, yte.length); i++) {
      h += `<tr><td>${i + 1}</td><td>${teDates[i]}</td><td><b>${yte[i]}</b></td>`;
      ids.forEach(id => {
        const p = S.results[id].proba[i];
        const pred = p >= 0.5 ? 1 : 0;
        const ok = pred === yte[i];
        h += `<td>${p.toFixed(3)}</td><td style="color:${ok ? 'var(--pos)' : 'var(--neg)'}">${pred}</td>`;
      });
      h += "</tr>";
    }
    h += "</tbody></table>";
    $("#s6Preview").innerHTML = h;
  }

  /* ---------------- Step 7：评估 ---------------- */
  function renderS7() {
    if (!S.results) { return; }
    const ids = Object.keys(S.results);
    // 找 AUC 最优
    let bestId = ids[0];
    ids.forEach(id => { if (S.results[id].metrics.auc > S.results[bestId].metrics.auc) bestId = id; });

    const tb = $("#s7Table tbody");
    tb.innerHTML = "";
    ids.forEach(id => {
      const m = S.results[id].metrics;
      const tr = document.createElement("tr");
      if (id === bestId) tr.className = "best";
      tr.innerHTML = `<td>${S.results[id].name}</td><td>${fmt(m.acc)}</td><td>${fmt(m.prec)}</td><td>${fmt(m.rec)}</td><td>${fmt(m.f1)}</td><td style="color:var(--pos);font-weight:700">${fmt(m.auc)}</td>`;
      tb.appendChild(tr);
    });

    // ROC 叠加
    destroyChart("s7Roc");
    const datasets = ids.map(id => {
      const r = S.results[id];
      return {
        label: `${id} (AUC=${r.metrics.auc.toFixed(3)})`,
        data: r.metrics.roc.points.map(p => ({ x: p.fpr, y: p.tpr })),
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, pointRadius: 0, tension: 0.1, fill: false
      };
    });
    datasets.push({
      label: "随机基准", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: "#9ca3af", borderDash: [6, 4], borderWidth: 1, pointRadius: 0, fill: false
    });
    charts.s7Roc = new Chart($("#s7Roc"), {
      type: "line",
      data: { datasets: datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: {
          x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate" } },
          y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate" } }
        },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 14, font: { size: 11 } } } }
      }
    });

    // 混淆矩阵选择器
    const sel = $("#s7CmSel");
    sel.innerHTML = ids.map(id => `<option value="${id}">${S.results[id].name}</option>`).join("");
    sel.value = bestId;
    sel.onchange = () => renderCM(sel.value);
    renderCM(bestId);
  }
  function renderCM(id) {
    const cm = S.results[id].metrics.cm;
    $("#s7Cm").innerHTML = `
      <div class="hl"></div><div class="hl">预测 0</div><div class="hl">预测 1</div>
      <div class="hl">真实 0</div>
        <div class="cell tn">${cm.tn}<small>TN 正确回避</small></div>
        <div class="cell fp">${cm.fp}<small>FP 错误买入</small></div>
      <div class="hl">真实 1</div>
        <div class="cell fn">${cm.fn}<small>FN 漏掉机会</small></div>
        <div class="cell tp">${cm.tp}<small>TP 正确买入</small></div>`;
  }

  /* ---------------- Step 8：特征重要性 ---------------- */
  function renderS8() {
    if (!S.results) return;
    const ids = Object.keys(S.results);
    const sel = $("#s8Sel");
    sel.innerHTML = ids.map(id => `<option value="${id}">${S.results[id].name}</option>`).join("");
    sel.onchange = () => drawImportance(sel.value);
    drawImportance(sel.value || ids[0]);
  }
  function drawImportance(id) {
    const r = S.results[id];
    const names = S.featNamesSel;
    let vals, title, isCoef = false, useFallback = false;
    if (id === "LR" || id === "SVM") {
      vals = r.coef; title = `${r.name} · Top-15 特征系数（红负 / 蓝正）`; isCoef = true;
    } else if (r.importances) {
      vals = r.importances; title = `${r.name} · Top-15 特征重要性`;
    } else {
      // KNN / NB 没有内置重要性，用 Pearson |r| 作为替代
      useFallback = true;
      const fs = S.fsRes;
      const corrMap = {};
      fs.correlations.forEach(c => { corrMap[c.name] = c.absr; });
      vals = names.map(n => corrMap[n] || 0);
      title = `${r.name} · 特征相关度代理（|Pearson r|）`;
    }
    $("#s8Title").textContent = title;

    // 排序取 top15
    const arr = names.map((n, i) => ({ name: n, val: vals[i], abs: Math.abs(vals[i]) }));
    arr.sort((a, b) => b.abs - a.abs);
    const top = arr.slice(0, 15).reverse();

    destroyChart("s8Chart");
    charts.s8Chart = new Chart($("#s8Chart"), {
      type: "bar",
      data: {
        labels: top.map(t => t.name),
        datasets: [{
          data: top.map(t => t.val),
          backgroundColor: top.map(t => isCoef ? (t.val >= 0 ? "#2563eb" : "#dc2626") : (useFallback ? "#9333ea" : "#16a34a")),
          borderWidth: 0
        }]
      },
      options: {
        indexAxis: "y", responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { title: { display: true, text: isCoef ? "系数" : (useFallback ? "|Pearson r|" : "重要性") } }, y: { ticks: { font: { size: 11 } } } }
      }
    });
  }

  /* ---------------- Step 9：导出 ---------------- */
  function renderS9() {
    if (!S.results) { $("#s9Summary").innerHTML = "<div class='callout'>请先训练模型。</div>"; return; }
    const d = curData();
    const ids = Object.keys(S.results);
    let bestId = ids[0];
    ids.forEach(id => { if (S.results[id].metrics.auc > S.results[bestId].metrics.auc) bestId = id; });
    const b = S.results[bestId].metrics;
    $("#s9Summary").innerHTML = `
      <div class="badge">数据集：<b>${d.name}</b></div>
      <div class="badge">入选特征：<b>${S.featNamesSel.length}</b> 个</div>
      <div class="badge">划分：<b>时间序列 ${Math.round(S.trainRatio * 100)}/${100 - Math.round(S.trainRatio * 100)}</b></div>
      <div class="badge">最优模型：<b>${S.results[bestId].name}</b></div>
      <div style="margin-top:12px;">
        <span class="param-chip">AUC ${fmt(b.auc)}</span>
        <span class="param-chip">Accuracy ${fmt(b.acc)}</span>
        <span class="param-chip">F1 ${fmt(b.f1)}</span>
      </div>
      <div class="callout info" style="margin-top:14px;">股票预测通常 AUC 落在 0.5–0.6 区间，属金融序列弱信号的真实表现；时间序列划分避免了未来信息泄露。</div>`;
  }

  function exportPredCSV() {
    if (!S.results) return alert("请先训练模型");
    const ids = Object.keys(S.results);
    const yte = S.split.yte, teDates = S.split.teDates;
    let csv = "index,date,y_true," + ids.map(id => `${id}_proba,${id}_pred`).join(",") + "\n";
    for (let i = 0; i < yte.length; i++) {
      let row = `${i},${teDates[i]},${yte[i]}`;
      ids.forEach(id => {
        const p = S.results[id].proba[i];
        row += `,${p.toFixed(5)},${p >= 0.5 ? 1 : 0}`;
      });
      csv += row + "\n";
    }
    download(csv, `predictions_${S.ds}.csv`, "text/csv");
  }
  function exportMetrics() {
    if (!S.results) return alert("请先训练模型");
    const out = { dataset: S.ds, dataset_name: curData().name, features: S.featNamesSel, train_ratio: S.trainRatio, models: {} };
    Object.keys(S.results).forEach(id => {
      const m = S.results[id].metrics;
      out.models[id] = { name: S.results[id].name, accuracy: m.acc, precision: m.prec, recall: m.rec, f1: m.f1, auc: m.auc, confusion_matrix: m.cm };
    });
    download(JSON.stringify(out, null, 2), `metrics_${S.ds}.json`, "application/json");
  }
  function exportModel() {
    if (!S.results) return alert("请先训练模型");
    const out = { dataset: S.ds, scaler: S.scaler, features: S.featNamesSel, params: { train_ratio: S.trainRatio, corr_threshold: S.corrThreshold, models: S.params }, models: {} };
    if (S.results.LR) out.models.LR = { type: "LogisticRegression", coef: S.results.LR.coef };
    if (S.results.RF) out.models.RF = { type: "RandomForest", importances: S.results.RF.importances };
    if (S.results.DT) out.models.DT = { type: "DecisionTree", importances: S.results.DT.importances };
    if (S.results.SVM) out.models.SVM = { type: "LinearSVM", coef: S.results.SVM.coef };
    if (S.results.GBDT) out.models.GBDT = { type: "GBDT", importances: S.results.GBDT.importances };
    download(JSON.stringify(out, null, 2), `model_params_${S.ds}.json`, "application/json");
  }
  function download(content, filename, type) {
    const blob = new Blob([content], { type: type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ---------------- 辅助 ---------------- */
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function destroyChart(id) { if (charts[id]) { charts[id].destroy(); charts[id] = null; } }

  /* ---------------- 事件绑定 ---------------- */
  function bind() {
    $$("#dsSwitch button").forEach(b => b.addEventListener("click", () => switchDataset(b.dataset.ds)));
    $$("[data-goto]").forEach(b => b.addEventListener("click", () => goto(+b.dataset.goto)));

    $("#s3Th").addEventListener("input", e => { S.corrThreshold = +e.target.value; renderS3(); });
    $("#s4Ratio").addEventListener("input", e => { S.trainRatio = +e.target.value; renderS4(); });
    $("#trainBtn").addEventListener("click", train);
    $("#s5Baseline").addEventListener("click", () => setModelSelection(["LR", "RF"]));
    $("#s5All").addEventListener("click", () => setModelSelection(MODEL_DEFS.map(m => m.id)));
    $("#s5Clear").addEventListener("click", () => setModelSelection([]));
    $("#expPred").addEventListener("click", exportPredCSV);
    $("#expMetrics").addEventListener("click", exportMetrics);
    $("#expModel").addEventListener("click", exportModel);
  }

  /* ---------------- 启动 ---------------- */
  function init() {
    if (!DATA || !ML) { document.body.innerHTML = "<p style='padding:40px'>数据或脚本加载失败，请确认 app_data.js / ml.js / vendor/chart.umd.min.js 存在。</p>"; return; }
    initModelParams();
    window._APP = { S, MODEL_DEFS, renderS5, goto, train };
    window.S = S; window.goto = goto;
    Chart.defaults.font.family = '-apple-system,"PingFang SC","Microsoft YaHei",sans-serif';
    Chart.defaults.color = "#6b7280";
    buildNav();
    bind();
    goto(0);
  }
  document.addEventListener("DOMContentLoaded", init);
})();
