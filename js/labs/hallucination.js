(() => {
  const { ui, col, fmt, esc } = Lab;
  const sig = (x) => 1 / (1 + Math.exp(-x)), logit = (p) => Math.log(p / (1 - p));
  function data(seed, over) {
    const R = LLM.rng(seed);
    return Array.from({ length: 600 }, () => { const z = R.randn() * 1.6 + 1; const conf = sig(z); const truth = R.next() < sig(z / over - 0.3); return { conf: Math.min(0.995, Math.max(0.005, conf)), ok: truth }; });
  }
  const scale = (D, T) => D.map((d) => ({ ...d, c: sig(logit(d.conf) / T) }));
  function ece(D) { const bins = Array.from({ length: 10 }, () => ({ n: 0, c: 0, a: 0 })); D.forEach((d) => { const b = Math.min(9, Math.floor(d.c * 10)); bins[b].n++; bins[b].c += d.c; bins[b].a += d.ok ? 1 : 0; }); let e = 0; bins.forEach((b) => { if (b.n) e += (b.n / D.length) * Math.abs(b.a / b.n - b.c / b.n); }); return { e, bins }; }
  const SAMPLES = {
    known: { q: "What is the capital of Australia?", answers: ["Canberra.", "It's Canberra.", "Canberra", "The capital is Canberra.", "Canberra, ACT.", "Canberra.", "Canberra is the capital.", "Canberra.", "It is Canberra.", "Canberra."], cluster: (a) => "Canberra" },
    unknown: { q: "Who won the 1931 Nimbus regional cycling cup?", answers: ["Arthur Lane.", "It was Maria Costa.", "Arthur Lane won.", "J. Patel.", "Henri Dubois.", "Maria Costa.", "I believe Henri Dubois.", "Tom Reid.", "Arthur Lane.", "J. Patel won it."], cluster: (a) => (a.match(/Arthur Lane|Maria Costa|J\. Patel|Henri Dubois|Tom Reid/) || ["?"])[0] },
  };
  function entropies(s) {
    const H = (xs) => { const m = new Map(); xs.forEach((x) => m.set(x, (m.get(x) || 0) + 1)); return -[...m.values()].reduce((a, c) => a + (c / xs.length) * Math.log(c / xs.length), 0); };
    return { lexical: H(s.answers.map((a) => a.toLowerCase())), semantic: H(s.answers.map(s.cluster)), clusters: [...new Set(s.answers.map(s.cluster))] };
  }
  function buildFrames(P) {
    const D = data(P.seed, P.over), raw = scale(D, 1), cal = scale(D, P.T);
    let bestT = 1, bestE = 9; for (let T = 0.5; T <= 4; T += 0.05) { const e = ece(scale(D, T)).e; if (e < bestE) { bestE = e; bestT = T; } }
    const sel = cal.filter((d) => d.c >= P.tau), cov = sel.length / cal.length, acc = sel.length ? sel.filter((d) => d.ok).length / sel.length : 1;
    const F = [];
    F.push({ phase: "what", major: true, title: "Hallucination: fluent, confident, wrong", text: "Language models are trained to produce plausible continuations, and evaluation schemes that reward guessing over “I don't know” encourage confident errors. Two practical defences: know when the model is likely wrong (uncertainty), and give it the facts (grounding, see RAG).", tex: "", st: { v: "rel", D: raw } });
    F.push({ phase: "cal", major: true, title: `Reliability diagram (raw): ECE = ${fmt(ece(raw).e * 100, 1)}%`, text: "Bucket answers by stated confidence and compare with actual accuracy. A calibrated model lies on the diagonal: of answers given with 80% confidence, 80% are right. Bars below the diagonal mean overconfidence.", tex: "\\text{ECE}=\\sum_b\\frac{n_b}{N}\\,|\\text{acc}_b-\\text{conf}_b|", st: { v: "rel", D: raw } });
    F.push({ phase: "cal", title: `Temperature scaling T = ${P.T}: ECE = ${fmt(ece(cal).e * 100, 1)}% (best T ≈ ${fmt(bestT, 2)})`, text: "Divide the logit of the confidence by a single temperature fitted on held-out data. It fixes systematic over/under-confidence without changing which answer is chosen.", tex: "c'=\\sigma\\big(\\operatorname{logit}(c)/T\\big)", st: { v: "rel", D: cal } });
    F.push({ phase: "abstain", major: true, title: `Answer only when confidence ≥ ${P.tau}: coverage ${(cov * 100).toFixed(0)}%, accuracy ${(acc * 100).toFixed(0)}%`, text: `Abstaining on low-confidence questions trades coverage for accuracy. Errors among answered questions drop from ${((1 - cal.filter((d) => d.ok).length / cal.length) * 100).toFixed(0)}% to ${((1 - acc) * 100).toFixed(0)}%. This only works if confidence is calibrated.`, tex: "\\text{coverage}=\\Pr[c'\\ge\\tau],\\ \\ \\text{risk}=\\Pr[\\text{wrong}\\mid c'\\ge\\tau]", st: { v: "sel", D: cal } });
    ["known", "unknown"].forEach((k, i) => { const s = SAMPLES[k], E = entropies(s); F.push({ phase: "sem", major: i === 0, title: `Semantic entropy: “${s.q}” → ${fmt(E.semantic, 2)} nats (${E.clusters.length} meaning${E.clusters.length > 1 ? "s" : ""})`, text: i === 0 ? "Sample several answers at temperature > 0 and cluster them by meaning (bidirectional entailment). Wording varies, so lexical entropy is high, but every sample means “Canberra”: low semantic entropy → likely reliable." : `Here samples disagree in meaning (${E.clusters.join(", ")}): high semantic entropy, a strong signal of confabulation (Farquhar et al., Nature 2024). The right response is to abstain or retrieve.`, tex: "SE=-\\sum_{c}p(c\\mid x)\\log p(c\\mid x)", st: { v: "sem", s, E } }); });
    F.push({ phase: "fix", major: true, title: "Mitigations stack", text: "Ground answers in retrieved sources and cite them; allow and reward abstention; calibrate and threshold confidence; sample-and-check consistency; verify claims with tools or a second model; and train against hallucination (post-training that rewards “I don't know” when appropriate). None is perfect, so combine them.", tex: "", st: { v: "fix" } });
    return F;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "hall", fps: 0.4, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("resample", "resample", true),
      side: [{ title: "model", html: ui.range("over", "overconfidence", 1, 3, 0.1, 1.8) + ui.range("T", "temperature T", 0.5, 4, 0.05, 1.8) + ui.range("tau", "answer threshold τ", 0.5, 0.99, 0.01, 0.8) }],
      phases: { what: { label: "problem", color: 1 }, cal: { label: "calibration", color: 0 }, abstain: { label: "abstention", color: 3 }, sem: { label: "semantic entropy", color: 4 }, fix: { label: "mitigation", color: 2 } },
      panels: [{ id: "rc", title: "risk-coverage curve", sub: "error rate among answered questions vs coverage", html: `<div data-r="rc"></div>` }],
      onFrame: render,
    });
    let seed = 4;
    const P = () => ({ over: lab.val("over"), T: lab.val("T"), tau: lab.val("tau"), seed });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); rc(); }
    function rc() {
      const p = P(), D = scale(data(p.seed, p.over), p.T).sort((a, b) => b.c - a.c), W = 300, H = 150;
      const pts = []; let wrong = 0; D.forEach((d, i) => { if (!d.ok) wrong++; if (i % 10 === 9) pts.push([(i + 1) / D.length, wrong / (i + 1)]); });
      const x = d3.scaleLinear().domain([0, 1]).range([34, W - 8]), y = d3.scaleLinear().domain([0, Math.max(0.5, d3.max(pts, (q) => q[1]))]).range([H - 18, 6]);
      lab.R("rc").innerHTML = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0">${y.ticks(3).map((t) => `<line x1="34" x2="${W - 8}" y1="${y(t)}" y2="${y(t)}" stroke="var(--border-soft)"/><text x="30" y="${y(t) + 3}" text-anchor="end" class="lbl" style="font-size:9px">${(t * 100).toFixed(0)}%</text>`).join("")}<path d="${d3.line()(pts.map((q) => [x(q[0]), y(q[1])]))}" fill="none" stroke="${col(1)}" stroke-width="2"/><text x="${W - 8}" y="${H - 4}" text-anchor="end" class="lbl" style="font-size:9px">coverage →</text></svg>`;
    }
    function render(f) {
      const st = f.st, p = P(), el = lab.R("st");
      if (st.v === "rel" || st.v === "sel") {
        const E = ece(st.D), W = 300, H = 230, x = d3.scaleLinear().domain([0, 1]).range([36, W - 10]), y = d3.scaleLinear().domain([0, 1]).range([H - 26, 10]);
        let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:340px;background:transparent;border:0"><line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="var(--text-faint)" stroke-dasharray="4 3"/>`;
        E.bins.forEach((b, i) => { if (!b.n) return; const a = b.a / b.n; s += `<rect x="${x(i / 10) + 1}" y="${y(a)}" width="${x(0.1) - x(0) - 2}" height="${y(0) - y(a)}" fill="${col(0)}" opacity=".8"/><rect x="${x(i / 10) + 1}" y="${y(b.c / b.n)}" width="${x(0.1) - x(0) - 2}" height="2" fill="var(--series-2)"/>`; });
        if (st.v === "sel") s += `<line x1="${x(p.tau)}" x2="${x(p.tau)}" y1="${y(0)}" y2="${y(1)}" stroke="var(--series-4)" stroke-width="2"/><text x="${x(p.tau) - 4}" y="20" text-anchor="end" class="lbl" style="font-size:9px">abstain ←</text>`;
        s += `<text x="${(x(0) + x(1)) / 2}" y="${H - 6}" text-anchor="middle" class="lbl" style="font-size:9.5px">stated confidence</text><text x="12" y="${y(0.5)}" class="lbl" style="font-size:9.5px" transform="rotate(-90 12 ${y(0.5)})" text-anchor="middle">accuracy</text></svg>`;
        const sel = st.D.filter((d) => d.c >= p.tau);
        el.innerHTML = `<div style="display:flex;gap:18px;flex-wrap:wrap;align-items:flex-start">${s}<div style="flex:1;min-width:220px">${LLM.pbars([{ l: "ECE", v: E.e, text: (E.e * 100).toFixed(1) + "%", color: col(1) }, { l: "overall accuracy", v: st.D.filter((d) => d.ok).length / st.D.length, color: col(2) }, { l: "mean confidence", v: st.D.reduce((a, d) => a + d.c, 0) / st.D.length, color: col(0) }].concat(st.v === "sel" ? [{ l: "coverage", v: sel.length / st.D.length, color: col(4) }, { l: "accuracy when answering", v: sel.length ? sel.filter((d) => d.ok).length / sel.length : 1, color: col(3) }] : []), { max: 1, w: 140 })}<div class="note">blue bars = actual accuracy per bin; red ticks = mean confidence in the bin; dashed = perfect calibration. Simulated model.</div></div></div>`;
      } else if (st.v === "sem") {
        const s = st.s, E = st.E;
        el.innerHTML = `<div class="sub-cap">10 sampled answers to: <b>${esc(s.q)}</b></div><div class="g2"><div class="rank-list">${s.answers.map((a) => `<div class="doc-card" style="border-left:3px solid ${col(E.clusters.indexOf(s.cluster(a)))}"><span style="font-size:12px">${esc(a)}</span></div>`).join("")}</div><div>${LLM.pbars([{ l: "lexical entropy", v: E.lexical, text: fmt(E.lexical, 2), color: col(5) }, { l: "semantic entropy", v: E.semantic, text: fmt(E.semantic, 2), color: col(1) }], { max: Math.log(10), pct: false, w: 140 })}<div class="sub-cap" style="margin-top:8px">meaning clusters</div>${E.clusters.map((c, i) => `<span class="tk tk-c${i % 7}">${esc(c)} ×${s.answers.filter((a) => s.cluster(a) === c).length}</span> `).join("")}</div></div>`;
      } else {
        el.innerHTML = `<div class="g3">${[["ground", "retrieve sources; answer only from them; cite"], ["abstain", "allow and reward ‘I don't know’"], ["calibrate", "temperature-scale; threshold confidence"], ["sample & compare", "self-consistency, semantic entropy"], ["verify", "tools, code execution, a checker model"], ["train", "post-training that penalises confident errors"]].map(([h, t]) => `<div class="box"><h5>${h}</h5><div style="font-size:12px">${t}</div></div>`).join("")}</div>`;
      }
      lab.readout(`<div class="kv"><span>T</span><b>${p.T}</b><span>threshold τ</span><b>${p.tau}</b></div>`);
    }
    lab.watch(["over", "T", "tau"], () => rebuild("end"));
    lab.q('[data-b="resample"]').onclick = () => { seed++; rebuild(); };
    rebuild();
    return lab.destroy;
  }
  LLM.extras("hallucination", {
    traits: { stage: "evaluation", year: "2023", level: 2, math: 2, prod: 3, trend: true },
    tex: [{ name: "ECE", tex: "\\sum_b\\frac{n_b}{N}|\\text{acc}_b-\\text{conf}_b|" }, { name: "Temperature scaling", tex: "\\hat p=\\operatorname{softmax}(z/T)" }, { name: "Semantic entropy", tex: "-\\sum_c p(c\\mid x)\\log p(c\\mid x),\\ \\ p(c\\mid x)=\\sum_{s\\in c}p(s\\mid x)" }],
    complexity: { train: "T: 1 parameter fit", predict: "semantic entropy: k samples + O(k^2) entailment checks", memory: "-", note: "Sampling-based detectors multiply inference cost by the number of samples (typically 5-10)." },
    history: [{ year: "2017", text: "<b>Guo et al.</b>: modern neural nets are miscalibrated; temperature scaling." }, { year: "2022", text: "<b>Kadavath et al.</b>: “Language Models (Mostly) Know What They Know”; TruthfulQA." }, { year: "2023", text: "SelfCheckGPT (sample consistency); RLHF found to hurt calibration of chat models." }, { year: "2024", text: "<b>Farquhar et al.</b> (Nature): semantic entropy detects confabulations." }, { year: "2025", text: "OpenAI “Why language models hallucinate”: training and evaluation reward guessing; argue for crediting abstention." }],
    libraries: [["netcal / torchmetrics", "CalibrationError(task='binary', n_bins=10)"], ["semantic_uncertainty (Farquhar)", "reference implementation of semantic entropy"], ["SelfCheckGPT", "SelfCheckNLI().predict(sentences, sampled_passages)"]],
    related: [{ id: "rag-pipeline", why: "grounding" }, { id: "rag-evals", why: "faithfulness" }, { id: "decoding", why: "temperature and sampling" }, { id: "softmax-ce", why: "where confidence comes from" }, { id: "benchmarks", why: "rewarding abstention in evals" }],
  });
  MLApp.register({
    id: "hallucination", name: "Hallucination, Calibration & Semantic Entropy", category: "Interpretability & Safety", tagline: "know when the model doesn't know", isNew: true,
    description: "Plot a reliability diagram for an overconfident model, fix it with temperature scaling, trade coverage for accuracy by abstaining below a confidence threshold, and use semantic entropy over sampled answers to flag confabulation.",
    info: {
      type: "Reliability methods - measuring and acting on model uncertainty to reduce confident errors.", scenario: "Any deployment where wrong answers are costly: support, medical/legal info, agents taking actions.", inputs: "Model confidences or multiple samples; held-out labels for calibration.", output: "Calibrated confidence, abstention decisions, hallucination flags.",
      intuition: { definition: "A hallucination is a confident answer that is not supported by fact. If you can measure how sure the model really is, you can refuse, retrieve or double-check when it's unsure. Calibration makes confidence numbers honest; semantic entropy asks the model several times and checks whether its answers mean the same thing.", steps: ["Measure calibration (reliability diagram, ECE).", "Fit a temperature on held-out data.", "Pick an abstention threshold for the desired risk.", "For free-form answers, sample and cluster by meaning.", "Ground and verify high-stakes claims."], applications: ["Abstaining assistants", "Escalation to humans", "Flagging claims for review"] },
      math: [{ title: "ECE", formula: "Σ (n_b/N)|acc_b − conf_b|", note: "0 = perfectly calibrated." }, { title: "Semantic entropy", formula: "entropy over meaning clusters", note: "High → likely confabulation." }],
      pipeline: [{ label: "answer + confidence" }, { label: "calibrate" }, { label: "threshold / sample" }, { label: "answer, abstain or verify", accent: "green" }],
      assumptions: [{ name: "Held-out labels resemble deployment", why: "Calibration shifts with distribution.", check: "Recalibrate per domain." }],
      metrics: ["ECE", "Risk-coverage / AURC", "Hallucination rate on QA sets", "AUROC of uncertainty for error detection"], typicalUses: ["Safety-critical QA"], diagnostics: ["High ECE after RLHF → temperature scaling or verbalised-confidence training."],
      advantages: ["Cheap (temperature)", "Model-agnostic (sampling)"], limitations: [{ name: "Confidently consistent errors", note: "the model can be wrong the same way every time", fix: "grounding and verification" }],
      pitfalls: [{ problem: "Using raw token probabilities of chat models as calibrated", solution: "Measure first; post-training often distorts them." }],
      workedExample: { setup: "10 samples for the unknown-cup question: 3 Arthur Lane, 2 Maria Costa, 2 J. Patel, 2 Henri Dubois, 1 Tom Reid.", steps: ["Cluster probabilities: 0.3, 0.2, 0.2, 0.2, 0.1.", "SE = −Σ p log p ≈ 1.56 nats.", "Canberra case: one cluster → SE = 0."], result: "High SE → abstain or retrieve" },
      quickRef: [{ name: "Calibrate", formula: "σ(logit/T)" }, { name: "Abstain", formula: "c' < τ" }, { name: "Detect", formula: "semantic entropy" }],
      code: `import numpy as np
from scipy.optimize import minimize_scalar
def nll(T): p = 1/(1+np.exp(-logit_c/T)); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
T = minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x
# semantic entropy: cluster samples with an NLI model (bidirectional entailment), then entropy over clusters`,
      whyChain: [{ q: "Why do models hallucinate instead of saying 'I don't know'?", a: "Next-token training rewards plausible text, and most benchmarks score abstention as wrong, so guessing maximises expected score. Changing incentives (crediting abstention) and grounding both help." }],
    },
    mount,
  });
})();
