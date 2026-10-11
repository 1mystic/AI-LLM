(() => {
  const { ui, col, fmt, esc } = Lab;
  const wilson = (k, n, z = 1.96) => { const p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d; return [Math.max(0, c - h), Math.min(1, c + h)]; };
  const comb = (n, k) => { if (k < 0 || k > n) return 0; let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return r; };
  const passAtK = (n, c, k) => (n - c < k ? 1 : 1 - comb(n - c, k) / comb(n, k));
  function sim(P) {
    const R = LLM.rng(P.seed);
    // per-question difficulty shared by both models -> correlated (paired) outcomes
    const qs = Array.from({ length: P.n }, (_, i) => { const d = R.randn(); const cont = R.next() < P.cont; const pa = 1 / (1 + Math.exp(-(d + Math.log(P.a / (1 - P.a))))), pb = 1 / (1 + Math.exp(-(d + Math.log(P.b / (1 - P.b))))); const boost = cont ? 0.35 : 0; return { cont, a: R.next() < Math.min(0.99, pa + boost), b: R.next() < Math.min(0.99, pb + boost) }; });
    const ka = qs.filter((q) => q.a).length, kb = qs.filter((q) => q.b).length;
    const onlyA = qs.filter((q) => q.a && !q.b).length, onlyB = qs.filter((q) => q.b && !q.a).length;
    const diff = (kb - ka) / P.n, sdd = Math.sqrt(((onlyA + onlyB) / P.n - diff * diff) / P.n);
    const clean = qs.filter((q) => !q.cont), dirty = qs.filter((q) => q.cont);
    return { qs, ka, kb, onlyA, onlyB, diff, ci: [diff - 1.96 * sdd, diff + 1.96 * sdd], cleanA: clean.length ? clean.filter((q) => q.a).length / clean.length : 0, dirtyA: dirty.length ? dirty.filter((q) => q.a).length / dirty.length : 0, nDirty: dirty.length };
  }
  function buildFrames(P) {
    const S = sim(P), F = [], wa = wilson(S.ka, P.n), wb = wilson(S.kb, P.n);
    F.push({ phase: "ci", major: true, title: `Model A scores ${(S.ka / P.n * 100).toFixed(1)}% on ${P.n} questions — 95% CI ${(wa[0] * 100).toFixed(1)}–${(wa[1] * 100).toFixed(1)}%`, text: "A benchmark score is an estimate from a sample of questions. The Wilson interval shows the plausible range of the true accuracy. Halving the error bar needs four times the questions.", tex: "\\hat p\\pm 1.96\\sqrt{\\hat p(1-\\hat p)/n}\\quad(\\text{Wilson is better near 0 or 1})", st: { v: "ci", S, wa, wb } });
    F.push({ phase: "compare", major: true, title: `A vs B: difference ${(S.diff * 100).toFixed(1)} pts, paired 95% CI [${(S.ci[0] * 100).toFixed(1)}, ${(S.ci[1] * 100).toFixed(1)}]`, text: `Compare on the same questions (paired). Only the ${S.onlyA + S.onlyB} questions where they disagree carry information (${S.onlyA} only A right, ${S.onlyB} only B right). ${S.ci[0] > 0 || S.ci[1] < 0 ? "The interval excludes 0: a real difference." : "The interval includes 0: you can't claim either is better."}`, tex: "\\Delta=\\hat p_B-\\hat p_A,\\ \\ \\text{SE}=\\sqrt{\\tfrac{(n_{10}+n_{01})/n-\\Delta^2}{n}}", st: { v: "cmp", S, wa, wb } });
    F.push({ phase: "passk", major: true, title: `pass@k for code: ${P.c} of ${P.ns} samples pass → pass@${P.k} = ${(passAtK(P.ns, P.c, P.k) * 100).toFixed(1)}%`, text: "Sample n solutions per problem, count c that pass the tests, and use the unbiased estimator (Chen et al., 2021). Naively taking 1−(1−c/n)^k is biased. pass@1 measures typical quality; pass@k measures whether the model can solve it at all.", tex: "\\text{pass@}k=\\mathbb E\\Big[1-\\binom{n-c}{k}\\Big/\\binom nk\\Big]", st: { v: "pass" } });
    F.push({ phase: "contam", major: true, title: `Contamination: ${S.nDirty} of ${P.n} questions leaked into training → ${(S.dirtyA * 100).toFixed(0)}% on leaked vs ${(S.cleanA * 100).toFixed(0)}% on clean`, text: "If test questions appear in pre-training data, scores measure memory, not ability. Detect with n-gram overlap, canary strings, perturbed/rephrased variants, or by comparing performance on questions written after the training cut-off.", tex: "\\text{gap}=\\text{acc}_{\\text{leaked}}-\\text{acc}_{\\text{clean}}", st: { v: "contam", S } });
    F.push({ phase: "life", major: true, title: "Benchmarks saturate — so the field keeps moving the goalposts", text: "MMLU, GSM8K and HumanEval went from hard to near-ceiling in a few years. Harder and agentic successors (GPQA, SWE-bench Verified, Humanity's Last Exam, ARC-AGI, τ-bench, terminal/computer-use suites) followed. Always check current leaderboards and the evaluation setup: prompts, tools, sampling and number of attempts change scores a lot.", tex: "", st: { v: "life" } });
    return F;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "bench", fps: 0.4, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("resample", "resample", true),
      side: [
        { title: "benchmark", html: ui.select("n", "questions n", [[50, "50"], [200, "200"], [500, "500"], [2000, "2,000"]], 200) + ui.range("a", "true accuracy A", 0.3, 0.95, 0.01, 0.72) + ui.range("b", "true accuracy B", 0.3, 0.95, 0.01, 0.75) + ui.range("cont", "contaminated share", 0, 0.5, 0.05, 0.15) },
        { title: "pass@k", html: ui.range("ns", "samples per problem n", 1, 50, 1, 20) + ui.range("c", "correct samples c", 0, 50, 1, 4) + ui.range("k", "k", 1, 20, 1, 5) },
      ],
      phases: { ci: { label: "uncertainty", color: 0 }, compare: { label: "comparison", color: 4 }, passk: { label: "pass@k", color: 3 }, contam: { label: "contamination", color: 1 }, life: { label: "saturation", color: 2 } },
      panels: [{ id: "w", title: "95% CI half-width vs number of questions", sub: "at the observed accuracy", html: `<div data-r="w"></div>` }],
      onFrame: render,
    });
    let seed = 1;
    const P = () => { const ns = lab.val("ns"); return { n: +lab.val("n"), a: lab.val("a"), b: lab.val("b"), cont: lab.val("cont"), ns, c: Math.min(lab.val("c"), ns), k: Math.min(lab.val("k"), ns), seed }; };
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); const p = P(); lab.R("w").innerHTML = LLM.pbars([50, 100, 200, 500, 1000, 2000, 5000].map((n) => ({ l: `n = ${n}`, v: 1.96 * Math.sqrt(p.a * (1 - p.a) / n), text: "±" + (196 * Math.sqrt(p.a * (1 - p.a) / n)).toFixed(1) + " pts", on: n === p.n })), { max: 0.15, pct: false, w: 130 }); }
    const bar = (l, k, n, ci, c) => `<div class="pb-row"><span class="pb-l">${l}</span><span class="pb-track" style="width:280px;position:relative"><span class="pb-fill" style="width:${k / n * 100}%;background:${c}"></span><i style="position:absolute;left:${ci[0] * 100}%;width:${(ci[1] - ci[0]) * 100}%;top:45%;height:2px;background:var(--text)"></i></span><span class="pb-v">${(k / n * 100).toFixed(1)}%</span></div>`;
    function render(f) {
      const st = f.st, p = P(), el = lab.R("st");
      if (st.v === "ci" || st.v === "cmp") {
        const S = st.S;
        el.innerHTML = `<div class="pbars">${bar("model A", S.ka, p.n, st.wa, col(0))}${st.v === "cmp" ? bar("model B", S.kb, p.n, st.wb, col(3)) : ""}</div>` + (st.v === "cmp" ? `<div class="g4" style="margin-top:12px"><div class="box"><h5>both right</h5><div class="big-num">${S.qs.filter((q) => q.a && q.b).length}</div></div><div class="box"><h5>only A</h5><div class="big-num">${S.onlyA}</div></div><div class="box"><h5>only B</h5><div class="big-num">${S.onlyB}</div></div><div class="box"><h5>both wrong</h5><div class="big-num">${S.qs.filter((q) => !q.a && !q.b).length}</div></div></div>` : `<div class="sub-cap" style="margin-top:12px">each square = one question (green = correct)</div><div style="display:flex;flex-wrap:wrap;gap:2px;max-width:640px">${S.qs.slice(0, 400).map((q) => `<i style="width:9px;height:9px;border-radius:2px;background:${q.a ? col(2) : "var(--border)"}"></i>`).join("")}</div>`);
      } else if (st.v === "pass") {
        const ks = [1, 2, 5, 10, 20].filter((k) => k <= p.ns);
        el.innerHTML = `<div class="sub-cap">n = ${p.ns}, c = ${p.c}</div>` + LLM.pbars(ks.map((k) => ({ l: `pass@${k}`, v: passAtK(p.ns, p.c, k), on: k === p.k })), { max: 1, w: 280 }) + `<div class="sub-cap" style="margin-top:8px">naive 1−(1−c/n)^k (biased)</div>` + LLM.pbars(ks.map((k) => ({ l: `naive@${k}`, v: 1 - Math.pow(1 - p.c / p.ns, k), color: col(1) })), { max: 1, w: 280 });
      } else if (st.v === "contam") {
        const S = st.S;
        el.innerHTML = LLM.pbars([{ l: "clean questions", v: S.cleanA, color: col(2) }, { l: "leaked questions", v: S.dirtyA, color: col(1) }, { l: "reported (all)", v: S.ka / p.n, color: col(0) }], { max: 1, w: 280 }) + `<div class="note">Simulation: leaked questions get +35 points of “memorised” accuracy.</div>`;
      } else {
        const rows = [["2020-21", "MMLU, GSM8K, HumanEval introduced"], ["2023-24", "frontier models near ceiling on all three; GPQA, SWE-bench appear"], ["2025", "Humanity's Last Exam, SWE-bench Verified, agentic and computer-use suites become headline numbers"], ["2026", "focus on long-horizon agent tasks, pass^k reliability, private held-out sets"]];
        el.innerHTML = `<div class="rank-list">${rows.map((r) => `<div class="doc-card"><div class="dc-head"><b>${r[0]}</b></div><div style="font-size:12px">${esc(r[1])}</div></div>`).join("")}</div><div class="note">Scores change monthly; check current leaderboards rather than any number quoted here.</div>`;
      }
      lab.readout(`<div class="kv"><span>questions</span><b>${p.n}</b><span>± (95%)</span><b>${(196 * Math.sqrt(p.a * (1 - p.a) / p.n)).toFixed(1)} pts</b><span>pass@${p.k}</span><b>${(passAtK(p.ns, p.c, p.k) * 100).toFixed(1)}%</b></div>`);
    }
    lab.watch(["n", "a", "b", "cont", "ns", "c", "k"], () => rebuild("end"));
    lab.q('[data-b="resample"]').onclick = () => { seed++; rebuild(); };
    rebuild();
    return lab.destroy;
  }
  LLM.extras("benchmarks", {
    traits: { stage: "evaluation", year: "2020", level: 1, math: 2, prod: 3, trend: false },
    tex: [{ name: "Wilson interval", tex: "\\frac{\\hat p+\\frac{z^2}{2n}\\pm z\\sqrt{\\frac{\\hat p(1-\\hat p)}{n}+\\frac{z^2}{4n^2}}}{1+\\frac{z^2}{n}}" }, { name: "Unbiased pass@k", tex: "1-\\binom{n-c}{k}/\\binom nk" }, { name: "Paired difference", tex: "\\text{SE}(\\Delta)=\\sqrt{\\big((n_{10}+n_{01})/n-\\Delta^2\\big)/n}" }],
    complexity: { train: "n/a", predict: "|Q|\\times\\text{samples}\\times\\text{model calls}", memory: "-", note: "Agentic benchmarks cost far more per item (many steps, tool calls), so they often have few hundred items and wide intervals." },
    history: [{ year: "2018", text: "<b>GLUE</b>, then SuperGLUE: NLU benchmarks saturated within ~2 years." }, { year: "2020-21", text: "<b>MMLU</b> (Hendrycks et al.), <b>GSM8K</b>, <b>HumanEval</b> with pass@k (Chen et al.)." }, { year: "2023", text: "<b>GPQA</b>, <b>SWE-bench</b>, Chatbot Arena (pairwise human votes); contamination studies." }, { year: "2024-25", text: "<b>SWE-bench Verified</b>, <b>Humanity's Last Exam</b>, ARC-AGI-2, τ-bench (pass^k); “Adding error bars to evals” (Miller, 2024)." }],
    libraries: [["lm-evaluation-harness", "lm_eval --model hf --tasks mmlu,gsm8k"], ["Inspect (UK AISI)", "inspect eval task.py --model ..."], ["HELM", "holistic multi-metric evaluation"]],
    related: [{ id: "llm-judge", why: "when there's no exact answer" }, { id: "rag-evals", why: "application-level evals" }, { id: "scaling-laws", why: "predicting benchmark gains" }, { id: "hallucination", why: "calibration metrics" }],
  });
  MLApp.register({
    id: "benchmarks", name: "Benchmarks, Error Bars & pass@k", category: "Evaluation", tagline: "how much should you trust a score?",
    description: "Simulate a benchmark run: Wilson confidence intervals, paired comparisons between two models, the unbiased pass@k estimator versus the naive one, and how contamination inflates scores.",
    info: {
      type: "Evaluation methodology - statistically sound benchmark scores and comparisons.", scenario: "Reading leaderboards, choosing models, running internal evals.", inputs: "Per-item outcomes for one or more models.", output: "Scores with uncertainty, significance of differences.",
      intuition: { definition: "A benchmark is a sample of possible questions. Its score has an error bar like any poll. Comparisons should be paired, code benchmarks should use unbiased pass@k, and leaked questions make scores meaningless.", steps: ["Run every model on the same items.", "Report accuracy with a confidence interval.", "Compare pairwise on disagreements.", "Check for contamination."], applications: ["Model selection", "Release decisions", "Research claims"] },
      math: [{ title: "Error bar", formula: "±1.96√(p(1−p)/n)", note: "n = 200, p = 0.75 → ±6 pts." }, { title: "pass@k", formula: "1 − C(n−c,k)/C(n,k)", note: "Unbiased." }],
      pipeline: [{ label: "items" }, { label: "run models" }, { label: "score + CI" }, { label: "paired test", accent: "green" }],
      assumptions: [{ name: "Items are representative", why: "Scores generalise only to the item distribution.", check: "Match to your use case." }],
      metrics: ["Accuracy ± CI", "pass@k / pass^k", "Contamination gap"], typicalUses: ["Leaderboards"], diagnostics: ["Tiny gaps on small sets → not significant."],
      advantages: ["Cheap, comparable", "Reproducible"], limitations: [{ name: "Saturation and contamination", note: "", fix: "fresh, private, harder sets" }],
      pitfalls: [{ problem: "Comparing numbers run with different prompts/settings", solution: "Re-run under one harness." }],
      workedExample: { setup: "n = 20 samples, c = 4 correct, k = 5.", steps: ["C(16,5) = 4,368; C(20,5) = 15,504.", "pass@5 = 1 − 4368/15504 = 0.718.", "Naive 1 − 0.8⁵ = 0.672 (biased low here)."], result: "pass@5 ≈ 71.8%" },
      quickRef: [{ name: "CI", formula: "Wilson" }, { name: "Compare", formula: "paired" }, { name: "Code", formula: "unbiased pass@k" }],
      code: `import numpy as np
def pass_at_k(n, c, k):
    if n - c < k: return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
from statsmodels.stats.proportion import proportion_confint
lo, hi = proportion_confint(150, 200, method="wilson")`,
      whyChain: [{ q: "Why paired comparisons?", a: "Question difficulty varies hugely. Pairing removes that shared variance, so the same number of questions detects much smaller differences." }],
    },
    mount,
  });
})();
