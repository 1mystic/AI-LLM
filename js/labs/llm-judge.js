(() => {
  const { ui, col, fmt, esc } = Lab;
  function sim(P) {
    const R = LLM.rng(P.seed), items = [];
    for (let i = 0; i < P.n; i++) {
      const qa = R.randn(), qb = R.randn(), la = R.next(), lb = R.next();
      const human = qa + 0.3 * R.randn() > qb ? "A" : "B";
      const judge = (x, y, lx, ly) => x - y + P.pos + P.verb * (lx - ly) * 2 + P.noise * R.randn() > 0; // true = first wins
      const ab = judge(qa, qb, la, lb) ? "A" : "B";
      const ba = judge(qb, qa, lb, la) ? "B" : "A";
      const consistent = ab === ba;
      const final = P.swap ? (consistent ? ab : "tie") : ab;
      items.push({ human, ab, ba, consistent, final, longer: la > lb ? "A" : "B" });
    }
    const scored = items.filter((x) => x.final !== "tie");
    const agree = scored.filter((x) => x.final === x.human).length / Math.max(1, scored.length);
    // Cohen's kappa on A/B labels (ties dropped)
    const pa = scored.filter((x) => x.final === "A").length / Math.max(1, scored.length), ph = scored.filter((x) => x.human === "A").length / Math.max(1, scored.length);
    const pe = pa * ph + (1 - pa) * (1 - ph), kappa = (agree - pe) / (1 - pe || 1);
    return { items, agree, kappa, consistency: items.filter((x) => x.consistent).length / items.length, firstWins: items.filter((x) => x.ab === "A").length / items.length, longerWins: scored.filter((x) => x.final === x.longer).length / Math.max(1, scored.length), ties: items.length - scored.length };
  }
  function buildFrames(P) {
    const S = sim(P), F = [];
    F.push({ phase: "setup", major: true, title: `LLM-as-judge: ${P.n} pairwise comparisons with human labels`, text: "Open-ended outputs have no exact answer, so a strong model is asked “which response is better, A or B?” (pairwise) or to grade against a rubric (pointwise). It's cheap and scalable, but it's a measuring instrument with biases you must calibrate.", tex: "\\hat y=\\text{Judge}(q,\\,r_A,\\,r_B,\\,\\text{rubric})", st: { v: "setup", S } });
    F.push({ phase: "bias", major: true, title: `Position bias: the first response wins ${(S.firstWins * 100).toFixed(0)}% of the time`, text: "With no bias, the first slot would win about 50%. Judges often prefer whichever answer they read first (or last). Measure it by swapping the order.", tex: "P(\\text{first wins})\\overset{?}{=}0.5", st: { v: "bias", S } });
    F.push({ phase: "bias", title: `Swap test: verdicts consistent on ${(S.consistency * 100).toFixed(0)}% of pairs`, text: P.swap ? `Judge each pair in both orders; keep the verdict only if both agree, otherwise call it a tie (${S.ties} ties). This cancels position bias at twice the cost.` : "Turn on “swap & require agreement” to judge both orders and discard inconsistent verdicts.", tex: "\\text{verdict}=\\begin{cases}v&v_{AB}=v_{BA}\\\\\\text{tie}&\\text{otherwise}\\end{cases}", st: { v: "swap", S } });
    F.push({ phase: "bias", title: `Verbosity bias: the longer answer wins ${(S.longerWins * 100).toFixed(0)}% of decided pairs`, text: "Judges reward length and confident formatting. Counter with rubrics that penalise padding, length-controlled win rates (as in AlpacaEval 2.0) or reference answers. Self-preference (judging its own model's outputs) is another known bias.", tex: "", st: { v: "verb", S } });
    F.push({ phase: "agree", major: true, title: `Agreement with humans ${(S.agree * 100).toFixed(0)}%, Cohen's κ = ${fmt(S.kappa, 2)}`, text: "Validate the judge on a human-labelled sample before trusting it. κ corrects for agreement by chance: 0 = chance, 1 = perfect; > 0.6 is usually considered substantial. Report judge reliability alongside results.", tex: "\\kappa=\\frac{p_o-p_e}{1-p_e}", st: { v: "agree", S } });
    F.push({ phase: "passk", major: true, title: `Agent reliability: pass@${P.k} = ${((1 - Math.pow(1 - P.p, P.k)) * 100).toFixed(0)}% but pass^${P.k} = ${(Math.pow(P.p, P.k) * 100).toFixed(0)}%`, text: "pass@k: succeeds at least once in k tries (good for “can it ever?”). pass^k (τ-bench): succeeds in all k independent tries, which is what a user who relies on an agent daily experiences. A 90% agent passes all 8 runs only 43% of the time.", tex: "\\text{pass@}k=1-(1-p)^k,\\qquad \\text{pass}^k=p^k", st: { v: "pass" } });
    return F;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "judge", fps: 0.4, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("resample", "resample", true),
      side: [
        { title: "judge", html: ui.range("pos", "position bias", 0, 1.5, 0.05, 0.5) + ui.range("verb", "verbosity bias", 0, 1.5, 0.05, 0.4) + ui.range("noise", "judge noise", 0.1, 2, 0.05, 0.6) + ui.check("swap", "swap & require agreement", false) + ui.select("n", "comparisons", [[100, "100"], [400, "400"], [1000, "1,000"]], 400) },
        { title: "agent trials", html: ui.range("p", "per-trial success p", 0.5, 0.99, 0.01, 0.9) + ui.range("k", "k", 1, 16, 1, 8) },
      ],
      phases: { setup: { label: "setup", color: 6 }, bias: { label: "biases", color: 1 }, agree: { label: "validation", color: 2 }, passk: { label: "pass^k", color: 3 } },
      panels: [{ id: "pk", title: "pass@k vs pass^k", html: `<div data-r="pk"></div>` }],
      onFrame: render,
    });
    let seed = 2;
    const P = () => ({ pos: lab.val("pos"), verb: lab.val("verb"), noise: lab.val("noise"), swap: lab.val("swap"), n: +lab.val("n"), p: lab.val("p"), k: lab.val("k"), seed });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); const p = P(); lab.R("pk").innerHTML = LLM.pbars([1, 2, 4, 8, 16].map((k) => ({ l: `pass@${k}`, v: 1 - Math.pow(1 - p.p, k), color: col(2), on: k === p.k })).concat([1, 2, 4, 8, 16].map((k) => ({ l: `pass^${k}`, v: Math.pow(p.p, k), color: col(1), on: k === p.k }))), { max: 1, w: 120 }); }
    function render(f) {
      const st = f.st, S = st.S, p = P(), el = lab.R("st");
      if (st.v === "pass") { el.innerHTML = `<div class="sub-cap">${p.k} independent runs of the same task, p = ${p.p}</div><div style="display:flex;gap:4px;margin:8px 0">${Array.from({ length: p.k }, (_, i) => `<div class="box" style="text-align:center;min-width:34px">run ${i + 1}<div class="big-num" style="font-size:16px">${(p.p * 100).toFixed(0)}%</div></div>`).join("")}</div>` + LLM.pbars([{ l: `pass@${p.k} (any)`, v: 1 - Math.pow(1 - p.p, p.k), color: col(2) }, { l: `pass^${p.k} (all)`, v: Math.pow(p.p, p.k), color: col(1) }], { max: 1, w: 300 }); }
      else {
        const prompt = `<div class="json" style="white-space:pre-wrap;font-size:11px">You are an impartial judge. Compare the two responses to the user's question using the rubric (accuracy, helpfulness, concision). Ignore response order and length.\n\n[Question] …\n[Response A] …\n[Response B] …\n\nExplain briefly, then output exactly: "A", "B" or "tie".</div>`;
        const grid = (key) => `<div style="display:flex;flex-wrap:wrap;gap:2px;max-width:420px">${S.items.slice(0, 200).map((x) => `<i title="${x[key]}" style="width:9px;height:9px;border-radius:2px;background:${x[key] === "A" ? col(0) : x[key] === "B" ? col(3) : "var(--border)"}"></i>`).join("")}</div>`;
        const right = st.v === "setup" ? prompt : st.v === "bias" ? `<div class="sub-cap">verdict in A-first order (blue = A, purple = B)</div>${grid("ab")}` : st.v === "swap" ? `<div class="sub-cap">final verdict after swap (grey = tie)</div>${grid(p.swap ? "final" : "ab")}` : st.v === "verb" ? LLM.pbars([{ l: "longer answer wins", v: S.longerWins, color: col(1) }, { l: "unbiased", v: 0.5, color: "var(--text-faint)" }], { max: 1, w: 240 }) : LLM.pbars([{ l: "agreement", v: S.agree, color: col(2) }, { l: "Cohen's κ", v: Math.max(0, S.kappa), text: fmt(S.kappa, 2), color: col(4) }, { l: "consistency", v: S.consistency, color: col(0) }], { max: 1, w: 240 });
        el.innerHTML = `<div class="g2"><div>${LLM.pbars([{ l: "first slot wins", v: S.firstWins }, { l: "swap consistency", v: S.consistency }, { l: "longer wins", v: S.longerWins }, { l: "human agreement", v: S.agree }], { max: 1, w: 120 })}</div><div>${right}</div></div>`;
      }
      lab.readout(`<div class="kv"><span>agreement</span><b>${(S ? S.agree : sim(p).agree) * 100 | 0}%</b><span>κ</span><b>${fmt((S || sim(p)).kappa, 2)}</b><span>pass^${p.k}</span><b>${(Math.pow(p.p, p.k) * 100).toFixed(0)}%</b></div>`);
    }
    lab.watch(["pos", "verb", "noise", "swap", "n", "p", "k"], () => rebuild("end"));
    lab.q('[data-b="resample"]').onclick = () => { seed++; rebuild(); };
    rebuild();
    return lab.destroy;
  }
  LLM.extras("llm-judge", {
    traits: { stage: "evaluation", year: "2023", level: 1, math: 2, prod: 3, trend: true },
    tex: [{ name: "Cohen's κ", tex: "\\kappa=\\frac{p_o-p_e}{1-p_e}" }, { name: "pass^k", tex: "\\text{pass}^k=\\mathbb E\\big[\\binom ck/\\binom nk\\big]\\approx p^k" }, { name: "Bradley-Terry", tex: "P(i\\succ j)=\\frac{1}{1+e^{-(\\beta_i-\\beta_j)}}" }],
    complexity: { train: "none (or fine-tuned judge models)", predict: "1 judge call per item (2 with swapping)", memory: "-", note: "Judge cost can exceed generation cost; small fine-tuned judges or rubric checklists cut it." },
    history: [{ year: "2023", text: "<b>Zheng et al.</b>: MT-Bench and Chatbot Arena; documents position, verbosity and self-enhancement bias. <b>G-Eval</b>, AlpacaEval." }, { year: "2024", text: "Length-controlled AlpacaEval 2.0; <b>τ-bench</b> introduces pass^k; Prometheus and other open judge models; reward-model benchmarks." }, { year: "2025-26", text: "Rubric-based grading and LLM judges are standard in eval platforms; agent trajectories graded by judges plus programmatic checks." }],
    libraries: [["DeepEval", "GEval(name='correctness', criteria=..., evaluation_params=[...])"], ["Inspect", "model_graded_qa(), model_graded_fact()"], ["LangSmith / Phoenix", "LLM-as-judge evaluators on traces"]],
    related: [{ id: "benchmarks", why: "statistics of evaluation" }, { id: "rag-evals", why: "faithfulness judges" }, { id: "rlhf", why: "reward models are learned judges" }, { id: "react-agent", why: "pass^k for agents" }],
  });
  MLApp.register({
    id: "llm-judge", name: "LLM-as-Judge, Biases & pass^k", category: "Evaluation", tagline: "grading open-ended outputs reliably", isNew: true,
    description: "Simulate an LLM judge with tunable position, verbosity and noise biases, run the swap test, measure agreement and Cohen's κ against human labels, and see why agents need pass^k (all k tries succeed) rather than pass@k.",
    info: {
      type: "Evaluation method - using a strong LLM to grade or compare outputs, calibrated against humans.", scenario: "Chat quality, summarisation, RAG faithfulness, agent trajectories: anything without an exact-match answer.", inputs: "Prompts, candidate responses, a rubric, a human-labelled calibration set.", output: "Preferences or scores with known reliability.",
      intuition: { definition: "Asking a capable model to grade is like hiring a fast, cheap but quirky reviewer. It likes the first essay it reads and long essays. Shuffle the order, give it a rubric, and check its grades against a human sample before trusting it.", steps: ["Write a rubric.", "Judge pairwise or pointwise.", "Swap orders to cancel position bias.", "Measure agreement / κ with humans.", "Report judge reliability with results."], applications: ["Model comparisons", "Regression tests", "Reward modelling", "Agent eval"] },
      math: [{ title: "κ", formula: "(p_o − p_e)/(1 − p_e)", note: "Chance-corrected agreement." }, { title: "pass^k", formula: "p^k", note: "0.9⁸ ≈ 0.43." }],
      pipeline: [{ label: "outputs" }, { label: "rubric + judge" }, { label: "swap" }, { label: "calibrate vs humans", accent: "green" }],
      assumptions: [{ name: "Judge is stronger than or comparable to the judged model", why: "Weak judges can't spot subtle errors.", check: "Calibration set." }],
      metrics: ["Agreement, κ", "Position consistency", "Length correlation"], typicalUses: ["Scalable eval"], diagnostics: ["Low consistency → stronger rubric, swapping, better judge."],
      advantages: ["Cheap, fast, scalable", "Handles open-ended tasks"], limitations: [{ name: "Systematic biases", note: "position, length, self-preference", fix: "swap, length control, different-family judge" }],
      pitfalls: [{ problem: "Using the same model as generator and judge", solution: "Use a different model family or human spot checks." }],
      workedExample: { setup: "200 pairs: judge and humans agree on 160; both say A on 50%/50%.", steps: ["p_o = 0.80.", "p_e = 0.5×0.5 + 0.5×0.5 = 0.5.", "κ = (0.8 − 0.5)/0.5 = 0.6."], result: "κ = 0.6 (substantial)" },
      quickRef: [{ name: "Order", formula: "swap both ways" }, { name: "Trust", formula: "κ vs humans" }, { name: "Agents", formula: "pass^k" }],
      code: `def judge(q, a, b):
    v1 = llm(JUDGE_PROMPT.format(q=q, A=a, B=b)).strip()
    v2 = llm(JUDGE_PROMPT.format(q=q, A=b, B=a)).strip()
    v2 = {"A": "B", "B": "A"}.get(v2, v2)
    return v1 if v1 == v2 else "tie"
from sklearn.metrics import cohen_kappa_score
print(cohen_kappa_score(human_labels, judge_labels))`,
      whyChain: [{ q: "Why is pass^k the right metric for production agents?", a: "Users run the agent many times. What matters is that it works every time, not that it can work once; reliability, not capability." }],
    },
    mount,
  });
})();
