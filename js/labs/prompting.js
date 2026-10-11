(() => {
  const { ui, col, fmt, esc } = Lab;
  const Q = "A shop had 23 apples. It sold 9, then received 3 boxes of 12 apples. How many apples does it have now?";
  const PATHS = [
    { ans: 50, text: "Start 23. Sold 9 → 14. Received 3 × 12 = 36 → 14 + 36 = 50.", ok: true },
    { ans: 17, text: "Start 23. Sold 9 → 14. Received 3 → 17.", ok: false },
    { ans: 26, text: "23 − 9 = 14, plus a box of 12 → 26.", ok: false },
    { ans: 59, text: "23 apples plus 3 × 12 = 36 → 59.", ok: false },
    { ans: 50, text: "3 boxes × 12 = 36 new apples. 23 − 9 = 14 left. 14 + 36 = 50.", ok: true },
    { ans: 52, text: "23 − 9 = 14, 14 + 36 = 52.", ok: false },
  ];
  // answer distributions per technique (illustrative, typical of a mid-size model)
  const TECH = {
    zero: { name: "zero-shot, answer only", dist: { 50: 0.34, 17: 0.25, 26: 0.12, 59: 0.21, 52: 0.08 } },
    few: { name: "few-shot (3 examples)", dist: { 50: 0.45, 17: 0.18, 26: 0.1, 59: 0.17, 52: 0.1 } },
    cot: { name: "zero-shot CoT (“think step by step”)", dist: { 50: 0.58, 17: 0.12, 26: 0.08, 59: 0.12, 52: 0.1 } },
    fewcot: { name: "few-shot CoT", dist: { 50: 0.68, 17: 0.09, 26: 0.06, 59: 0.09, 52: 0.08 } },
  };
  function majAcc(dist, k) {
    // Monte Carlo majority-vote accuracy (ties broken randomly)
    const R = LLM.rng(7 + k), keys = Object.keys(dist), ps = keys.map((a) => dist[a]);
    let ok = 0; const N = 2000;
    for (let n = 0; n < N; n++) {
      const cnt = {}; for (let i = 0; i < k; i++) { let u = R.next(), j = 0; for (; j < ps.length - 1; j++) { u -= ps[j]; if (u <= 0) break; } cnt[keys[j]] = (cnt[keys[j]] || 0) + 1; }
      const mx = Math.max(...Object.values(cnt)); const top = Object.keys(cnt).filter((a) => cnt[a] === mx);
      if (top[Math.floor(R.next() * top.length)] === "50") ok++;
    }
    return ok / N;
  }
  function buildFrames(P) {
    const T = TECH[P.tech];
    const R = LLM.rng(P.seed);
    const frames = [];
    const prompt = (tech) => {
      const parts = [{ role: "system", text: "You are a careful maths assistant. Put the final answer after 'Answer:'." }];
      if (tech === "few" || tech === "fewcot") parts.push({ role: "user", text: "Example: Tom had 5 pens, gave away 2, bought 2 packs of 4. How many?" }, { role: "assistant", text: tech === "fewcot" ? "5 − 2 = 3. 2 × 4 = 8. 3 + 8 = 11. Answer: 11" : "Answer: 11" });
      parts.push({ role: "user", text: Q + (tech === "cot" ? " Let's think step by step." : "") });
      return parts;
    };
    frames.push({ phase: "prompt", major: true, title: `Prompt: ${T.name}`, text: P.tech === "zero" ? "Just ask. The model must produce the answer in its first few tokens, with no room to work." : P.tech === "few" ? "Show worked examples of the format (in-context learning). The model infers the task and output format from them." : P.tech === "cot" ? "Kojima et al. (2022): appending “Let's think step by step” makes models write intermediate steps, which raises accuracy on multi-step problems." : "Wei et al. (2022): examples that include the reasoning teach the model to reason before answering.", tex: "p(\\text{answer}\\mid\\text{instructions},\\,\\text{examples},\\,\\text{question})", st: { v: "prompt", prompt: prompt(P.tech) } });
    const keys = Object.keys(T.dist), ps = keys.map((a) => T.dist[a]);
    const samples = [];
    for (let i = 0; i < P.k; i++) {
      let u = R.next(), j = 0; for (; j < ps.length - 1; j++) { u -= ps[j]; if (u <= 0) break; }
      const ans = +keys[j]; const cands = PATHS.filter((p) => p.ans === ans); samples.push(cands[R.int(cands.length)] || { ans, text: "…", ok: ans === 50 });
      frames.push({ phase: "sample", major: i === 0, title: `Sample ${i + 1} of ${P.k}: answer ${ans} ${ans === 50 ? "✓" : "✗"}`, text: i === 0 ? `Sampling at temperature > 0 gives different reasoning paths. With ${T.name}, about ${(T.dist[50] * 100).toFixed(0)}% of single samples are correct (illustrative).` : "Different paths make different mistakes, but correct paths tend to agree on the same answer.", tex: "y^{(i)}\\sim p_\\theta(\\cdot\\mid x),\\ T>0", st: { v: "samples", samples: samples.slice() } });
    }
    const cnt = {}; samples.forEach((s) => (cnt[s.ans] = (cnt[s.ans] || 0) + 1));
    const winner = +Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a])[0];
    frames.push({ phase: "vote", major: true, title: `Self-consistency: majority vote → ${winner} ${winner === 50 ? "✓" : "✗"}`, text: `Wang et al. (2022): sample many reasoning paths and take the most common final answer. Accuracy rises with k when the correct answer is the single most likely one: here ${(majAcc(T.dist, 1) * 100).toFixed(0)}% at k = 1 → ${(majAcc(T.dist, P.k) * 100).toFixed(0)}% at k = ${P.k}.`, tex: "\\hat a=\\arg\\max_a\\sum_{i=1}^k\\mathbb 1[a^{(i)}=a]", st: { v: "vote", samples, cnt } });
    frames.push({ phase: "vote", title: "Prompting in the reasoning-model era", text: "Models trained with RL to reason (o-series, R1, Claude with extended thinking, Qwen3 thinking) already think step by step, so 'think step by step' adds little and over-specified reasoning instructions can hurt. Clear goals, context, constraints, examples of the desired output and an explicit output format still matter a lot.", tex: "", st: { v: "tips" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "prompt", fps: 1, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "technique", html: ui.select("tech", "prompting", Object.entries(TECH).map(([k, v]) => [k, v.name]), "cot") + ui.range("k", "samples k (self-consistency)", 1, 15, 2, 7) + ui.range("seed", "seed", 1, 40, 1, 3) },
      ],
      phases: { prompt: { label: "prompt", color: 0 }, sample: { label: "sampling", color: 4 }, vote: { label: "self-consistency", color: 2 } },
      panels: [{ id: "curve", title: "accuracy vs number of votes", sub: "illustrative answer distributions per technique", html: `<div data-r="curve"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ tech: lab.val("tech"), k: lab.val("k"), seed: lab.val("seed") });
    function curve() {
      const el = lab.R("curve"); el.innerHTML = "";
      const plt = Lab.xy(el, { w: 700, h: 170, xd: [1, 15], yd: [0, 1], xLabel: "votes k", yLabel: "accuracy" });
      Object.entries(TECH).forEach(([k, t], i) => plt.line(k, [1, 3, 5, 7, 9, 11, 13, 15].map((n) => [n, majAcc(t.dist, n)]), { color: col(i), width: k === lab.val("tech") ? 2.8 : 1.4 }));
      plt.vline(lab.val("k"));
      el.insertAdjacentHTML("beforeend", `<div class="legend-inline">${Object.values(TECH).map((t, i) => `<span><i style="background:${col(i)}"></i>${t.name}</span>`).join("")}</div>`);
    }
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); curve(); }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.v === "prompt") el.innerHTML = LLM.chat(st.prompt) + `<div class="note" style="margin-top:6px">~${st.prompt.reduce((s, m) => s + Math.ceil(m.text.length / 4), 0)} tokens</div>`;
      else if (st.v === "samples" || st.v === "vote") {
        el.innerHTML = `<div class="sub-cap">question: ${esc(Q)}</div><div class="rank-list">${st.samples.map((s, i) => `<div class="doc-card ${s.ans === 50 ? "hit" : "miss"}"><div class="dc-head"><b>path ${i + 1}</b><span class="dc-score">Answer: ${s.ans}</span></div>${esc(s.text)}</div>`).join("")}</div>` + (st.cnt ? `<div class="sub-cap" style="margin-top:10px">votes</div>` + LLM.pbars(Object.keys(st.cnt).sort((a, b) => st.cnt[b] - st.cnt[a]).map((a) => ({ l: "answer " + a, v: st.cnt[a] / st.samples.length, text: st.cnt[a] + " votes", on: a === "50" })), { w: 200 }) : "");
      } else el.innerHTML = `<div class="g2"><div class="box good"><h5>still works</h5><ul class="info-list" style="font-size:12px"><li>state the goal, audience and success criteria</li><li>give the relevant context (documents, data) — clearly delimited (e.g. XML tags)</li><li>show 1–3 examples of the desired output</li><li>specify the output format (or use structured outputs)</li><li>ask for sources/quotes when grounding matters</li></ul></div><div class="box"><h5>less needed with reasoning models</h5><ul class="info-list" style="font-size:12px"><li>“think step by step” (they already do)</li><li>long hand-written reasoning templates</li><li>role-play tricks (“you are a genius…”)</li><li>repeated emphasis in capitals</li></ul></div></div>`;
      const p = P();
      lab.readout(`<div class="kv"><span>single-sample accuracy</span><b>${(TECH[p.tech].dist[50] * 100).toFixed(0)}%</b><span>majority@${p.k}</span><b>${(majAcc(TECH[p.tech].dist, p.k) * 100).toFixed(0)}%</b><span>cost multiplier</span><b>${p.k}×</b></div>`);
    }
    lab.watch(["tech", "k", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("prompting", {
    traits: { stage: "application", year: "2020", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "In-context learning", tex: "p_\\theta(y\\mid x_1,y_1,\\dots,x_k,y_k,x)" },
      { name: "Chain of thought", tex: "p(a\\mid x)=\\sum_r p(a\\mid r,x)\\,p(r\\mid x)" },
      { name: "Self-consistency", tex: "\\hat a=\\arg\\max_a\\sum_i\\mathbb 1[a_i=a],\\ (r_i,a_i)\\sim p(\\cdot\\mid x)" },
    ],
    complexity: { train: "none", predict: "k × (prompt + reasoning tokens)", memory: "prompt length", note: "Prompting is free to iterate on, but few-shot examples and reasoning tokens cost context and money on every call." },
    history: [
      { year: "2020", text: "<b>Brown et al.</b>: GPT-3, 'Language Models are Few-Shot Learners' (in-context learning)." },
      { year: "2022", text: "<b>Wei et al.</b>: chain-of-thought prompting; <b>Kojima et al.</b>: 'Let's think step by step'; <b>Wang et al.</b>: self-consistency." },
      { year: "2023", text: "<b>Yao et al.</b>: Tree of Thoughts; ReAct (reasoning + acting); prompt-engineering guides from model providers." },
      { year: "2024-26", text: "Reasoning models internalise CoT; focus shifts to context engineering, structured outputs and agent instructions." },
    ],
    libraries: [["DSPy", "dspy.ChainOfThought('question -> answer')", "programmatic prompt optimisation"], ["Anthropic / OpenAI prompt guides", "docs.claude.com prompt engineering"], ["promptfoo", "eval-driven prompt iteration"]],
    related: [{ id: "structured-output", why: "reliable formats" }, { id: "context-engineering", why: "what goes into the window" }, { id: "grpo", why: "how models learned to reason" }, { id: "system1-system2", why: "when reasoning is worth it" }],
  });

  MLApp.register({
    id: "prompting",
    name: "Prompting: Few-shot, CoT & Self-Consistency",
    category: "Prompting & Context",
    tagline: "examples, step-by-step, many votes",
    description: "Build zero-shot, few-shot, chain-of-thought and few-shot CoT prompts for a multi-step word problem, sample several reasoning paths, and combine them by majority vote (self-consistency). A curve shows how accuracy grows with the number of votes for each technique, and a final frame covers what still matters with today's reasoning models.",
    info: {
      type: "Application technique - steering a model's behaviour through its input, with no training.",
      scenario: "The first thing to try for any task; prototyping; production prompts for assistants, extraction, classification and agents.",
      inputs: "Instructions, optional examples, context, the question.",
      output: "The model's response (possibly several samples combined).",
      intuition: {
        definition: "A language model continues text. A well-built prompt makes the desired answer the most natural continuation: it states the task, shows examples, gives room to reason, and fixes the output format. Sampling several reasoning paths and voting averages away individual mistakes.",
        steps: ["Write clear instructions and constraints.", "Add relevant context, clearly delimited.", "Add a few input→output examples.", "Let the model reason before answering (or use a reasoning model).", "Optionally sample k times and vote."],
        applications: ["Classification and extraction", "Maths and logic", "Code generation", "Agent system prompts"],
      },
      math: [
        { title: "Few-shot", formula: "condition on (x₁, y₁) … (x_k, y_k)", note: "The model infers the mapping in context." },
        { title: "CoT", formula: "generate r, then a", note: "Intermediate tokens give more compute and a scratchpad." },
        { title: "Self-consistency", formula: "mode of a over k samples", note: "Marginalises over reasoning paths." },
      ],
      pipeline: [{ label: "instructions" }, { label: "examples" }, { label: "question" }, { label: "reason" }, { label: "answer / vote", accent: "green" }],
      decisionFunction: { text: "â = argmax_a #{i : a_i = a}", mechanism: "Agreement across independent paths is a confidence signal." },
      assumptions: [{ name: "Correct answer is the plurality", why: "Voting fails if a wrong answer is systematically more likely.", check: "Inspect answer distributions on a dev set." }],
      regularization: [{ name: "Tree of Thoughts", formula: "search over partial reasoning", note: "Explore and backtrack." }, { name: "Least-to-most", formula: "decompose into sub-questions", note: "For compositional tasks." }, { name: "Universal self-consistency", formula: "LLM picks the most consistent free-form answer", note: "Voting without exact-match answers." }],
      hyperparameters: [{ name: "number of examples", range: "0 - 10", increasing: "Better format adherence, more tokens.", strategy: "1–3 diverse examples." }, { name: "k samples", range: "1 - 40", increasing: "Accuracy, cost.", strategy: "5–10 is a good trade-off." }, { name: "temperature", range: "0.5 - 1.0 for voting", increasing: "More diverse paths.", strategy: "≈ 0.7." }],
      metrics: ["Task accuracy on a dev set", "Format compliance", "Cost per query"],
      typicalUses: ["All LLM applications"],
      diagnostics: ["Model ignores format → add an example and an explicit format spec, or structured outputs.", "Accuracy unstable across runs → lower temperature or vote."],
      advantages: ["No training", "Fast iteration", "Composable"],
      limitations: [{ name: "Brittle", note: "small wording changes matter", fix: "evaluate prompts systematically." }, { name: "Cost", note: "examples and samples add tokens", fix: "prompt caching, fewer samples." }],
      pitfalls: [{ problem: "Tuning prompts without an eval set", solution: "Build a small labelled set first." }, { problem: "Examples that leak the test answer pattern", solution: "Use diverse, representative examples." }],
      workedExample: {
        setup: "Single-sample accuracy 0.6; wrong answers spread over 4 options (0.1 each).",
        steps: ["k = 1: 60%.", "k = 5: the correct answer needs a plurality; probability ≈ 85–90% when wrong answers split their votes.", "If one wrong answer had 0.35 probability, voting would gain much less.", "Voting pays when errors are diverse."],
        result: "≈ 60% → high-80s% with 5 votes",
      },
      quickRef: [{ name: "Zero-shot CoT", formula: "“think step by step”" }, { name: "Self-consistency", formula: "sample k, vote" }],
      code: `answers = []
for _ in range(7):
    r = client.messages.create(model=MODEL, max_tokens=800, temperature=0.8,
        messages=[{"role": "user", "content": question + "\\nThink step by step, then end with 'Answer: <number>'."}])
    answers.append(r.content[0].text.rsplit("Answer:", 1)[-1].strip())
final = max(set(answers), key=answers.count)`,
      whyChain: [
        { q: "Why does chain-of-thought help?", a: "Each generated token is another forward pass of computation, and written intermediate results act as working memory; multi-step problems become a sequence of easy steps." },
        { q: "Why does voting help?", a: "Mistakes on different paths tend to scatter across different wrong answers, while correct paths converge on one answer, so the plurality is more often right than any single sample." },
      ],
    },
    mount,
  });
})();
