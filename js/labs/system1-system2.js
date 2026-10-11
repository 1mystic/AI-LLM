(() => {
  const { ui, col, fmt, esc } = Lab;
  const DIFF = {
    easy: { name: "easy (lookup, chit-chat)", a0: 0.94, amax: 0.96, tau: 300 },
    medium: { name: "medium (multi-step, coding)", a0: 0.62, amax: 0.88, tau: 2500 },
    hard: { name: "hard (olympiad maths, long proofs)", a0: 0.12, amax: 0.7, tau: 12000 },
  };
  const BUDGETS = [0, 1024, 4096, 16384, 32768];
  const acc = (d, b) => d.amax - (d.amax - d.a0) * Math.exp(-b / d.tau);
  function evaluate(P, policy) {
    const mix = { easy: P.easy, medium: P.medium, hard: Math.max(0, 1 - P.easy - P.medium) };
    let A = 0, toks = 0;
    for (const k of Object.keys(DIFF)) {
      let b;
      if (policy === "fast") b = 0;
      else if (policy === "slow") b = P.maxBudget;
      else {
        // router predicts difficulty with some error, picks budget per class
        const pick = { easy: 0, medium: Math.min(4096, P.maxBudget), hard: P.maxBudget };
        const err = P.routerErr;
        const others = Object.keys(DIFF).filter((x) => x !== k);
        b = (1 - err) * pick[k] + (err / 2) * (pick[others[0]] + pick[others[1]]);
        const a = (1 - err) * acc(DIFF[k], pick[k]) + (err / 2) * (acc(DIFF[k], pick[others[0]]) + acc(DIFF[k], pick[others[1]]));
        A += mix[k] * a; toks += mix[k] * (b + 300); continue;
      }
      A += mix[k] * acc(DIFF[k], b); toks += mix[k] * (b + 300);
    }
    return { acc: A, toks, cost: (toks / 1e6) * P.price * 1000, latency: toks / P.tps };
  }
  function buildFrames(P) {
    const frames = [];
    const res = { fast: evaluate(P, "fast"), slow: evaluate(P, "slow"), adaptive: evaluate(P, "adaptive") };
    frames.push({ phase: "idea", major: true, title: "System 1 vs System 2: fast intuition or slow deliberation", text: "Kahneman's two systems map neatly onto LLMs. A 'System 1' answer is a single forward pass per output token with no visible deliberation: fast and cheap. A 'System 2' answer first generates a long hidden or visible reasoning trace (trained with RL) before answering: slower, costlier, much better on hard problems.", tex: "\\text{cost}\\propto\\text{tokens}=\\text{thinking}+\\text{answer}", st: { v: "curves" } });
    frames.push({ phase: "curves", major: true, title: "Accuracy vs thinking budget depends on difficulty", text: "Easy questions are already solved without thinking (extra tokens are wasted, sometimes harmful: 'over-thinking'). Hard questions keep improving with budget, roughly log-linearly. The curves are illustrative.", tex: "a(b)=a_{\\max}-(a_{\\max}-a_0)\\,e^{-b/\\tau_{\\text{difficulty}}}", st: { v: "curves" } });
    frames.push({ phase: "hybrid", major: true, title: "Hybrid models: one model, a thinking switch or effort dial", text: "Since 2025 many frontier models expose both modes: Claude 3.7 Sonnet onward (extended thinking with a token budget, later 'effort' levels), Qwen3 (thinking / non-thinking in one checkpoint), DeepSeek V3.1/V4 (non-think, think-high, think-max), GPT-5 (a router choosing a fast or a reasoning model). The caller, or a router, decides how much to think.", tex: "\\text{answer}=f_\\theta(x,\\ \\text{budget})", st: { v: "modes" } });
    ["fast", "slow", "adaptive"].forEach((pol) => frames.push({ phase: "policy", major: pol === "fast", title: `Policy “${pol === "fast" ? "always System 1" : pol === "slow" ? "always max thinking" : "adaptive router"}”: ${(res[pol].acc * 100).toFixed(1)}% accuracy, ${Math.round(res[pol].toks)} tokens/query`, text: pol === "fast" ? "Cheapest and fastest, but hard questions fail." : pol === "slow" ? "Best on hard questions, but easy ones pay for thousands of useless tokens: higher cost and latency for little gain." : `A difficulty classifier (error rate ${(P.routerErr * 100).toFixed(0)}%) assigns no thinking to easy, moderate to medium, maximum to hard. Most of the accuracy for a fraction of the cost.`, tex: pol === "adaptive" ? "b^*(x)=\\arg\\max_b\\ \\Pr[\\text{correct}\\mid x,b]-\\lambda\\,\\text{cost}(b)" : "", st: { v: "policy", pol, res } }));
    return { frames, res };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "s12", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "traffic mix", html: ui.range("easy", "easy share", 0, 1, 0.05, 0.6) + ui.range("medium", "medium share", 0, 1, 0.05, 0.3) + `<div class="note">hard = the rest</div>` },
        { title: "serving", html: ui.select("maxBudget", "max thinking budget", BUDGETS.slice(1).map((b) => [b, LLM.fmtNum(b) + " tokens"]), 16384) + ui.range("routerErr", "router error rate", 0, 0.5, 0.05, 0.1) + ui.range("price", "output price ($ / 1M tokens)", 1, 75, 1, 10) + ui.range("tps", "decode speed (tokens/s)", 20, 300, 10, 80) },
      ],
      phases: { idea: { label: "two systems", color: 0 }, curves: { label: "budget curves", color: 4 }, hybrid: { label: "hybrid models", color: 2 }, policy: { label: "routing policy", color: 3 } },
      panels: [{ id: "cmp", title: "policy comparison", html: `<div data-r="cmp"></div>`, wide: true }],
      onFrame: render,
    });
    let R = null;
    const P = () => { let e = lab.val("easy"), m = lab.val("medium"); if (e + m > 1) m = Math.max(0, 1 - e); return { easy: e, medium: m, maxBudget: +lab.val("maxBudget"), routerErr: lab.val("routerErr"), price: lab.val("price"), tps: lab.val("tps") }; };
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); cmp(); }
    function cmp() {
      const r = R.res;
      const rows = [["always System 1", r.fast], ["always max thinking", r.slow], ["adaptive router", r.adaptive]];
      lab.R("cmp").innerHTML = `<table class="mini-table"><tr><th>policy</th><th>accuracy</th><th>tokens / query</th><th>$ per 1k queries</th><th>latency / query</th></tr>${rows.map(([n, x]) => `<tr><td>${n}</td><td>${(x.acc * 100).toFixed(1)}%</td><td>${Math.round(x.toks)}</td><td>$${fmt(x.cost, 2)}</td><td>${fmt(x.latency, 1)} s</td></tr>`).join("")}</table><div class="note">Illustrative accuracy curves; prices and speeds are user-set. Thinking tokens are billed as output tokens by most APIs.</div>`;
    }
    function render(f) {
      const st = f.st, el = lab.R("st"), p = P();
      if (st.v === "idea" || st.v === "curves") {
        el.innerHTML = `<div class="g2" style="grid-template-columns:minmax(0,1.4fr) minmax(0,1fr)"><div data-r="plot"></div><div><div class="box"><h5>System 1</h5><div style="font-size:12px">instant answer · ~100s of tokens · good for recall, style, routine tasks</div></div><div class="box" style="margin-top:8px"><h5>System 2</h5><div style="font-size:12px">think first · 1k–64k reasoning tokens · maths, code, planning, analysis</div></div></div></div>`;
        const plt = Lab.xy(el.querySelector('[data-r="plot"]'), { w: 420, h: 250, xd: [0, 15.1], yd: [0, 1], xLabel: "log₂(thinking tokens + 1)", yLabel: "accuracy" });
        Object.values(DIFF).forEach((d, i) => plt.line("d" + i, d3.range(0, 15.1, 0.1).map((x) => [x, acc(d, 2 ** x - 1)]), { color: col([2, 3, 1][i]) }));
        plt.vline(Math.log2(p.maxBudget + 1));
        el.querySelector('[data-r="plot"]').insertAdjacentHTML("beforeend", `<div class="legend-inline">${Object.values(DIFF).map((d, i) => `<span><i style="background:${col([2, 3, 1][i])}"></i>${d.name}</span>`).join("")}</div>`);
      } else if (st.v === "modes") {
        el.innerHTML = `<table class="mini-table"><tr><th>model family</th><th>how the mode is chosen</th></tr><tr><td>Claude (3.7 Sonnet → 4.x → 5.x)</td><td>extended thinking with a token budget; newer models expose an effort setting (low → max)</td></tr><tr><td>Qwen3 / Qwen3.5</td><td>one checkpoint, thinking and non-thinking modes switchable per request</td></tr><tr><td>DeepSeek V3.1 → V4</td><td>hybrid: non-think, think-high, think-max (V4)</td></tr><tr><td>OpenAI GPT-5 family</td><td>a router picks a fast model or a reasoning model; reasoning effort parameter</td></tr><tr><td>Gemini 2.5+</td><td>thinking budget parameter</td></tr></table><div class="note" style="margin-top:8px">Hybrid models are trained with both short and long responses so a control token or system setting can select the behaviour.</div>`;
      } else {
        const r = st.res;
        el.innerHTML = `<div class="g3">${[["fast", "always System 1"], ["slow", "always max thinking"], ["adaptive", "adaptive router"]].map(([k, n]) => `<div class="box${k === st.pol ? " on" : ""}"><h5>${n}</h5><div class="big-num">${(r[k].acc * 100).toFixed(1)}%</div><div class="dimtxt" style="font-size:11.5px">${Math.round(r[k].toks)} tok · $${fmt(r[k].cost, 2)}/1k · ${fmt(r[k].latency, 1)} s</div></div>`).join("")}</div><div class="sub-cap" style="margin-top:12px">accuracy vs cost per 1k queries</div><div data-r="scatter"></div>`;
        const mx = Math.max(r.fast.cost, r.slow.cost, r.adaptive.cost) * 1.15;
        const plt = Lab.xy(el.querySelector('[data-r="scatter"]'), { w: 560, h: 170, xd: [0, mx], yd: [0, 1], xLabel: "$ / 1k queries", yLabel: "accuracy" });
        [["fast", 2], ["slow", 1], ["adaptive", 4]].forEach(([k, c]) => { plt.g.append("circle").attr("cx", plt.x(r[k].cost)).attr("cy", plt.y(r[k].acc)).attr("r", k === st.pol ? 8 : 5).attr("fill", col(c)); plt.g.append("text").attr("x", plt.x(r[k].cost) + 10).attr("y", plt.y(r[k].acc) + 4).attr("class", "lbl").text(k); });
      }
      lab.readout(`<div class="kv"><span>mix easy/med/hard</span><b>${p.easy.toFixed(2)} / ${p.medium.toFixed(2)} / ${Math.max(0, 1 - p.easy - p.medium).toFixed(2)}</b><span>max budget</span><b>${LLM.fmtNum(p.maxBudget)}</b><span>router error</span><b>${(p.routerErr * 100).toFixed(0)}%</b></div>`);
    }
    lab.watch(["easy", "medium", "maxBudget", "routerErr", "price", "tps"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("system1-system2", {
    traits: { stage: "inference", year: "2025", level: 2, math: 1, prod: 3, trend: true },
    tex: [
      { name: "Budgeted accuracy (illustrative)", tex: "a(b)=a_{\\max}-(a_{\\max}-a_0)e^{-b/\\tau}" },
      { name: "Adaptive budget", tex: "b^*(x)=\\arg\\max_b\\ \\mathbb E[\\text{correct}\\mid x,b]-\\lambda\\,c(b)" },
      { name: "Cost per query", tex: "\\$=p_{\\text{in}}\\,T_{\\text{in}}+p_{\\text{out}}\\,(T_{\\text{think}}+T_{\\text{answer}})" },
    ],
    complexity: { train: "RL on long traces", predict: "O(T_{\\text{think}}+T_{\\text{answer}})\\text{ decode steps}", memory: "KV cache grows with thinking tokens", note: "Thinking tokens are generated sequentially, so latency scales linearly with the budget; KV cache for long traces is a serving cost too." },
    history: [
      { year: "2011", text: "<b>Kahneman</b>, <i>Thinking, Fast and Slow</i>: System 1 / System 2." },
      { year: "2022", text: "Chain-of-thought prompting turns 'think step by step' into System-2-like behaviour." },
      { year: "2024", text: "<b>OpenAI o1</b> (Sep): RL-trained hidden reasoning; test-time compute scaling." },
      { year: "2025", text: "<b>DeepSeek-R1</b> (Jan) open reasoning; <b>Claude 3.7 Sonnet</b> (Feb) first hybrid fast/extended-thinking model; <b>Qwen3</b> (Apr) thinking/non-thinking modes; <b>GPT-5</b> (Aug) router between fast and thinking models; DeepSeek V3.1 hybrid." },
      { year: "2026", text: "Effort/thinking controls are standard (e.g. Claude effort levels, DeepSeek V4's non-think/think-high/think-max); research on adaptive and efficient reasoning ('reasoning economy') grows." },
    ],
    libraries: [["Anthropic API", "thinking={\"type\": \"enabled\", \"budget_tokens\": 8000} (and effort controls on newer models)"], ["Qwen3 chat template", "enable_thinking=True / False"], ["OpenAI API", "reasoning={\"effort\": \"low\" | \"medium\" | \"high\"}"]],
    related: [{ id: "grpo", why: "how System 2 is trained" }, { id: "serving", why: "latency and cost" }, { id: "prompting", why: "CoT prompting" }, { id: "context-engineering", why: "thinking tokens use context" }],
  });

  MLApp.register({
    id: "system1-system2",
    name: "System 1 vs System 2: Thinking Budgets",
    category: "Post-training & Alignment",
    tagline: "fast answers, slow reasoning, adaptive routing",
    isNew: true,
    description: "When should a model think? Compare instant (System 1) answers with long reasoning (System 2) across easy, medium and hard queries, see how hybrid models (Claude, Qwen3, DeepSeek V3.1/V4, GPT-5) expose thinking switches and effort dials, and design a routing policy that balances accuracy, cost and latency for your traffic mix.",
    info: {
      type: "Inference strategy - allocating test-time compute (reasoning tokens) per query, via hybrid models and routers.",
      scenario: "Production assistants and agents that mix trivial and hard requests; API cost control; latency-sensitive products.",
      inputs: "A query, a model with controllable thinking, a cost/latency budget.",
      output: "An answer produced with an appropriate amount of reasoning.",
      intuition: {
        definition: "Reasoning tokens buy accuracy on hard problems but cost money and time and add little on easy ones. Modern models can run in a fast mode or a deliberate mode; the engineering question is how to choose per request, by a user setting, a learned router, or the model deciding itself.",
        steps: ["Measure accuracy vs budget on your task mix.", "Classify or predict query difficulty.", "Map difficulty to a thinking budget (or effort level).", "Monitor accuracy, cost and latency; adjust thresholds.", "Prefer models trained to stop thinking early on easy inputs."],
        applications: ["Chat products with auto mode", "Agents choosing effort per step", "Batch jobs optimising cost", "Coding assistants (fast autocomplete vs deep refactors)"],
      },
      math: [
        { title: "Diminishing returns", formula: "accuracy ≈ a + b·log(budget)", note: "Typical for hard tasks up to a ceiling." },
        { title: "Expected cost", formula: "Σ_d share_d · (b_d + answer) · price", note: "Thinking tokens are output tokens." },
        { title: "Router value", formula: "accuracy(adaptive) − λ·cost(adaptive)", note: "Beats both extremes when the mix is varied." },
      ],
      pipeline: [{ label: "query" }, { label: "difficulty estimate" }, { label: "budget / effort" }, { label: "think" }, { label: "answer", accent: "green" }],
      decisionFunction: { text: "b*(x) = argmax_b P(correct | x, b) − λ·cost(b)", mechanism: "Spend tokens where the marginal accuracy per token is highest." },
      assumptions: [{ name: "Difficulty is predictable", why: "Routers misjudge some queries.", check: "Measure router error; fall back to more thinking on low confidence." }],
      regularization: [{ name: "Length penalties in RL", formula: "r − α·len", note: "Teach concise reasoning." }, { name: "Early exit / confidence stopping", formula: "stop when answer stable", note: "Saves tokens on easy items." }, { name: "Model routing", formula: "small model first, escalate", note: "Cascade of cheap → expensive models." }],
      hyperparameters: [{ name: "thinking budget", range: "0 - 64k tokens", increasing: "Accuracy on hard tasks, cost, latency.", strategy: "Set per task class." }, { name: "router threshold", range: "-", increasing: "-", strategy: "Tune on a labelled sample of real traffic." }],
      metrics: ["Accuracy per difficulty bucket", "Thinking tokens per query", "Cost per 1k queries", "p50/p95 latency"],
      typicalUses: ["Cost/latency-aware serving"],
      diagnostics: ["High cost, small gains → model over-thinks easy items; lower budget or add a router.", "Hard-task failures with low budget → raise the cap for that class."],
      advantages: ["Large cost savings at similar quality", "Lower latency for simple requests", "One model serves both modes"],
      limitations: [{ name: "Router mistakes", note: "hard queries answered too fast", fix: "confidence-based escalation." }, { name: "Over-thinking", note: "reasoning models can talk themselves out of right answers", fix: "budget caps, training for concision." }],
      pitfalls: [{ problem: "Comparing models at different thinking budgets", solution: "Report accuracy together with tokens or cost." }, { problem: "Forgetting thinking tokens count toward context", solution: "Budget the context window for them." }],
      workedExample: {
        setup: "60% easy, 30% medium, 10% hard; 16k max budget; illustrative curves.",
        steps: ["Always fast: ~300 tokens/query, low accuracy on hard items.", "Always max: ~16k tokens/query, best accuracy, ~50× the tokens.", "Adaptive: 0 / 4k / 16k by class: a few thousand tokens per query on average, close to max accuracy."],
        result: "Adaptive gets most of the accuracy at a fraction of the cost",
      },
      quickRef: [{ name: "Cost", formula: "∝ think + answer tokens" }, { name: "Policy", formula: "budget by difficulty" }],
      code: `# Route by predicted difficulty; thinking/effort parameter names differ by
# provider and model generation, so check the current API docs.
def ask(client, q, difficulty):
    budget = {"easy": 0, "medium": 4000, "hard": 16000}[difficulty]
    kw = {"thinking": {"type": "enabled", "budget_tokens": budget}} if budget else {}
    return client.messages.create(model=MODEL, max_tokens=budget + 2000,
                                  messages=[{"role": "user", "content": q}], **kw)`,
      whyChain: [
        { q: "Why not always think hard?", a: "Easy queries gain nothing from extra tokens, but you pay for them in money, latency and context; some models even get worse by over-thinking." },
        { q: "Why are hybrid models useful?", a: "One deployment serves both modes, routing is a parameter change rather than a model switch, and knowledge is shared between fast and slow behaviour." },
      ],
    },
    mount,
  });
})();
