(() => {
  const { ui, col, fmt, esc } = Lab;
  const SEG = [
    { k: "sys", label: "system prompt", c: "var(--series-5)" },
    { k: "tools", label: "tool definitions", c: "var(--series-7)" },
    { k: "docs", label: "retrieved docs", c: "var(--series-1)" },
    { k: "hist", label: "conversation", c: "var(--series-3)" },
    { k: "res", label: "tool results", c: "var(--series-4)" },
    { k: "sum", label: "summary", c: "var(--series-6)" },
    { k: "out", label: "reserved output", c: "var(--text-faint)" },
  ];
  function simulate(P, strat) {
    const R = LLM.rng(P.seed);
    let hist = 0, res = [], sum = 0, compactions = 0, cleared = 0;
    const rows = [];
    const toolsTok = strat === "jit" ? 600 : P.tools * 450; // just-in-time: load tool details on demand (skills / tool search)
    const docsTok = strat === "jit" ? 3000 : 12000;
    for (let t = 1; t <= P.turns; t++) {
      hist += 350 + R.int(300);
      res.push(2500 + R.int(5000));
      if (strat === "clear") { while (res.length > 3) { cleared += res.shift(); } }
      let used = 3000 + toolsTok + docsTok + hist + res.reduce((a, b) => a + b, 0) + sum + P.reserve;
      if ((strat === "compact" || strat === "clear") && used > P.window * 0.8) {
        sum = Math.min(4000, 1500 + (hist + res.reduce((a, b) => a + b, 0)) * 0.05); hist = 1500; res = []; compactions++;
        used = 3000 + toolsTok + docsTok + hist + sum + P.reserve;
      }
      let dropped = 0;
      if (strat === "truncate" && used > P.window) { dropped = used - P.window; let d = dropped; while (d > 0 && res.length) { const x = res.shift(); d -= x; } if (d > 0) hist = Math.max(0, hist - d); used = Math.min(used, P.window); }
      rows.push({ t, segs: { sys: 3000, tools: toolsTok, docs: docsTok, hist, res: res.reduce((a, b) => a + b, 0), sum, out: P.reserve }, used, over: used > P.window, compactions, cleared, dropped });
    }
    return rows;
  }
  function buildFrames(P) {
    const frames = [];
    const strats = { none: simulate(P, "none"), truncate: simulate(P, "truncate"), compact: simulate(P, "compact"), clear: simulate(P, "clear"), jit: simulate(P, "jit") };
    const base = { strats };
    frames.push({ phase: "anatomy", major: true, title: "What's in the context window of an agent", text: "Context engineering (a 2025 term popularised alongside agents) is deciding what goes into the model's limited window at each step: instructions, tool definitions, retrieved knowledge, conversation history, tool outputs, and room for the answer. Every token costs money and attention.", tex: "\\text{context}=\\text{system}+\\text{tools}+\\text{knowledge}+\\text{history}+\\text{results}+\\text{output}\\le W", st: { ...base, v: "bar", strat: "none", t: 0 } });
    const none = strats.none;
    const hit = none.findIndex((r) => r.over);
    for (let t = 0; t < P.turns; t += Math.max(1, Math.round(P.turns / 8))) frames.push({ phase: "grow", major: t === 0, title: `No management, turn ${t + 1}: ${LLM.fmtNum(none[t].used)} / ${LLM.fmtNum(P.window)} tokens`, text: hit >= 0 && t >= hit ? "Over the limit: the request fails or the provider truncates. Long before that, quality degrades ('context rot'): more distracting tokens, cost and latency per call keep rising." : "Each agent turn appends the model's message and bulky tool results (file contents, search pages, logs). Tool results are usually the biggest and stalest part.", tex: "\\text{tokens}_t=\\text{tokens}_{t-1}+\\text{msg}_t+\\text{result}_t", st: { ...base, v: "bar", strat: "none", t } });
    const notes = {
      truncate: ["Strategy: drop the oldest content", "Simple, but the model forgets early decisions and facts; an agent may repeat work or lose the original goal."],
      compact: ["Strategy: compaction (summarise and restart)", "When the window is ~80% full, summarise the conversation so far (decisions, open tasks, key facts) and continue from the summary. Claude Code and other agent harnesses do this automatically."],
      clear: ["Strategy: clear old tool results + compaction", "Old tool outputs are rarely needed verbatim. Replacing them with a stub ('result cleared, re-run if needed') keeps the window small, so compaction is needed far less often."],
      jit: ["Strategy: just-in-time loading", "Don't preload everything. Keep lightweight references (file paths, tool names, skill descriptions) and load full content only when needed: agentic retrieval, tool search, and Agent Skills' progressive disclosure."],
    };
    ["truncate", "compact", "clear", "jit"].forEach((s) => { const r = strats[s]; frames.push({ phase: "strategy", major: s === "truncate", title: `${notes[s][0]}: turn ${P.turns} at ${LLM.fmtNum(r[r.length - 1].used)} tokens`, text: notes[s][1], tex: s === "compact" ? "\\text{if used}>0.8W:\\ \\text{history}\\leftarrow\\operatorname{summarise}(\\text{history})" : s === "clear" ? "\\text{result}_{t-k}\\leftarrow\\text{stub}" : s === "jit" ? "\\text{load}(x)\\ \\text{only when needed}" : "\\text{drop oldest}", st: { ...base, v: "bar", strat: s, t: P.turns - 1 } }); });
    frames.push({ phase: "position", major: true, title: "Position matters: lost in the middle", text: "Liu et al. (2023) found that models retrieve facts placed at the start or end of a long context more reliably than facts in the middle (a U-shaped curve, illustrative here). Newer models are much better at long-context retrieval, but placing key instructions and questions near the end and important documents near the top is still good practice.", tex: "\\text{accuracy}(\\text{position})\\ \\text{is U-shaped}", st: { ...base, v: "lost" } });
    frames.push({ phase: "cache", major: true, title: "Order for caching: stable first, volatile last", text: "Prompt caching reuses the KV cache of an identical prefix (cheaper, faster). Put the system prompt, tool definitions and long documents first and keep them byte-identical across calls; append the changing conversation at the end. Reordering or editing early content invalidates the cache.", tex: "\\text{cost}=c_{\\text{cached}}\\,T_{\\text{prefix}}+c_{\\text{input}}\\,T_{\\text{new}}", st: { ...base, v: "cache" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "ctx", fps: 0.8, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "agent session", html: ui.range("turns", "turns", 5, 60, 5, 30) + ui.range("tools", "tools loaded", 5, 80, 5, 30) + ui.range("seed", "seed", 1, 20, 1, 2) },
        { title: "window", html: ui.select("window", "context window", [[128000, "128k"], [200000, "200k"], [1000000, "1M"]], 200000) + ui.range("reserve", "reserved for output", 2000, 64000, 2000, 16000) },
        { title: "caching", html: ui.range("cacheDiscount", "cached input price (fraction)", 0.05, 1, 0.05, 0.1) },
      ],
      phases: { anatomy: { label: "anatomy", color: 0 }, grow: { label: "growth", color: 1 }, strategy: { label: "strategies", color: 2 }, position: { label: "position", color: 4 }, cache: { label: "caching", color: 3 } },
      charts: [{ id: "u", title: "tokens in context per turn (custom)", custom: true }],
      onFrame: render,
    });
    let R = null, plt = null;
    const P = () => ({ turns: lab.val("turns"), tools: lab.val("tools"), seed: lab.val("seed"), window: +lab.val("window"), reserve: lab.val("reserve") });
    function chart() {
      const el = lab.charts.u.el; el.innerHTML = "";
      const p = P();
      plt = Lab.xy(el, { w: 360, h: 150, xd: [1, p.turns], yd: [0, Math.max(p.window * 1.1, ...R.strats.none.map((r) => r.used))], xLabel: "turn", yLabel: "tokens" });
      [["none", 1], ["truncate", 5], ["compact", 2], ["clear", 3], ["jit", 4]].forEach(([s, c]) => plt.line(s, R.strats[s].map((r) => [r.t, r.used]), { color: col(c), width: 1.8 }));
      plt.line("lim", [[1, p.window], [p.turns, p.window]], { color: "var(--series-2)", dash: "4 3", width: 1 });
      el.closest(".lab-card").querySelector(".chart-legend").innerHTML = [["none", 1], ["truncate", 5], ["compact", 2], ["clear", 3], ["jit", 4]].map(([s, c]) => `<span class="legend-item"><span class="swatch" style="background:${col(c)}"></span>${s}</span>`).join("");
    }
    function rebuild(at = "start") { R = { strats: buildFrames(P())[0].st.strats }; lab.load(buildFrames(P()), { at, play: at === "start" }); chart(); }
    function render(f) {
      const st = f.st, el = lab.R("st"), p = P();
      if (st.v === "bar") {
        const r = st.strats[st.strat][st.t];
        el.innerHTML = `<div class="sub-cap">strategy: <b>${st.strat}</b> · turn ${r.t}${r.compactions ? ` · compactions so far: ${r.compactions}` : ""}${r.cleared ? ` · tool-result tokens cleared: ${LLM.fmtNum(r.cleared)}` : ""}</div>` + LLM.stack(SEG.filter((s) => r.segs[s.k] > 0).map((s) => ({ label: s.label, value: r.segs[s.k], color: s.c })), p.window) + `<div class="g3" style="margin-top:12px">${["none", "compact", "jit"].map((s) => { const rr = st.strats[s][st.t]; return `<div class="box${s === st.strat ? " on" : ""}"><h5>${s}</h5><div class="mono">${LLM.fmtNum(rr.used)} tok</div><div class="dimtxt" style="font-size:11px">${rr.over ? "over limit" : ((rr.used / p.window) * 100).toFixed(0) + "% of window"}</div></div>`; }).join("")}</div>`;
        if (plt) plt.vline(st.t + 1);
      } else if (st.v === "lost") {
        el.innerHTML = `<div class="sub-cap">retrieval accuracy vs position of the relevant document among 20 (illustrative U-shape after Liu et al. 2023)</div><div data-r="u"></div>`;
        const u = Lab.xy(el.querySelector('[data-r="u"]'), { w: 640, h: 220, xd: [1, 20], yd: [0.4, 1], xLabel: "position of relevant document", yLabel: "accuracy" });
        const curve = d3.range(1, 20.01, 0.25).map((x) => [x, 0.56 + 0.3 * Math.pow((x - 10.5) / 9.5, 2) + (x < 2 ? 0.05 : 0)]);
        u.line("u", curve, { color: col(1) });
        u.line("new", d3.range(1, 20.01, 0.25).map((x) => [x, 0.9 + 0.04 * Math.pow((x - 10.5) / 9.5, 2)]), { color: col(2), dash: "5 3" });
        el.insertAdjacentHTML("beforeend", `<div class="legend-inline"><span><i style="background:${col(1)}"></i>2023-era model (U-shaped)</span><span><i style="background:${col(2)}"></i>stronger long-context model (flatter, illustrative)</span></div>`);
      } else {
        const cached = 3000 + p.tools * 450 + 12000, fresh = 3000;
        const disc = lab.val("cacheDiscount");
        el.innerHTML = `<div class="sub-cap">prompt layout for caching</div>${LLM.stack([{ label: "system prompt (stable)", value: 3000, color: "var(--series-5)" }, { label: "tool definitions (stable)", value: p.tools * 450, color: "var(--series-7)" }, { label: "documents (stable)", value: 12000, color: "var(--series-1)" }, { label: "new turn (changes)", value: fresh, color: "var(--series-3)" }], cached + fresh)}<div class="g2" style="margin-top:12px"><div class="box"><h5>input cost per call, no cache</h5><div class="big-num">${LLM.fmtNum(cached + fresh)} units</div></div><div class="box good"><h5>with prefix cache hit</h5><div class="big-num">${LLM.fmtNum(cached * disc + fresh)} units</div><div class="dimtxt" style="font-size:11px">${(((cached + fresh) / (cached * disc + fresh))).toFixed(1)}× cheaper input; faster time-to-first-token</div></div></div>`;
      }
      lab.readout(`<div class="kv"><span>window</span><b>${LLM.fmtNum(p.window)}</b><span>tool definitions</span><b>${LLM.fmtNum(p.tools * 450)} tok</b><span>final (none)</span><b>${LLM.fmtNum(R.strats.none[p.turns - 1].used)}</b><span>final (clear + compact)</span><b>${LLM.fmtNum(R.strats.clear[p.turns - 1].used)}</b></div><div class="note">Token sizes are illustrative (tool schema ≈ 450 tokens, tool result 2.5–7.5k).</div>`);
    }
    lab.watch(["turns", "tools", "seed", "window", "reserve", "cacheDiscount"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("context-engineering", {
    traits: { stage: "application", year: "2025", level: 2, math: 1, prod: 3, trend: true },
    tex: [
      { name: "Budget", tex: "T_{\\text{sys}}+T_{\\text{tools}}+T_{\\text{docs}}+T_{\\text{hist}}+T_{\\text{results}}+T_{\\text{out}}\\le W" },
      { name: "Compaction trigger", tex: "\\text{used}>\\rho W\\Rightarrow\\text{summarise}" },
      { name: "Cached cost", tex: "\\$=p_{\\text{cache}}T_{\\text{prefix}}+p_{\\text{in}}T_{\\text{suffix}}+p_{\\text{out}}T_{\\text{out}}" },
    ],
    complexity: { train: "none", predict: "attention O(T^2) prefill, O(T) per decode token", memory: "KV cache ∝ T", note: "Every token in context costs prefill compute, KV memory and decode bandwidth on every call, so smaller, higher-signal contexts are faster and cheaper as well as more accurate." },
    history: [
      { year: "2023", text: "<b>Liu et al.</b>: 'Lost in the Middle'; MemGPT treats the context like virtual memory." },
      { year: "2024", text: "Prompt caching launched by major APIs; 1M-token context windows (Gemini 1.5)." },
      { year: "2025", text: "'Context engineering' becomes the common name for the discipline (mid-2025); Anthropic publishes guidance on effective context engineering for agents, introduces Agent Skills (Oct) with progressive disclosure; agent harnesses add automatic compaction and tool-result clearing." },
      { year: "2026", text: "Context management APIs, memory tools and skills are standard parts of agent platforms; MCP's 2026-07-28 spec adds deterministic tool ordering partly to improve prompt-cache hit rates." },
    ],
    libraries: [["Anthropic API", "prompt caching (cache_control), context management / memory tool"], ["LangGraph / agent frameworks", "message trimming and summarisation nodes"], ["Agent Skills", "SKILL.md with name + description loaded first; body on demand"]],
    related: [{ id: "kv-cache", why: "caching mechanics" }, { id: "cag", why: "preload knowledge into context" }, { id: "agent-patterns", why: "memory and sub-agents" }, { id: "rag-pipeline", why: "retrieval as context selection" }],
  });

  MLApp.register({
    id: "context-engineering",
    name: "Context Engineering & Window Management",
    category: "Prompting & Context",
    tagline: "the smallest set of high-signal tokens",
    isNew: true,
    description: "Watch an agent's context fill with system prompt, tool definitions, documents, history and bulky tool results until it overflows, then compare strategies: truncation, compaction, clearing old tool results, and just-in-time loading (skills and tool search). Finish with lost-in-the-middle placement and cache-friendly prompt ordering.",
    info: {
      type: "Application discipline - curating what enters the model's context window at every step of an LLM application or agent.",
      scenario: "Long-running agents (coding, research, operations), multi-turn assistants, RAG systems, anything approaching context or cost limits.",
      inputs: "All candidate information: instructions, tools, documents, history, tool outputs.",
      output: "A compact, well-ordered context for each model call.",
      intuition: {
        definition: "A model can only reason over what is in its window, and every extra token dilutes attention, slows the call and costs money. Context engineering is choosing the smallest set of high-signal tokens for each step: load what is needed when it is needed, summarise what is done, drop what is stale, and order things so caches hit.",
        steps: ["Budget the window (including output and thinking).", "Keep stable content first for caching.", "Load tools/docs just in time instead of all up front.", "Clear stale tool outputs; compact history near the limit.", "Offload work to sub-agents that return short summaries; persist notes to memory files."],
        applications: ["Coding agents (Claude Code, Codex, Cursor)", "Research agents", "Customer-support bots with long histories", "Multi-tool MCP setups"],
      },
      math: [
        { title: "Budget", formula: "Σ segments ≤ W", note: "Reserve output and reasoning tokens." },
        { title: "Compaction", formula: "history → summary at ρW", note: "ρ ≈ 0.7–0.9." },
        { title: "Cache economics", formula: "cached prefix billed at a fraction", note: "Order stable → volatile." },
      ],
      pipeline: [{ label: "candidates" }, { label: "select (JIT)" }, { label: "compress" }, { label: "order" }, { label: "model call", accent: "green" }],
      decisionFunction: { text: "include(x) if value(x | task) > cost(x)", mechanism: "Treat context as a scarce resource with a cost per token and a relevance benefit." },
      assumptions: [{ name: "Summaries keep what matters", why: "Bad compaction loses decisions.", check: "Keep decisions, open questions and file references in summaries." }],
      regularization: [{ name: "Sub-agents", formula: "fresh context per subtask, return a summary", note: "Isolates bulky exploration." }, { name: "Structured notes / memory", formula: "write NOTES.md, todo lists", note: "Persist state outside the window." }, { name: "Progressive disclosure", formula: "names → descriptions → full content", note: "Agent Skills, tool search." }],
      hyperparameters: [{ name: "compaction threshold", range: "60% - 90%", increasing: "Fewer compactions, more context rot.", strategy: "~80%." }, { name: "tool-result retention", range: "last 1 - 10", increasing: "More detail, more tokens.", strategy: "Keep recent, stub old." }],
      metrics: ["Task success over long sessions", "Tokens per step, cost per task", "Cache hit rate", "Compactions per task"],
      typicalUses: ["Agents", "Long chats"],
      diagnostics: ["Agent repeats finished work → summaries missing state.", "Cost rising each turn → stale tool outputs; clear them.", "Low cache hit rate → something early in the prompt changes each call (timestamps, tool order)."],
      advantages: ["Higher accuracy on long tasks", "Lower cost and latency", "Fewer context-limit failures"],
      limitations: [{ name: "Information loss", note: "summaries and clearing can drop needed details", fix: "re-fetchable references, memory files." }, { name: "Engineering effort", note: "", fix: "harness support (automatic compaction, skills)." }],
      pitfalls: [{ problem: "Loading 90 tools into every call", solution: "Tool search or skills; dozens of schemas can cost tens of thousands of tokens." }, { problem: "Putting a timestamp at the top of the system prompt", solution: "Breaks prefix caching; move volatile data to the end." }],
      workedExample: {
        setup: "200k window; system 3k + 30 tools × 450 = 13.5k + docs 12k; each turn adds ~0.5k message + ~5k tool output.",
        steps: ["Fixed overhead ≈ 28.5k + 16k reserved output.", "≈ 5.5k growth per turn → full after ~28 turns.", "Clearing all but the last 3 tool results caps growth at ~15k + messages.", "Just-in-time tools (≈ 0.6k) and docs (≈ 3k) cut fixed overhead from 28.5k to ≈ 6.6k."],
        result: "Hundreds of turns fit instead of ~28",
      },
      quickRef: [{ name: "Order", formula: "stable → volatile" }, { name: "Compact at", formula: "≈ 80% of W" }, { name: "Load", formula: "just in time" }],
      code: `# simple compaction loop
def maybe_compact(messages, limit, count_tokens, summarise):
    if count_tokens(messages) > 0.8 * limit:
        summary = summarise(messages[:-4])           # keep the last few turns verbatim
        messages = [{"role": "user", "content": "Summary of progress so far:\\n" + summary}] + messages[-4:]
    return messages`,
      whyChain: [
        { q: "If windows are 1M tokens, why manage context at all?", a: "Accuracy degrades with distracting content, cost and latency scale with tokens on every call, and agents can generate millions of tokens of tool output. A big window is capacity, not a strategy." },
        { q: "Why are tool results the first thing to clear?", a: "They are large, mostly consumed immediately, and re-fetchable; the decision made from them is what matters, and it lives in the model's following message." },
      ],
    },
    mount,
  });
})();
