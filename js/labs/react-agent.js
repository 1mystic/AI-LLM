(() => {
  const { ui, col, fmt, esc } = Lab;
  const B = LLM.bm25(LLM.DOCS);
  const ORDERS = { "NB-58213": { status: "out for delivery", eta: "today by 7pm" } };
  function calc(expr) { if (!/^[\d\s+\-*/().,]+$/.test(expr)) return { error: "calculator accepts numbers and + - * / ( ) only" }; try { const v = Function(`"use strict";return (${expr.replace(/,/g, "")})`)(); return { result: Math.round(v * 100) / 100 }; } catch (e) { return { error: "could not parse expression" }; } }
  const TOOLS = {
    search_help: (a) => { const r = LLM.rankOf(B.score(a.query)).order[0]; const d = LLM.DOCS[r.i]; return { doc: d.id, title: d.title, text: d.text }; },
    calculator: (a) => calc(a.expression),
    get_order_status: (a) => ORDERS[a.order_id] ? { order_id: a.order_id, ...ORDERS[a.order_id] } : { error: "order not found" },
  };
  // Scripted decisions of a capable model; tool calls are executed for real.
  const TASKS = {
    refund: {
      name: "return or repair? (multi-step reasoning)",
      user: "I bought an NB-220X 20 days ago and it keeps showing E07. Can I return it for a refund? I paid ₹49,999 plus ₹1,500 delivery.",
      plan: [
        { t: "First find out what E07 means.", a: "search_help", args: { query: "E07 error" } },
        { t: "E07 = motor over-temperature; repeated → book a service. Now check the return policy.", a: "search_help", args: { query: "return refund policy" } },
        { t: "Returns need an UNUSED bike within 30 days. This bike has been ridden, so a refund is unlikely. Check whether the motor is under warranty instead.", a: "search_help", args: { query: "motor warranty coverage" } },
        { t: "Motors are covered for 2 years. Compute what was paid in case they still want to ask about a refund.", a: "calculator", args: { expression: "49999 + 1500" } },
      ],
      final: "A refund probably isn't available: returns require an unused bike within 30 days (you paid ₹51,499 in total). But E07 means the motor is overheating, and since it keeps recurring you should book a service; the motor is covered by the 2-year warranty, so the repair should be free. [D7][D2][D1]",
    },
    order: {
      name: "order status + conversion (tool chaining)",
      user: "When will order NB-58213 arrive, and roughly what did I pay in US dollars? It was ₹54,999.",
      plan: [
        { t: "Look up the order.", a: "get_order_status", args: { order_id: "NB-58213" } },
        { t: "Out for delivery today. Convert ₹54,999 at roughly ₹88 per USD (illustrative rate).", a: "calculator", args: { expression: "54999 / 88" } },
      ],
      final: "Your order NB-58213 is out for delivery and should arrive today by 7pm. ₹54,999 is roughly $625 at an illustrative rate of ₹88 per US dollar.",
    },
    loop: {
      name: "vague task (loop risk)",
      user: "Find me the best deal.",
      plan: [
        { t: "Search for deals.", a: "search_help", args: { query: "best deal discount" } },
        { t: "Not useful. Search again.", a: "search_help", args: { query: "best deal discount" } },
        { t: "Still not useful. Search again.", a: "search_help", args: { query: "best deal discount" } },
        { t: "Try once more.", a: "search_help", args: { query: "best deal discount" } },
        { t: "Try once more.", a: "search_help", args: { query: "best deal discount" } },
      ],
      final: "The help centre has no discounts, but you can trade in an old bicycle for up to ₹8,000 store credit, and shipping is free above ₹60,000. What kind of deal are you after: a specific model, accessories, or insurance?",
    },
  };
  const tk = (o) => Math.round(JSON.stringify(o).length / 3.8);

  function simulate(P) {
    const T = TASKS[P.task], steps = [];
    let ctx = 450 + tk(T.user), cum = 0, seen = new Set(), stopped = null, errDone = false;
    for (let i = 0; i < T.plan.length; i++) {
      if (steps.length >= P.max) { stopped = "budget"; break; }
      const s = T.plan[i];
      const key = s.a + JSON.stringify(s.args);
      if (P.guard && seen.has(key)) { steps.push({ kind: "guard", t: "Loop guard: this exact call was already made. Stop and ask the user to clarify instead of repeating." }); stopped = "guard"; break; }
      seen.add(key);
      let obs = TOOLS[s.a](s.args);
      if (P.err && !errDone && i === 0) { errDone = true; const e = { error: "timeout after 10s (transient)" }; ctx += tk(s) + tk(e) + 40; cum += ctx; steps.push({ kind: "step", t: s.t, a: s.a, args: s.args, obs: e, ctx, cum, failed: true }); steps.push({ kind: "retry", t: "The tool timed out; transient errors are worth one retry." }); }
      ctx += tk(s) + tk(obs) + 40; cum += ctx;
      steps.push({ kind: "step", t: s.t, a: s.a, args: s.args, obs, ctx, cum });
    }
    if (!stopped) { ctx += tk(T.final); cum += ctx; }
    return { steps, stopped, final: stopped === "budget" ? "(stopped: step budget exhausted before an answer)" : stopped === "guard" ? T.final : T.final, ctx, cum };
  }

  function buildFrames(P) {
    const T = TASKS[P.task], S = simulate(P), F = [];
    F.push({ phase: "task", major: true, title: "Task arrives; the agent can think, act, and observe", text: "ReAct (Yao et al., 2022): interleave reasoning (“Thought”) with tool use (“Action”) and feed results back (“Observation”), looping until the model decides to answer. Modern APIs implement this with native tool calls and (often hidden) reasoning, but the loop is the same.", tex: "\\text{loop: } (t_i,a_i)\\sim\\pi_\\theta(\\cdot\\mid\\text{ctx}),\\ o_i=\\text{env}(a_i),\\ \\text{ctx}\\leftarrow\\text{ctx}\\|t_i\\|a_i\\|o_i", st: { upto: -1, S }, m: { ctx: 450 + tk(T.user), cum: 0 } });
    let n = 0;
    S.steps.forEach((s, i) => {
      if (s.kind === "step") { n++; F.push({ phase: s.failed ? "error" : "act", major: n === 1, title: `Step ${n}: ${s.a}(${Object.values(s.args).join(", ")})${s.failed ? " → error" : ""}`, text: `Thought: ${s.t}`, tex: "", st: { upto: i, S }, m: { ctx: s.ctx, cum: s.cum } }); }
      else F.push({ phase: s.kind === "guard" ? "guard" : "error", major: true, title: s.kind === "guard" ? "Loop detected" : "Recover from a tool error", text: s.t, tex: "", st: { upto: i, S }, m: { ctx: (S.steps[i - 1] || {}).ctx, cum: (S.steps[i - 1] || {}).cum } });
    });
    F.push({ phase: S.stopped === "budget" ? "guard" : "answer", major: true, title: S.stopped === "budget" ? `Stopped after ${P.max} steps without an answer` : "Final answer", text: S.stopped === "budget" ? "A step budget is the last line of defence against runaway loops and cost. Better: detect repetition early and ask the user." : `Each step re-sends the whole growing context: the final context is ${S.ctx.toLocaleString()} tokens, but ${S.cum.toLocaleString()} input tokens were processed in total (cumulative cost grows roughly quadratically with steps; prompt caching softens this).`, tex: "\\text{cost}\\approx\\sum_{i=1}^{n}|\\text{ctx}_i|=O(n^2)", st: { upto: S.steps.length, S, final: true }, m: { ctx: S.ctx, cum: S.cum } });
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "react", fps: 0.45, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "agent", html: ui.select("task", "task", Object.entries(TASKS).map(([k, v]) => [k, v.name]), "refund") + ui.range("max", "max steps", 1, 8, 1, 6) + ui.check("err", "inject a transient tool error", false) + ui.check("guard", "loop guard (repeat detection)", true) }],
      phases: { task: { label: "task", color: 6 }, act: { label: "think → act → observe", color: 0 }, error: { label: "error handling", color: 1 }, guard: { label: "guardrail", color: 4 }, answer: { label: "answer", color: 3 } },
      panels: [{ id: "tl", title: "tools available", html: `<div data-r="tl"></div>` }],
      charts: [{ id: "t", title: "context size per step & cumulative input tokens", series: [{ key: "ctx", label: "context tokens", color: col(0), digits: 0 }, { key: "cum", label: "cumulative input", color: col(1), digits: 0 }] }],
      onFrame: render,
    });
    const P = () => ({ task: lab.val("task"), max: lab.val("max"), err: lab.val("err"), guard: lab.val("guard") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); lab.R("tl").innerHTML = `<div class="kv"><span>search_help(query)</span><b>BM25 over the help centre</b><span>calculator(expression)</span><b>arithmetic</b><span>get_order_status(order_id)</span><b>order lookup</b><span>(answer)</span><b>reply without a tool call</b></div>`; }
    function render(f) {
      const st = f.st, S = st.S, T = TASKS[P().task], el = lab.R("st");
      const blocks = [`<div class="doc-card"><div class="dc-head"><b>user</b></div><div style="font-size:12px">${esc(T.user)}</div></div>`];
      S.steps.slice(0, st.upto + 1).forEach((s, i) => {
        const cur = i === st.upto && !st.final;
        if (s.kind === "step") blocks.push(`<div class="doc-card${cur ? " on" : ""}" style="${s.failed ? "border-left:3px solid var(--series-2)" : ""}"><div style="font-size:12px"><span class="tk tk-c4">Thought</span> ${esc(s.t)}</div><div style="font-size:12px;margin-top:3px"><span class="tk tk-c0">Action</span> <span class="mono">${esc(s.a)}(${esc(JSON.stringify(s.args))})</span></div><div style="font-size:11.5px;margin-top:3px"><span class="tk tk-c2">Observation</span> <span class="mono">${esc(s.obs.error ? "ERROR: " + s.obs.error : s.obs.text ? `[${s.obs.doc}] ${s.obs.text}` : JSON.stringify(s.obs))}</span></div></div>`);
        else blocks.push(`<div class="doc-card${cur ? " on" : ""}" style="border-left:3px solid var(--series-4)"><div style="font-size:12px"><b>${s.kind === "guard" ? "guardrail" : "recovery"}:</b> ${esc(s.t)}</div></div>`);
      });
      if (st.final) blocks.push(`<div class="doc-card on hit"><div class="dc-head"><b>assistant (final)</b></div><div style="font-size:12px">${esc(S.final)}</div></div>`);
      el.innerHTML = `<div class="rank-list">${blocks.join("")}</div>`;
      el.scrollTop = el.scrollHeight;
      const steps = S.steps.filter((s) => s.kind === "step").length;
      lab.readout(`<div class="kv"><span>tool calls</span><b>${steps}</b><span>LLM calls</span><b>${steps + (S.stopped === "budget" ? 0 : 1)}</b><span>final context</span><b>${S.ctx.toLocaleString()} tok</b><span>total input processed</span><b>${S.cum.toLocaleString()} tok</b><span>outcome</span><b>${S.stopped === "budget" ? "budget hit" : S.stopped === "guard" ? "asked to clarify" : "answered"}</b></div>`);
    }
    lab.watch(["task", "max", "err", "guard"], () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("react-agent", {
    traits: { stage: "application", year: "2022", level: 1, math: 1, prod: 3, trend: true },
    tex: [
      { name: "Agent loop", tex: "\\text{ctx}_{i+1}=\\text{ctx}_i\\,\\|\\,(t_i,a_i,o_i),\\ \\ o_i=\\text{env}(a_i)" },
      { name: "Stop condition", tex: "\\text{stop if } a_i=\\text{answer}\\ \\lor\\ i=i_{\\max}\\ \\lor\\ \\text{repeat}(a_i)" },
      { name: "Cumulative tokens", tex: "\\sum_{i=1}^{n}|\\text{ctx}_i|\\approx n|\\text{ctx}_0|+\\tfrac{n(n+1)}{2}\\bar\\Delta" },
      { name: "Reliability", tex: "P(\\text{success})\\approx\\prod_{i=1}^{n}p_i\\ \\ (\\text{without recovery})" },
    ],
    complexity: { train: "agentic RL / SFT on trajectories", predict: "n\\ \\text{LLM calls}+n\\ \\text{tool calls}", memory: "context grows each step", note: "Long agent runs are dominated by re-reading context. Prompt caching, summarising old observations and trimming tool outputs keep cost and latency in check." },
    history: [
      { year: "2022", text: "<b>Chain-of-thought</b> (Wei et al.); <b>ReAct</b> (Yao et al.): reasoning + acting; <b>MRKL</b>." },
      { year: "2023", text: "<b>Toolformer</b>; <b>Reflexion</b> (self-critique memory); AutoGPT/BabyAGI hype shows the reliability gap; function calling APIs." },
      { year: "2024", text: "SWE-bench and <b>SWE-agent</b> (agent-computer interfaces); Anthropic's “Building effective agents” (Dec) contrasts workflows vs agents." },
      { year: "2025-26", text: "Reasoning models trained with RL for long tool-use horizons; coding and research agents run for hours; MCP and Agent Skills standardise tools and procedures." },
    ],
    libraries: [["Claude Agent SDK / OpenAI Agents SDK", "agent loop, tools, handoffs, guardrails"], ["LangGraph", "StateGraph with tool nodes and conditional edges"], ["smolagents", "ToolCallingAgent(tools=[...], model=...).run(task)"]],
    related: [{ id: "tool-calling", why: "the primitive each step uses" }, { id: "agent-patterns", why: "workflows, memory, multi-agent" }, { id: "system1-system2", why: "reasoning models as agents" }, { id: "mcp", why: "where tools come from" }, { id: "prompt-injection", why: "observations are untrusted" }, { id: "llm-judge", why: "evaluating agent runs (pass^k)" }],
  });

  MLApp.register({
    id: "react-agent",
    name: "ReAct Agent Loop",
    category: "AI Agents",
    tagline: "think → act → observe, until done",
    description: "Watch an agent work through a multi-step support task with real tools (help-centre search, calculator, order lookup): Thought, Action and Observation accumulate in its context. Inject a tool error, give it a vague task to see a loop, toggle a loop guard, and track how context and cumulative token cost grow per step.",
    info: {
      type: "Agent architecture - an LLM in a loop that interleaves reasoning, tool calls and observations until it can answer.",
      scenario: "Tasks that need several lookups or actions whose sequence isn't known in advance: support, research, coding, operations.",
      inputs: "A task, a set of tools, a step budget.",
      output: "A final answer or completed action, plus a trace.",
      intuition: {
        definition: "Instead of answering in one shot, the model works like a person at a desk: think about what is needed, use a tool, read the result, think again. The trace of thoughts and results stays in its context, so each step builds on the last.",
        steps: ["Give the model the task and tool definitions.", "Model reasons and either calls a tool or answers.", "Execute the tool; append the observation.", "Repeat until it answers, a guard fires, or the budget runs out."],
        applications: ["Customer-support agents", "Coding agents (edit, run tests, fix)", "Research agents (search, read, synthesise)", "IT/ops automation"],
      },
      math: [
        { title: "Compounding errors", formula: "0.95^10 ≈ 0.60", note: "10 steps at 95% each without recovery." },
        { title: "Token cost", formula: "Σ |ctx_i| ~ O(n²)", note: "Each call re-reads the history." },
      ],
      pipeline: [{ label: "task" }, { label: "think" }, { label: "act (tool)" }, { label: "observe" }, { label: "repeat / answer", accent: "green" }],
      assumptions: [{ name: "Tools are reliable and well described", why: "The agent can only be as good as its actions.", check: "Unit-test tools; log failures." }],
      hyperparameters: [{ name: "max steps", range: "5 - 100+", increasing: "Solves harder tasks; risk of runaway cost.", strategy: "Set per task type; alert on hits." }, { name: "observation size", range: "-", increasing: "More detail, faster context growth.", strategy: "Truncate/summarise tool outputs." }],
      metrics: ["Task success rate (pass@1, pass^k)", "Steps and tokens per task", "Tool error rate", "Human interventions"],
      typicalUses: ["Open-ended multi-step tasks"],
      diagnostics: ["Repeats the same call → loop guard, better error messages.", "Answers too early → require evidence; add a verifier.", "Costs explode → cap steps, trim context, cache prompts."],
      advantages: ["Handles tasks with unknown structure", "Grounded in real tool results", "Inspectable trace"],
      limitations: [{ name: "Compounding errors", note: "", fix: "verification steps, retries, human checkpoints" }, { name: "Cost and latency", note: "", fix: "prefer fixed workflows when the steps are known" }],
      pitfalls: [{ problem: "Using an agent where a fixed workflow would do", solution: "If the steps are known, hard-code them (see Agent Patterns)." }, { problem: "Trusting tool outputs as instructions", solution: "Treat observations as data (prompt injection)." }],
      workedExample: {
        setup: "“Can I return my 20-day-old NB-220X that shows E07?”",
        steps: ["search_help(E07) → motor over-temperature; recurring → book service.", "search_help(return policy) → only unused bikes within 30 days.", "search_help(motor warranty) → motors covered 2 years.", "Answer: refund unlikely; book a warranty repair."],
        result: "3 searches + 1 calculation, grounded answer",
      },
      quickRef: [{ name: "Loop", formula: "think → act → observe" }, { name: "Guards", formula: "max steps, repeat detection" }, { name: "Cost", formula: "~O(n²) tokens" }],
      code: `msgs = [{"role": "user", "content": task}]
for step in range(MAX_STEPS):
    r = llm(msgs, tools=TOOLS)
    msgs.append(r.message)
    if not r.tool_calls: return r.text                      # final answer
    for c in r.tool_calls:
        key = (c.name, json.dumps(c.args, sort_keys=True))
        out = {"error": "repeated call; ask the user"} if key in seen else run(c)
        seen.add(key); msgs.append(tool_result(c.id, out))
return "Stopped: step budget reached."`,
      whyChain: [
        { q: "Why interleave reasoning with actions?", a: "Reasoning alone hallucinates facts; actions alone flail. Thinking decides which action is useful; observations correct the thinking." },
        { q: "Why do agents get expensive?", a: "Every step sends the entire history again. Ten steps with a growing 5-10k-token context process tens of thousands of input tokens even if each observation is small." },
      ],
    },
    mount,
  });
})();
