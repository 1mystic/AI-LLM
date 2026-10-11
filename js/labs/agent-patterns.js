(() => {
  const { ui, col, fmt, esc } = Lab;
  // Each pattern: diagram (nodes/edges), what it is for, and how success / cost are computed.
  const PAT = {
    chain: { name: "prompt chaining", kind: "workflow", c: 0, desc: "Fixed sequence of LLM calls, each consuming the previous output, with programmatic checks (“gates”) in between. E.g. outline → check outline → draft → translate.", when: "the task splits cleanly into known steps", nodes: [["in", "input", 30, 90], ["a", "LLM: outline", 150, 90], ["g", "gate (code check)", 290, 90, "gate"], ["b", "LLM: draft", 430, 90], ["c", "LLM: polish", 560, 90], ["out", "output", 680, 90]], edges: [["in", "a"], ["a", "g"], ["g", "b"], ["b", "c"], ["c", "out"]] },
    route: { name: "routing", kind: "workflow", c: 4, desc: "Classify the input, then send it to a specialised prompt, tool set or model (refund questions → policy prompt; easy questions → small model).", when: "inputs fall into distinct categories with different best handling", nodes: [["in", "input", 30, 100], ["r", "LLM router", 170, 100], ["a", "refunds prompt", 360, 30], ["b", "tech-support prompt", 360, 100], ["s", "small model (FAQ)", 360, 170], ["out", "output", 600, 100]], edges: [["in", "r"], ["r", "a"], ["r", "b"], ["r", "s"], ["a", "out"], ["b", "out"], ["s", "out"]] },
    parallel: { name: "parallelisation (sectioning / voting)", kind: "workflow", c: 3, desc: "Run independent subtasks at once (sectioning), or the same task several times and aggregate (voting) for higher confidence, e.g. three reviewers flagging a vulnerability.", when: "subtasks are independent, or you need confidence via agreement", nodes: [["in", "input", 30, 100], ["a", "LLM #1", 220, 30], ["b", "LLM #2", 220, 100], ["c", "LLM #3", 220, 170], ["agg", "aggregate / vote (code)", 430, 100, "gate"], ["out", "output", 620, 100]], edges: [["in", "a"], ["in", "b"], ["in", "c"], ["a", "agg"], ["b", "agg"], ["c", "agg"], ["agg", "out"]] },
    orch: { name: "orchestrator-workers", kind: "workflow", c: 2, desc: "A central LLM breaks the task into subtasks it decides at run time, delegates them to workers (each with a fresh, focused context), and synthesises results. Common in coding and research agents.", when: "subtasks can't be predicted in advance", nodes: [["in", "task", 30, 100], ["o", "orchestrator LLM", 180, 100], ["w1", "worker: search A", 380, 30], ["w2", "worker: search B", 380, 100], ["w3", "worker: code", 380, 170], ["s", "synthesise", 560, 100], ["out", "result", 680, 100]], edges: [["in", "o"], ["o", "w1"], ["o", "w2"], ["o", "w3"], ["w1", "s"], ["w2", "s"], ["w3", "s"], ["s", "out"]] },
    evalopt: { name: "evaluator-optimizer", kind: "workflow", c: 5, desc: "One LLM generates, another evaluates against criteria and returns feedback; loop until it passes or the budget ends. Works when evaluation is easier than generation (tests, rubrics).", when: "clear evaluation criteria exist and iteration measurably helps", nodes: [["in", "input", 30, 100], ["g", "generator LLM", 200, 100], ["e", "evaluator LLM / tests", 420, 100, "gate"], ["out", "accept", 620, 100]], edges: [["in", "g"], ["g", "e"], ["e", "out"], ["e", "g", "feedback", -60]] },
    agent: { name: "autonomous agent", kind: "agent", c: 1, desc: "The LLM directs its own process: plans, chooses tools, observes, and decides when it's done (see the ReAct lab). Maximum flexibility; needs guardrails, budgets and good tools.", when: "open-ended problems where steps can't be hard-coded", nodes: [["h", "human", 30, 100], ["l", "LLM (plans, decides)", 230, 100], ["env", "environment / tools", 470, 100], ["stop", "done?", 650, 100, "gate"]], edges: [["h", "l"], ["l", "env", "action"], ["env", "l", "observation", 60], ["l", "stop"]] },
    multi: { name: "multi-agent (subagents)", kind: "agent", c: 4, desc: "A lead agent spawns subagents, each exploring part of the problem in its own context window and returning a condensed result. Context isolation lets the system cover more ground, at a multiple of the token cost.", when: "broad, parallelisable research or very large tasks", nodes: [["u", "user", 30, 100], ["lead", "lead agent", 190, 100], ["s1", "subagent (own context)", 400, 30], ["s2", "subagent (own context)", 400, 100], ["s3", "subagent (own context)", 400, 170], ["mem", "shared notes / files", 620, 100, "store"]], edges: [["u", "lead"], ["lead", "s1"], ["lead", "s2"], ["lead", "s3"], ["s1", "mem"], ["s2", "mem"], ["s3", "mem"], ["mem", "lead", "", 80]] },
    memory: { name: "memory", kind: "agent", c: 6, desc: "Working memory is the context window. Beyond it: summaries of earlier turns (short-term), a searchable store of facts and past episodes (long-term), and reusable instructions/skills (procedural). The agent reads and writes them with tools.", when: "long-running or repeated work where history matters", nodes: [["l", "LLM context (working memory)", 230, 100], ["s", "running summary", 40, 30, "store"], ["v", "long-term store (vector DB / files)", 470, 30, "store"], ["k", "skills / procedures", 470, 170, "store"], ["e", "episodes log", 40, 170, "store"]], edges: [["s", "l"], ["l", "v", "write/search"], ["v", "l", "", 40], ["k", "l", "load on demand"], ["l", "e"]] },
    cua: { name: "computer use", kind: "agent", c: 0, desc: "The model sees screenshots and emits mouse/keyboard actions (click x,y; type; scroll) in a loop, operating GUIs that have no API. Slow and error-prone compared with APIs, but universal.", when: "the only interface is a GUI", nodes: [["l", "VLM agent", 200, 100], ["sc", "screenshot", 420, 30], ["act", "click / type / scroll", 420, 170], ["os", "desktop / browser", 620, 100]], edges: [["os", "sc"], ["sc", "l", "observe"], ["l", "act", "act"], ["act", "os"]] },
  };
  function binom(k, j) { let r = 1; for (let i = 1; i <= j; i++) r = (r * (k - j + i)) / i; return r; }
  function metrics(key, P) {
    const p = P.p, n = P.n, v = P.v, r = P.r;
    const stepOK = 1 - (1 - p) * (1 - v * (1 - Math.pow(1 - p, r))); // detect a failure with prob v, then up to r retries
    switch (key) {
      case "chain": return { succ: Math.pow(stepOK, n), calls: n * (1 + (1 - p) * v * r * 0.5), note: `${n} steps; each step ${fmt(stepOK * 100, 1)}% after gated retries` };
      case "route": { const acc = 0.95; return { succ: acc * p + (1 - acc) * p * 0.6, calls: 2, note: "router accuracy 95%; misrouted inputs succeed less often" }; }
      case "parallel": { const k = P.k; let s = 0; for (let j = Math.floor(k / 2) + 1; j <= k; j++) s += binom(k, j) * Math.pow(p, j) * Math.pow(1 - p, k - j); if (k % 2 === 0) s += 0.5 * binom(k, k / 2) * Math.pow(p, k / 2) * Math.pow(1 - p, k / 2); return { succ: s, calls: k, note: `majority of ${k} independent samples (errors assumed independent: optimistic)` }; }
      case "orch": return { succ: p * Math.pow(stepOK, Math.max(1, n - 1)), calls: 2 + n, note: `plan (p) × ${Math.max(1, n - 1)} workers` };
      case "evalopt": { const m = P.r + 1; const s = 1 - Math.pow(1 - p * v, m); return { succ: Math.max(p, s), calls: 2 * m, note: `up to ${m} generate→evaluate rounds; evaluator catches ${Math.round(v * 100)}% of failures` }; }
      case "agent": return { succ: Math.pow(stepOK, n), calls: n + 1, note: "like a chain, but the agent picks steps itself (and can recover)" };
      case "multi": return { succ: 1 - Math.pow(1 - Math.pow(stepOK, n), 2), calls: (n + 1) * 4, note: "3 subagents + lead; broader coverage, ~4× tokens" };
      case "memory": return { succ: Math.pow(stepOK, n), calls: n + 2, note: "memory doesn't raise per-step accuracy; it prevents forgetting across long runs" };
      case "cua": { const pg = p * 0.85; return { succ: Math.pow(1 - (1 - pg) * (1 - v * (1 - Math.pow(1 - pg, r))), n), calls: n * 2, note: "GUI actions are less reliable than API calls (assumed 15% worse per step)" }; }
    }
  }
  function buildFrames(P) {
    const K = P.pat, D = PAT[K], m = metrics(K, P), F = [];
    F.push({ phase: D.kind, major: true, title: `${D.name} (${D.kind === "workflow" ? "workflow: code decides the path" : "agentic: the model decides the path"})`, text: D.desc, tex: "", st: { hl: [] } });
    D.edges.forEach((e, i) => F.push({ phase: "flow", major: i === 0, title: `${PAT[K].nodes.find((n) => n[0] === e[0])[1]} → ${PAT[K].nodes.find((n) => n[0] === e[1])[1]}${e[2] ? ` (${e[2]})` : ""}`, text: i === 0 ? `Use when: ${D.when}.` : "", tex: "", st: { hl: D.edges.slice(0, i + 1).map((x) => x.join(">")) } }));
    F.push({ phase: "math", major: true, title: `Estimated success ${(m.succ * 100).toFixed(0)}% with ≈ ${fmt(m.calls, 1)} LLM calls`, text: `${m.note}. Per-step success p = ${P.p}, steps n = ${P.n}. The general lesson: reliability compounds multiplicatively, so add structure (gates, verification, voting) where errors are likely, and prefer the simplest pattern that works.`, tex: K === "parallel" ? "P=\\sum_{j>k/2}\\binom kj p^j(1-p)^{k-j}" : K === "evalopt" ? "P=1-(1-p\\,v)^{m}" : "P\\approx\\prod_{i=1}^{n}p_i'", st: { hl: D.edges.map((x) => x.join(">")) } });
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "pat", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage"><div data-r="dg"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "pattern", html: ui.select("pat", "pattern", Object.entries(PAT).map(([k, v]) => [k, `${v.kind === "workflow" ? "⟶" : "⟳"} ${v.name}`]), "orch") },
        { title: "reliability model", html: ui.range("p", "per-step success p", 0.5, 0.99, 0.01, 0.9) + ui.range("n", "steps n", 1, 20, 1, 5) + ui.range("v", "failure detection v", 0, 1, 0.05, 0.6) + ui.range("r", "retries r", 0, 4, 1, 1) + ui.range("k", "parallel samples k", 1, 9, 1, 3) },
      ],
      phases: { workflow: { label: "workflow", color: 0 }, agent: { label: "agentic", color: 3 }, flow: { label: "flow", color: 4 }, math: { label: "reliability", color: 2 } },
      panels: [{ id: "cmp", title: "all patterns under the same assumptions", sub: "success estimate · LLM calls", html: `<div data-r="cmp"></div>` }, { id: "curve", title: "chain success vs steps", html: `<div data-r="curve"></div>` }],
      onFrame: render,
    });
    const P = () => ({ pat: lab.val("pat"), p: lab.val("p"), n: lab.val("n"), v: lab.val("v"), r: lab.val("r"), k: lab.val("k") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); panels(); }
    function panels() {
      const p = P();
      lab.R("cmp").innerHTML = LLM.pbars(Object.entries(PAT).map(([k, d]) => { const m = metrics(k, p); return { l: ({ chain: "chaining", route: "routing", parallel: "voting", orch: "orchestrator", evalopt: "eval-optim.", agent: "agent", multi: "multi-agent", memory: "memory", cua: "computer use" })[k], v: m.succ, text: `${(m.succ * 100).toFixed(0)}% · ${fmt(m.calls, 1)}`, color: col(d.c), on: k === p.pat }; }), { max: 1, w: 90 });
      const W = 300, H = 150, x = d3.scaleLinear().domain([1, 20]).range([30, W - 10]), y = d3.scaleLinear().domain([0, 1]).range([H - 20, 8]);
      const stepOK = 1 - (1 - p.p) * (1 - p.v * (1 - Math.pow(1 - p.p, p.r)));
      const line = (f) => d3.line()(d3.range(1, 21).map((n) => [x(n), y(f(n))]));
      lab.R("curve").innerHTML = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0">${[0, 0.5, 1].map((t) => `<line x1="30" x2="${W - 10}" y1="${y(t)}" y2="${y(t)}" stroke="var(--border-soft)"/><text x="26" y="${y(t) + 3}" text-anchor="end" class="lbl" style="font-size:9px">${t * 100}%</text>`).join("")}<path d="${line((n) => Math.pow(p.p, n))}" stroke="${col(1)}" fill="none" stroke-width="2"/><path d="${line((n) => Math.pow(stepOK, n))}" stroke="${col(2)}" fill="none" stroke-width="2"/><line x1="${x(p.n)}" x2="${x(p.n)}" y1="8" y2="${H - 20}" stroke="var(--text-faint)" stroke-dasharray="3 3"/><text x="${W - 12}" y="${H - 6}" text-anchor="end" class="lbl" style="font-size:9px">steps →</text></svg><div class="legend-inline">${ui.legend([[col(1), "no recovery: pⁿ"], [col(2), "with detection + retries"]])}</div>`;
    }
    function diagram(hl) {
      const D = PAT[P().pat], W = 760, H = 210, pos = Object.fromEntries(D.nodes.map((n) => [n[0], n]));
      const bw = (n) => Math.max(80, n[1].length * 6.6 + 18);
      let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0"><defs><marker id="ap-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-dim)"/></marker><marker id="ap-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--accent)"/></marker></defs>`;
      D.edges.forEach((e) => {
        const a = pos[e[0]], b = pos[e[1]], on = hl.includes(e.join(">"));
        const x1 = a[2] + bw(a) / 2, y1 = a[3] + 15, x2 = b[2] + bw(b) / 2, y2 = b[3] + 15;
        const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1;
        const sx = x1 + (dx / L) * Math.min(bw(a) / 2, 50), sy = y1 + (dy / L) * 15, ex = x2 - (dx / L) * Math.min(bw(b) / 2, 50), ey = y2 - (dy / L) * 15;
        const bend = e[3] || 0, mx = (sx + ex) / 2, my = (sy + ey) / 2 + bend;
        s += `<path d="M${sx},${sy} Q${mx},${my} ${ex},${ey}" fill="none" stroke="${on ? "var(--accent)" : "var(--text-faint)"}" stroke-width="${on ? 2 : 1.2}" marker-end="url(#${on ? "ap-on" : "ap-a"})"/>`;
        if (e[2]) s += `<text x="${mx}" y="${my - 4}" text-anchor="middle" class="lbl" style="font-size:9.5px">${esc(e[2])}</text>`;
      });
      D.nodes.forEach((n) => { const w = bw(n), kind = n[4]; s += `<rect x="${n[2]}" y="${n[3]}" width="${w}" height="30" rx="${kind === "store" ? 12 : 6}" fill="${kind === "gate" ? "color-mix(in srgb, var(--series-4) 18%, var(--bg-raised))" : kind === "store" ? "color-mix(in srgb, var(--series-6) 18%, var(--bg-raised))" : /LLM|agent|router|orchestrator|generator|evaluator|worker|VLM/i.test(n[1]) ? `color-mix(in srgb, ${col(D.c)} 22%, var(--bg-raised))` : "var(--bg-raised)"}" stroke="${kind === "gate" ? "var(--series-4)" : "var(--border)"}" ${kind === "store" ? 'stroke-dasharray="4 2"' : ""}/><text x="${n[2] + w / 2}" y="${n[3] + 19}" text-anchor="middle" class="lbl-strong" style="font-size:10.5px">${esc(n[1])}</text>`; });
      return s + `</svg>`;
    }
    function render(f) {
      const p = P(), D = PAT[p.pat], m = metrics(p.pat, p);
      lab.R("dg").innerHTML = diagram(f.st.hl) + `<div class="g2" style="margin-top:6px"><div class="box"><h5>use when</h5><div style="font-size:12px">${esc(D.when)}</div></div><div class="box"><h5>${D.kind === "workflow" ? "predictable" : "flexible"}</h5><div style="font-size:12px">${D.kind === "workflow" ? "Fixed control flow written in code: easy to test, debug and cost-bound." : "Model-driven control flow: handles novelty, harder to predict; needs budgets, guards and good evals."}</div></div></div>`;
      lab.readout(`<div class="kv"><span>type</span><b>${D.kind}</b><span>success (model)</span><b>${(m.succ * 100).toFixed(0)}%</b><span>LLM calls ≈</span><b>${fmt(m.calls, 1)}</b></div><div class="note">Toy reliability model with independent errors; real systems need measured success rates.</div>`);
    }
    lab.watch(["pat"], () => rebuild());
    lab.watch(["p", "n", "v", "r", "k"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("agent-patterns", {
    traits: { stage: "application", year: "2024", level: 1, math: 1, prod: 3, trend: true },
    tex: [
      { name: "Chain reliability", tex: "P=\\prod_i p_i" },
      { name: "Step with detection + retries", tex: "p'=1-(1-p)\\big(1-v(1-(1-p)^r)\\big)" },
      { name: "Majority vote", tex: "P=\\sum_{j>k/2}\\binom kj p^j(1-p)^{k-j}" },
      { name: "Evaluator loop", tex: "P=1-(1-pv)^m" },
    ],
    complexity: { train: "n/a (system design)", predict: "LLM calls: chain n · voting k · eval-opt 2m · multi-agent ≈ (\\#\\text{agents})\\times", memory: "per-agent contexts; external memory stores", note: "Multi-agent systems trade tokens for breadth: parallel subagents with separate contexts can cover more, at several times the token cost of a single agent." },
    history: [
      { year: "2023", text: "Generative Agents (Park et al.): memory streams, reflection, planning; AutoGen and CAMEL multi-agent frameworks; Voyager (skill library)." },
      { year: "2024", text: "Anthropic “Building effective agents” (Dec): workflows (chaining, routing, parallelisation, orchestrator-workers, evaluator-optimizer) vs agents; computer use (Oct) in public beta." },
      { year: "2025", text: "Multi-agent research systems in production; Agent Skills (Oct; open standard Dec) package procedural knowledge; long-running coding agents." },
      { year: "2026", text: "Agents with persistent memory, MCP tool ecosystems and hours-long autonomy are mainstream; evaluation (pass^k, τ-bench-style) and safety guardrails are the bottlenecks." },
    ],
    libraries: [["LangGraph", "StateGraph: nodes, conditional edges, checkpointers (memory)"], ["Claude Agent SDK", "subagents, skills, MCP tools, permission modes"], ["OpenAI Agents SDK", "Agent(..., handoffs=[...], guardrails=[...])"], ["CrewAI / AutoGen", "role-based multi-agent orchestration"]],
    related: [{ id: "react-agent", why: "the basic agent loop" }, { id: "tool-calling", why: "each action" }, { id: "llm-judge", why: "evaluators and pass^k" }, { id: "context-engineering", why: "what each agent sees" }, { id: "vlm", why: "computer use needs vision" }, { id: "prompt-injection", why: "agents widen the attack surface" }],
  });

  MLApp.register({
    id: "agent-patterns",
    name: "Agent Patterns: Workflows, Memory, Multi-agent",
    category: "AI Agents",
    tagline: "chaining, routing, orchestrators, evaluators, memory",
    isNew: true,
    description: "Nine patterns for building with LLMs, from fixed workflows (prompt chaining, routing, parallel voting, orchestrator-workers, evaluator-optimizer) to agentic designs (autonomous agents, multi-agent subagents, memory systems, computer use), each with a flow diagram and a reliability-versus-cost model you can tune.",
    info: {
      type: "System design patterns - ways of composing LLM calls, tools and memory into reliable applications.",
      scenario: "Choosing an architecture for any non-trivial LLM application.",
      inputs: "A task, its structure (known or unknown steps), reliability and cost targets.",
      output: "A control-flow design with checks, budgets and memory.",
      intuition: {
        definition: "Start simple. If the steps are known, write them as a workflow in code and use the LLM inside each step. Only when the path can't be predicted, let the model decide what to do next (an agent). Either way, reliability multiplies down with each step, so add checks where it matters.",
        steps: ["Try a single well-prompted call (with retrieval/tools).", "Known steps → chaining or routing.", "Independent parts / need confidence → parallelisation.", "Unknown subtasks → orchestrator-workers or an agent.", "Clear criteria → evaluator-optimizer loop.", "Long horizons → memory; broad research → subagents."],
        applications: ["Content pipelines", "Support triage", "Code review bots", "Research assistants", "Back-office automation via GUIs"],
      },
      math: [
        { title: "Compounding", formula: "0.9^5 ≈ 0.59", note: "Five 90% steps." },
        { title: "Voting", formula: "3 × 90% → 97.2%", note: "If errors are independent." },
      ],
      pipeline: [{ label: "task analysis" }, { label: "workflow or agent?" }, { label: "add checks" }, { label: "add memory" }, { label: "evaluate", accent: "green" }],
      assumptions: [{ name: "Errors are detectable", why: "Retries and evaluators only help when failures can be noticed.", check: "Build verifiers: tests, schemas, rubrics." }, { name: "Independence (voting)", why: "Correlated errors don't cancel.", check: "Diversify prompts/models." }],
      hyperparameters: [{ name: "steps, retries, samples", range: "-", increasing: "Reliability up, cost and latency up.", strategy: "Spend where error rates are highest." }],
      metrics: ["End-to-end success rate (pass@1, pass^k)", "Cost and latency per task", "Human escalation rate"],
      typicalUses: ["Architecture decisions"],
      diagnostics: ["Unpredictable costs → move from agent to workflow.", "Low reliability at one step → gate, retry, vote or verify it.", "Agent forgets earlier work → summaries and external memory."],
      advantages: ["Proven building blocks", "Workflows are testable", "Agents handle the unforeseen"],
      limitations: [{ name: "Agents are costlier and less predictable", note: "", fix: "use only where needed" }, { name: "Multi-agent coordination overhead", note: "", fix: "clear task boundaries, shared notes" }],
      pitfalls: [{ problem: "Starting with a complex multi-agent framework", solution: "Begin with direct API calls and the simplest pattern; add complexity when evals justify it." }],
      workedExample: {
        setup: "A 5-step chain, each step 90% reliable; a validator catches 60% of failures and allows 1 retry.",
        steps: ["Without checks: 0.9⁵ ≈ 59%.", "With checks: p' = 1 − 0.1 × (1 − 0.6 × 0.9) = 1 − 0.1 × 0.46 = 0.954.", "Chain: 0.954⁵ ≈ 79%."],
        result: "59% → 79% for ~5% more LLM calls",
      },
      quickRef: [{ name: "Workflows", formula: "chain · route · parallel · orchestrate · evaluate" }, { name: "Agents", formula: "loop · subagents · memory · computer use" }, { name: "Rule", formula: "simplest thing that works" }],
      code: `# evaluator-optimizer
draft = llm(f"Write: {task}")
for _ in range(3):
    verdict = llm(f"Grade against rubric {rubric}. Reply PASS or feedback.\\n{draft}")
    if verdict.startswith("PASS"): break
    draft = llm(f"Revise using this feedback:\\n{verdict}\\n\\n{draft}")
# parallel voting
answers = await asyncio.gather(*[llm_async(q) for _ in range(3)])
final = Counter(answers).most_common(1)[0][0]`,
      whyChain: [
        { q: "Why prefer workflows over agents when possible?", a: "Fixed control flow is cheaper, faster, testable and predictable. Agents earn their cost only when the path genuinely can't be known in advance." },
        { q: "Why do subagents help?", a: "Each gets a clean, focused context instead of one agent drowning in accumulated history; results come back condensed. The cost is many more tokens overall." },
      ],
    },
    mount,
  });
})();
