(() => {
  const { ui, col, fmt, esc } = Lab;
  const TOOLS = [
    { name: "get_order_status", description: "Look up the delivery status of an order by its order id (format NB-12345).", parameters: { type: "object", properties: { order_id: { type: "string", pattern: "^NB-\\d{5}$" } }, required: ["order_id"], additionalProperties: false } },
    { name: "search_help", description: "Search the Nimbus e-bike help centre (warranty, returns, battery, error codes, shipping, servicing).", parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"], additionalProperties: false } },
    { name: "convert_currency", description: "Convert a money amount between currencies such as INR, USD and EUR.", parameters: { type: "object", properties: { amount: { type: "number" }, from: { type: "string", enum: ["INR", "USD", "EUR"] }, to: { type: "string", enum: ["INR", "USD", "EUR"] } }, required: ["amount", "from", "to"], additionalProperties: false } },
    { name: "book_service", description: "Book a bike service appointment at a service centre in a city on a given weekday.", parameters: { type: "object", properties: { city: { type: "string" }, day: { type: "string", enum: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] } }, required: ["city", "day"], additionalProperties: false } },
  ];
  const ORDERS = { "NB-58213": { status: "out for delivery", eta: "today by 7pm", city: "Mumbai" }, "NB-40071": { status: "delivered", eta: null, city: "Delhi" } };
  const RATE = { INR: 1, USD: 88, EUR: 102 }; // illustrative rates (₹ per unit)
  const B = LLM.bm25(LLM.DOCS);
  function exec(name, args) {
    if (name === "get_order_status") { if (!/^NB-\d{5}$/.test(args.order_id || "")) return { error: "invalid order_id: expected format NB-12345" }; const o = ORDERS[args.order_id]; return o ? { order_id: args.order_id, ...o } : { error: "order not found" }; }
    if (name === "search_help") { const r = LLM.rankOf(B.score(args.query)).order[0]; const d = LLM.DOCS[r.i]; return { doc: d.id, title: d.title, snippet: d.text }; }
    if (name === "convert_currency") { const v = (args.amount * RATE[args.from]) / RATE[args.to]; return { amount: Math.round(v * 100) / 100, currency: args.to, note: "illustrative fixed rate" }; }
    if (name === "book_service") { if (args.day === "Sun") return { error: "service centres are closed on Sunday" }; return { confirmed: true, city: args.city, day: args.day, slot: "10:30", ref: "SV-" + (LLM.hash(args.city + args.day) % 9000 + 1000) }; }
  }
  const SCEN = {
    order: { name: "single call: order status", user: "Where is my order NB-58213?", turns: [[{ name: "get_order_status", args: { order_id: "NB-58213" } }]], final: (R) => `Your order NB-58213 is ${R[0][0].status} in ${R[0][0].city}, expected ${R[0][0].eta}.` },
    fx: { name: "argument extraction: currency", user: "The NB-410T costs ₹1,29,999. Roughly how much is that in US dollars?", turns: [[{ name: "convert_currency", args: { amount: 129999, from: "INR", to: "USD" } }]], final: (R) => `About $${Math.round(R[0][0].amount).toLocaleString()} at the rate the tool used (rates change, so check at checkout).` },
    multi: { name: "parallel + sequential calls", user: "My display shows E07 again. What does it mean, and can you book a service in Bengaluru on Saturday?", turns: [[{ name: "search_help", args: { query: "E07 error" } }, { name: "book_service", args: { city: "Bengaluru", day: "Sat" } }]], final: (R) => `E07 means the motor controller overheated: stop, let it cool for 15 minutes, then restart. Because it came back, I've booked a service in Bengaluru on Saturday at ${R[0][1].slot} (ref ${R[0][1].ref}).` },
    error: { name: "bad arguments → recover", user: "Has order 58213 arrived?", turns: [[{ name: "get_order_status", args: { order_id: "58213" } }], [{ name: "get_order_status", args: { order_id: "NB-58213" } }]], final: (R) => `Not yet: order NB-58213 is ${R[1][0].status}, expected ${R[1][0].eta}.` },
    none: { name: "no suitable tool", user: "What's the weather in Pune tomorrow?", turns: [], final: () => "I can't check the weather: my tools cover orders, the help centre, currency conversion and service bookings. A weather site or app will have tomorrow's forecast for Pune." },
  };
  const toolScore = (q) => TOOLS.map((t) => ({ name: t.name, s: LLM.cos(LLM.embedText(q), LLM.embedText(t.name.replace(/_/g, " ") + " " + t.description)) }));

  function buildFrames(P) {
    const sc = SCEN[P.scen], frames = [];
    const choice = P.choice;
    const toolsTok = Math.round(JSON.stringify(TOOLS).length / 3.6);
    let turns = sc.turns;
    let final = sc.final;
    if (choice === "none") { turns = []; final = () => (P.scen === "none" ? sc.final() : "I'd need to look that up, but I can't use tools in this conversation. " + (P.scen === "order" || P.scen === "error" ? "You can track the order from the link in your confirmation email." : "Please check the help centre.")); }
    if (choice === "required" && P.scen === "none") { turns = [[{ name: "search_help", args: { query: "weather Pune tomorrow" } }]]; final = (R) => `The help centre has nothing on weather (closest article: “${R[0][0].title}”). A forecast site will have tomorrow's weather for Pune.`; }
    const msgs = [{ role: "system", label: "tools", text: `${TOOLS.length} tool schemas (${toolsTok} tokens)`, dim: false }, { role: "user", label: "user", text: sc.user }];
    const seqMsgs = [{ from: "app", to: "model", label: "messages + tools + tool_choice" }];
    frames.push({ phase: "define", major: true, title: `Declare tools as JSON Schema (≈ ${toolsTok} tokens of every request)`, text: `Each tool has a name, a description the model reads to decide when to use it, and a JSON Schema for its arguments. tool_choice = “${choice}”. The model never executes anything: it can only ask your code to.`, tex: "", st: { view: "schema", msgs: msgs.slice(0, 1), seq: seqMsgs.slice() } });
    frames.push({ phase: "define", title: "User message arrives", text: "The model sees the system prompt, tool definitions and conversation, and must decide: answer directly, or emit one or more tool calls.", tex: "", st: { view: "chat", msgs: msgs.slice(), seq: seqMsgs.slice(), scores: true } });
    const R = [];
    turns.forEach((calls, ti) => {
      const callMsg = { role: "assistant", label: "assistant · tool_use", html: calls.map((c, k) => `<div style="margin:2px 0"><span class="tk tk-c${k + 2}">${esc(c.name)}</span> <span class="mono" style="font-size:11.5px">${esc(JSON.stringify(c.args))}</span></div>`).join("") };
      msgs.push(callMsg); seqMsgs.push({ from: "model", to: "app", label: calls.length > 1 ? `${calls.length} tool calls (parallel)` : `tool call: ${calls[0].name}`, kind: "res" });
      frames.push({ phase: "call", major: ti === 0, title: calls.length > 1 ? `The model emits ${calls.length} tool calls in one turn (parallel)` : `The model emits a tool call: ${calls[0].name}`, text: calls.length > 1 ? "Independent calls can go out together; your code runs them concurrently and returns all results. Each call has an id so results can be matched up." : "Generation stops with a structured call: tool name plus arguments filled from the conversation. With strict mode the arguments are guaranteed to parse against the schema; without it, validate them yourself.", tex: "", st: { view: "call", msgs: msgs.slice(), seq: seqMsgs.slice(), calls } });
      const res = calls.map((c) => {
        const valid = validate(c);
        return valid.ok || !P.strict ? exec(c.name, c.args) : { error: valid.msg };
      });
      R.push(res);
      calls.forEach((c, k) => seqMsgs.push({ from: "app", to: "tool", label: `${c.name}(…)` }, { from: "tool", to: "app", label: res[k].error ? "error" : "result", kind: "res" }));
      const resMsg = { role: "tool", label: "tool_result", html: res.map((r) => `<div class="json" style="margin:2px 0">${LLM.json(r).replace(/\n\s*/g, " ")}</div>`).join("") };
      msgs.push(resMsg); seqMsgs.push({ from: "app", to: "model", label: "tool_result(s) appended" });
      const err = res.find((r) => r.error);
      frames.push({ phase: "exec", major: ti === 0, title: err ? `Tool returned an error: “${err.error}”` : "Your code validates, executes and returns the result", text: err ? "Return errors to the model as tool results (not exceptions to the user). Good error messages say how to fix the call; the model can then retry with corrected arguments." : "The result goes back as a tool_result message tied to the call id. Keep results compact: they consume context on every later turn.", tex: "", st: { view: "exec", msgs: msgs.slice(), seq: seqMsgs.slice(), res } });
    });
    const finalText = final(R);
    msgs.push({ role: "assistant", label: "assistant", text: finalText }); seqMsgs.push({ from: "model", to: "app", label: "final text answer", kind: "res" });
    frames.push({ phase: "answer", major: true, title: turns.length ? "The model writes the final answer from the tool results" : "No tool call: the model answers directly", text: turns.length ? `Total model calls: ${turns.length + 1}. The loop (call model → run tools → call model) continues until the model replies without a tool call; that loop is the core of every agent.` : choice === "none" ? "tool_choice = none forbids calls even when one would help." : "With tool_choice = auto the model decides that no tool fits and says so instead of forcing one.", tex: "", st: { view: "chat", msgs: msgs.slice(), seq: seqMsgs.slice() } });
    return frames;
  }
  function validate(c) {
    const t = TOOLS.find((x) => x.name === c.name);
    for (const r of t.parameters.required) if (c.args[r] == null) return { ok: false, msg: `missing required argument ${r}` };
    for (const [k, s] of Object.entries(t.parameters.properties)) { const v = c.args[k]; if (v == null) continue; if (s.pattern && !new RegExp(s.pattern).test(v)) return { ok: false, msg: `${k} does not match ${s.pattern}` }; if (s.enum && !s.enum.includes(v)) return { ok: false, msg: `${k} must be one of ${s.enum.join(", ")}` }; if (s.type === "number" && typeof v !== "number") return { ok: false, msg: `${k} must be a number` }; }
    return { ok: true };
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "tools", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage"><div data-r="seq"></div><div class="g2" style="margin-top:8px"><div data-r="left"></div><div data-r="right"></div></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "request", html: ui.select("scen", "scenario", Object.entries(SCEN).map(([k, v]) => [k, v.name]), "multi") + ui.select("choice", "tool_choice", [["auto", "auto (model decides)"], ["required", "required / any (must call a tool)"], ["none", "none (no tools)"]], "auto") + ui.check("strict", "validate args against schema", true) }],
      phases: { define: { label: "request", color: 6 }, call: { label: "tool call", color: 0 }, exec: { label: "execute", color: 4 }, answer: { label: "answer", color: 3 } },
      panels: [{ id: "sel", title: "which tool fits? (description similarity)", sub: "toy embedding cosine, query vs tool description", html: `<div data-r="sel"></div>` }, { id: "json", title: "wire format (generic)", html: `<div data-r="json"></div>` }],
      onFrame: render,
    });
    const P = () => ({ scen: lab.val("scen"), choice: lab.val("choice"), strict: lab.val("strict") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, sc = SCEN[P().scen];
      LLM.seq(lab.R("seq"), { actors: [{ id: "app", label: "your app", sub: "orchestrator" }, { id: "model", label: "LLM", sub: "decides & writes" }, { id: "tool", label: "tools / APIs", sub: "your code" }], msgs: st.seq, w: 720, rowH: 21, top: 46 });
      const vis = st.msgs.slice(-4); lab.R("left").innerHTML = (st.msgs.length > 4 ? `<div class="sub-cap">… ${st.msgs.length - 4} earlier message${st.msgs.length > 5 ? "s" : ""}</div>` : "") + LLM.chat(vis, { hl: vis.length - 1 });
      const right = lab.R("right");
      if (st.view === "schema") right.innerHTML = `<div class="sub-cap">one tool definition</div><div class="json">${LLM.json(TOOLS[0])}</div>`;
      else if (st.view === "call") right.innerHTML = `<div class="sub-cap">tool call(s) emitted by the model</div>` + st.calls.map((c, k) => { const v = validate(c); return `<div class="json" style="margin-bottom:6px">${LLM.json({ type: "tool_use", id: `call_${k + 1}`, name: c.name, input: c.args })}</div><div class="note" style="margin:-2px 0 8px">${v.ok ? "✓ arguments match the schema" : "✗ " + esc(v.msg)}</div>`; }).join("");
      else if (st.view === "exec") right.innerHTML = `<div class="sub-cap">tool_result(s)</div>` + st.res.map((r, k) => `<div class="json" style="margin-bottom:6px">${LLM.json({ type: "tool_result", tool_use_id: `call_${k + 1}`, content: r.snippet ? { ...r, snippet: r.snippet.slice(0, 70) + "…" } : r })}</div>`).join("");
      else right.innerHTML = st.scores ? `<div class="box"><h5>decision</h5><div style="font-size:12px">${sc.turns.length && P().choice !== "none" ? "A tool is needed: the answer depends on live data or an action." : P().choice === "required" ? "Forced to call something, even though nothing fits." : "No tool matches; answer directly."}</div></div>` : `<div class="box"><h5>loop summary</h5><div class="kv"><span>model calls</span><b>${st.seq.filter((m) => m.from === "model").length}</b><span>tool executions</span><b>${st.seq.filter((m) => m.to === "tool").length}</b><span>messages in context</span><b>${st.msgs.length}</b></div></div>`;
      const scores = toolScore(sc.user).sort((a, b) => b.s - a.s);
      lab.R("sel").innerHTML = LLM.pbars(scores.map((s, i) => ({ l: s.name, v: Math.max(0, s.s), text: fmt(s.s, 2), on: i === 0 })), { max: 1, pct: false, w: 120 }) + `<div class="note">Real models choose tools by reading names, descriptions and the conversation, so clear, distinct descriptions matter more than anything else.</div>`;
      lab.R("json").innerHTML = `<div class="json" style="font-size:11px">${LLM.json({ tools: [{ name: "…", description: "…", input_schema: { type: "object", properties: {} } }], tool_choice: P().choice, messages: ["…"] })}</div><div class="note">OpenAI calls the schema <span class="mono">parameters</span> and returns <span class="mono">tool_calls</span>; Anthropic uses <span class="mono">input_schema</span> and <span class="mono">tool_use</span> blocks. The loop is the same.</div>`;
      lab.readout(`<div class="kv"><span>tool_choice</span><b>${P().choice}</b><span>tool-def tokens / request</span><b>≈ ${Math.round(JSON.stringify(TOOLS).length / 3.6)}</b></div>`);
    }
    lab.watch(["scen", "choice", "strict"], () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("tool-calling", {
    traits: { stage: "application", year: "2023", level: 1, math: 0, prod: 3, trend: false },
    tex: [
      { name: "Policy over actions", tex: "a_t\\sim\\pi_\\theta(\\cdot\\mid \\text{context}),\\ a_t\\in\\{\\text{text}\\}\\cup\\{\\text{call}(f,\\text{args})\\}" },
      { name: "Constrained arguments", tex: "\\text{args}\\in L(\\text{JSON Schema}_f)\\ \\text{(strict / constrained decoding)}" },
      { name: "Loop", tex: "\\text{ctx}_{k+1}=\\text{ctx}_k\\,\\|\\,\\text{call}_k\\,\\|\\,\\text{result}_k\\quad\\text{until no call}" },
    ],
    complexity: { train: "SFT/RL on tool-use trajectories", predict: "(\\#\\text{tool rounds}+1)\\ \\text{model calls}", memory: "tool schemas + results accumulate in context", note: "Tool definitions are sent on every request: 50 tools can cost several thousand tokens before the user says anything. Prompt caching or tool search/loading on demand helps." },
    history: [
      { year: "2022", text: "<b>ReAct</b> (Yao et al.) and <b>MRKL</b> systems: LLMs interleave reasoning with tool use via prompting." },
      { year: "2023", text: "<b>Toolformer</b> (Schick et al.): self-supervised tool-use learning. <b>OpenAI function calling</b> (June) makes JSON tool calls an API primitive; parallel calls follow in November." },
      { year: "2024", text: "Anthropic tool use GA; structured outputs / strict schemas; <b>MCP</b> introduced (Nov) to standardise tool servers." },
      { year: "2025-26", text: "Tool use is a core trained skill (benchmarks like BFCL, τ-bench); server-side tools (web search, code execution), tool search for large catalogues, and MCP adoption across vendors." },
    ],
    libraries: [["OpenAI SDK", "client.chat.completions.create(..., tools=[{'type':'function','function':{...}}], tool_choice='auto')"], ["Anthropic SDK", "client.messages.create(..., tools=[{'name':..., 'input_schema':{...}}])"], ["Pydantic", "Model.model_json_schema()  # generate schemas from types"]],
    related: [{ id: "structured-output", why: "how arguments are constrained" }, { id: "mcp", why: "a standard way to expose tools" }, { id: "react-agent", why: "tool calls in a reasoning loop" }, { id: "prompt-injection", why: "tool results are untrusted input" }, { id: "context-engineering", why: "tool definitions and results use context" }],
  });

  MLApp.register({
    id: "tool-calling",
    name: "Tool / Function Calling",
    category: "Tool Calling",
    tagline: "the model asks, your code acts",
    description: "Step through the tool-calling loop for five scenarios: JSON-Schema tool definitions, the model's structured call, schema validation, execution, parallel calls, error recovery, and tool_choice auto / required / none. Tools really run against a small e-bike help centre.",
    info: {
      type: "LLM capability / API pattern - the model emits structured requests to call external functions; the application executes them and returns results.",
      scenario: "Anything needing live data or actions: databases, search, calculators, bookings, code execution, and every agent.",
      inputs: "Conversation + tool definitions (name, description, JSON Schema) + tool_choice.",
      output: "Either text, or one or more tool calls {id, name, arguments}.",
      intuition: {
        definition: "A language model can't look anything up or change anything by itself. Tool calling gives it a menu of functions described in plain language with typed arguments. When a function would help, the model writes a call instead of an answer; your program runs it and feeds back the result; the model continues.",
        steps: ["Send messages plus tool schemas.", "Model returns text or tool calls.", "Validate arguments; execute (possibly in parallel).", "Append tool results with matching ids.", "Call the model again; repeat until it answers in text."],
        applications: ["Customer-support bots that check orders", "Data assistants running SQL", "Coding agents running tests", "Assistants booking and scheduling"],
      },
      math: [
        { title: "Loop length", formula: "model calls = tool rounds + 1", note: "Parallel calls share a round." },
        { title: "Context growth", formula: "Σ (call + result tokens)", note: "Compact results keep costs down." },
      ],
      pipeline: [{ label: "messages + tools" }, { label: "LLM" }, { label: "tool call?" }, { label: "execute" }, { label: "result → LLM" }, { label: "answer", accent: "green" }],
      assumptions: [{ name: "Descriptions are clear and distinct", why: "Tool choice is driven by reading them.", check: "Evaluate tool selection on a test set." }],
      hyperparameters: [{ name: "tool_choice", range: "auto / required / none / specific", increasing: "-", strategy: "auto by default; force a specific tool for extraction tasks." }, { name: "number of tools", range: "1 - 100+", increasing: "Harder selection, more tokens.", strategy: "Group, namespace, or load tools on demand." }],
      metrics: ["Tool selection accuracy", "Argument accuracy / schema-valid rate", "Task success (end-to-end)", "Calls per task, latency, cost"],
      typicalUses: ["Grounding answers in live data", "Taking actions"],
      diagnostics: ["Wrong tool chosen → sharpen descriptions, add examples, reduce overlap.", "Malformed arguments → strict mode / constrained decoding.", "Loops forever → cap rounds, detect repeats."],
      advantages: ["Fresh, exact data instead of memory", "Actions in the real world", "Typed, auditable interface"],
      limitations: [{ name: "Extra latency and cost per round", note: "", fix: "parallel calls, fewer rounds" }, { name: "Security exposure", note: "tool results can carry injected instructions", fix: "least privilege, confirmations (see Prompt Injection)" }],
      pitfalls: [{ problem: "Throwing exceptions on bad arguments", solution: "Return an error message as the tool result so the model can fix the call." }, { problem: "Giving destructive tools without confirmation", solution: "Require human approval for irreversible actions." }],
      workedExample: {
        setup: "“Has order 58213 arrived?” with get_order_status(order_id: ^NB-\\d{5}$).",
        steps: ["Model calls get_order_status({order_id: '58213'}).", "Validation fails; the tool result says ‘expected format NB-12345’.", "Model retries with 'NB-58213' → {status: 'out for delivery'}.", "Final answer cites the status."],
        result: "3 model calls, 2 tool executions, correct answer",
      },
      quickRef: [{ name: "Define", formula: "name + description + JSON Schema" }, { name: "Loop", formula: "until no tool call" }, { name: "Errors", formula: "return as results" }],
      code: `tools = [{"name": "get_order_status", "description": "Look up an order (id NB-12345).",
          "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}]
msgs = [{"role": "user", "content": "Where is my order NB-58213?"}]
while True:
    r = client.messages.create(model=MODEL, max_tokens=1024, tools=tools, messages=msgs)
    msgs.append({"role": "assistant", "content": r.content})
    calls = [b for b in r.content if b.type == "tool_use"]
    if not calls: break
    msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": c.id,
                 "content": json.dumps(run_tool(c.name, c.input))} for c in calls]})`,
      whyChain: [
        { q: "Why doesn't the model execute the tool itself?", a: "It only generates tokens. Keeping execution in your code means you control permissions, validation, logging and side effects." },
        { q: "Why are tool descriptions so important?", a: "Selection is a reading-comprehension decision made in-context. Vague or overlapping descriptions produce wrong or missing calls just as an ambiguous API doc would confuse a developer." },
      ],
    },
    mount,
  });
})();
