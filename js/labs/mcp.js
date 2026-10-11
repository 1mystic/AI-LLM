(() => {
  const { ui, col, fmt, esc } = Lab;
  const SERVERS = [{ id: "fs", name: "filesystem", tools: ["read_file", "search_files"], res: "file:///manuals/", c: 0 }, { id: "gh", name: "GitHub", tools: ["create_issue", "list_prs"], res: "repo://nimbus/app", c: 4 }, { id: "db", name: "orders DB", tools: ["get_order_status"], res: "db://orders/schema", c: 3 }];
  const TOOL = { name: "get_order_status", description: "Look up an order's delivery status by id.", inputSchema: { type: "object", properties: { order_id: { type: "string" } }, required: ["order_id"] } };
  function flow(P) {
    const old = P.ver === "2025-11-25", http = P.tr === "http";
    const m = [];
    const hdr = (extra = {}) => (http ? { http: { "MCP-Protocol-Version": P.ver, ...(old ? extra : {}) } } : {});
    if (old) {
      m.push({ from: "client", to: "server", label: "initialize", body: { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25", capabilities: { elicitation: {} }, clientInfo: { name: "nimbus-desk", version: "1.4" } } }, note: "Handshake: agree on protocol version and capabilities before anything else.", ...(http ? { http: {} } : {}) });
      m.push({ from: "server", to: "client", label: "result: serverInfo + capabilities", kind: "res", body: { jsonrpc: "2.0", id: 1, result: { protocolVersion: "2025-11-25", capabilities: { tools: { listChanged: true }, resources: {} }, serverInfo: { name: "orders-db", version: "0.9" } } }, note: http ? "Over HTTP the server returns an Mcp-Session-Id header; every later request must carry it, so a load balancer must route the session to the same server instance (sticky sessions)." : "Over stdio the session is simply the lifetime of the child process.", http: http ? { "Mcp-Session-Id": "a3f9…" } : null });
      m.push({ from: "client", to: "server", label: "notifications/initialized", body: { jsonrpc: "2.0", method: "notifications/initialized" }, note: "Client confirms; the session is now open.", ...hdr({ "Mcp-Session-Id": "a3f9…" }) });
    } else {
      m.push({ from: "client", to: "server", label: "server/discover (optional)", body: { jsonrpc: "2.0", id: 1, method: "server/discover" }, note: "No initialize handshake and no session. A client may ask what the server supports, but every request is self-contained, so any server instance behind a plain load balancer can answer it.", ...hdr() });
      m.push({ from: "server", to: "client", label: "result: capabilities (cacheable)", kind: "res", body: { jsonrpc: "2.0", id: 1, result: { capabilities: { tools: {}, resources: {} }, serverInfo: { name: "orders-db", version: "1.0" } } }, note: "Discovery-style results can declare how long they may be cached (CacheableResult with ttlMs), so clients don't re-ask on every connection." });
    }
    m.push({ from: "client", to: "server", label: "tools/list", body: { jsonrpc: "2.0", id: 2, method: "tools/list" }, note: old ? "Discover available tools (within the session)." : "Discover tools; ordering is deterministic so a client (and the model's prompt cache) sees a stable list.", ...hdr({ "Mcp-Session-Id": "a3f9…" }) });
    m.push({ from: "server", to: "client", label: "result: tools[]", kind: "res", body: { jsonrpc: "2.0", id: 2, result: { tools: [TOOL] } }, note: "Name, description and JSON Schema: exactly what the host turns into the LLM's tool definitions." });
    m.push({ from: "host", to: "llm", label: "tools → model; user asks", note: "The host (the AI app) merges tools from all connected servers into the model's tool list. The model decides to call get_order_status." });
    m.push({ from: "llm", to: "host", label: "tool_use get_order_status", kind: "res", note: "The model's call is routed by the host to the client for the server that owns this tool." });
    if (P.sc === "elicit") {
      m.push({ from: "client", to: "server", label: "tools/call (no order id)", body: { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "get_order_status", arguments: {} } }, note: "The model called the tool without an order id.", ...hdr({ "Mcp-Session-Id": "a3f9…" }) });
      if (old) {
        m.push({ from: "server", to: "client", label: "elicitation/create (server → client request)", body: { jsonrpc: "2.0", id: 90, method: "elicitation/create", params: { message: "Which order?", requestedSchema: { type: "object", properties: { order_id: { type: "string" } } } } }, note: "In 2025-11-25 the server sends its own request back over the open session, which requires a long-lived bidirectional connection (SSE stream over HTTP)." });
        m.push({ from: "client", to: "server", label: "elicitation result {order_id}", body: { jsonrpc: "2.0", id: 90, result: { action: "accept", content: { order_id: "NB-58213" } } }, note: "The host asks the user and returns the answer; the original tools/call then completes." });
      } else {
        m.push({ from: "server", to: "client", label: "result: InputRequiredResult", kind: "res", body: { jsonrpc: "2.0", id: 3, result: { resultType: "input_required", "…": "what input is needed (e.g. an order_id) + state to resume" } }, note: "Stateless multi-round-trip: instead of calling back over a session, the server answers this request with an InputRequiredResult describing what it needs." });
        m.push({ from: "client", to: "server", label: "tools/call again + provided input", body: { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "get_order_status", arguments: { order_id: "NB-58213" }, "…": "input + resume state" } }, note: "The client gathers the input (asking the user if needed) and sends a new, self-contained request. Any server instance can handle it." });
      }
    } else {
      m.push({ from: "client", to: "server", label: "tools/call get_order_status", body: { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "get_order_status", arguments: { order_id: "NB-58213" } } }, note: "JSON-RPC 2.0 request.", ...hdr({ "Mcp-Session-Id": "a3f9…" }) });
    }
    m.push({ from: "server", to: "client", label: "result: content[]", kind: "res", body: { jsonrpc: "2.0", id: P.sc === "elicit" && !old ? 4 : 3, result: { content: [{ type: "text", text: "NB-58213: out for delivery, ETA today 7pm" }], isError: false } }, note: "Tool results are content blocks (text, images, resource links) plus optional structuredContent." });
    m.push({ from: "host", to: "llm", label: "tool_result → model → answer", note: "The host feeds the result back to the model, which answers the user." });
    return m;
  }

  function buildFrames(P) {
    const F = [];
    F.push({ phase: "arch", major: true, title: "Hosts, clients, servers", text: "The host is the AI application (a chat app, an IDE, an agent). For each MCP server it connects to, it runs one client (a 1:1 connection). Servers expose capabilities, chiefly tools (actions), resources (readable data) and prompts (templates), over JSON-RPC 2.0. Write a server once and every MCP host can use it: the “USB-C port for AI”.", tex: "", st: { view: "arch" } });
    F.push({ phase: "arch", title: `Transport: ${P.tr === "http" ? "Streamable HTTP (remote servers)" : "stdio (local process)"}`, text: P.tr === "http" ? "Remote servers speak JSON-RPC over HTTP POST, optionally streaming responses with server-sent events, and authenticate with OAuth 2.1." : "The host launches the server as a child process and exchanges newline-delimited JSON-RPC over stdin/stdout. Simple and private; only for local tools.", tex: "", st: { view: "arch", tr: true } });
    const msgs = flow(P);
    msgs.forEach((x, i) => F.push({ phase: i === 0 ? "handshake" : x.from === "host" || x.from === "llm" ? "model" : "rpc", major: i === 0, title: `${i + 1}. ${x.label}`, text: x.note, tex: "", st: { view: "seq", upto: i, msgs } }));
    F.push({ phase: "diff", major: true, title: P.ver === "2025-11-25" ? "2025-11-25: stateful sessions" : "2026-07-28: stateless by design", text: P.ver === "2025-11-25" ? "Every connection starts with initialize; HTTP deployments track an Mcp-Session-Id and need sticky routing. Server-initiated requests (sampling, elicitation, roots) ride the open session." : "No initialize and no sessions; each request stands alone, so servers scale behind ordinary load balancers. Server-needs-input flows use multi-round-trip requests (InputRequiredResult). Subscriptions move to subscriptions/listen; long-running tasks became an extension; Roots, Sampling and Logging are deprecated.", tex: "", st: { view: "diff" } });
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "mcp", fps: 0.45, plane: false,
      stageHTML: `<div class="html-stage"><div data-r="top"></div><div data-r="bottom" style="margin-top:8px"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "protocol", html: ui.select("ver", "spec revision", [["2026-07-28", "2026-07-28 (current, stateless)"], ["2025-11-25", "2025-11-25 (previous, sessions)"]], "2026-07-28") + ui.select("tr", "transport", [["http", "Streamable HTTP"], ["stdio", "stdio"]], "http") + ui.select("sc", "scenario", [["call", "simple tool call"], ["elicit", "server needs more input"]], "call") }],
      phases: { arch: { label: "architecture", color: 6 }, handshake: { label: "connect", color: 1 }, rpc: { label: "JSON-RPC", color: 0 }, model: { label: "host ↔ model", color: 3 }, diff: { label: "what changed", color: 2 } },
      panels: [{ id: "prims", title: "server primitives", html: `<div data-r="prims"></div>` }, { id: "cmp", title: "2025-11-25 vs 2026-07-28", html: `<div data-r="cmp"></div>` }],
      onFrame: render,
    });
    const P = () => ({ ver: lab.val("ver"), tr: lab.val("tr"), sc: lab.val("sc") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); side(); }
    function side() {
      lab.R("prims").innerHTML = `<div class="kv"><span>tools</span><b>model-invoked actions (tools/list, tools/call)</b><span>resources</span><b>app-attached data (resources/list, resources/read)</b><span>prompts</span><b>user-chosen templates (prompts/get)</b><span>elicitation</span><b>server asks the user for input</b></div>`;
      const rows = [["handshake", "initialize + initialized", "none (optional server/discover)"], ["sessions", "Mcp-Session-Id, sticky routing", "none; any instance serves any request"], ["server needs input", "server → client request on session", "InputRequiredResult, client retries"], ["subscriptions", "resources/subscribe on session", "subscriptions/listen"], ["long tasks", "tasks in core", "tasks extension"], ["deprecated", "-", "Roots, Sampling, Logging"]];
      lab.R("cmp").innerHTML = `<table class="ref-table" style="width:100%;font-size:11px;border-collapse:collapse"><tr><th style="text-align:left"></th><th style="text-align:left">2025-11-25</th><th style="text-align:left">2026-07-28</th></tr>${rows.map((r) => `<tr><td><b>${r[0]}</b></td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("")}</table>`;
    }
    function archSVG(tr) {
      const W = 700, H = 230;
      let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0"><rect x="10" y="20" width="300" height="200" rx="10" fill="none" stroke="var(--border)" /><text x="22" y="40" class="lbl-strong">HOST (AI app / IDE / agent)</text><rect x="26" y="56" width="90" height="40" rx="6" fill="color-mix(in srgb, var(--series-6) 25%, transparent)" stroke="var(--series-6)"/><text x="71" y="80" text-anchor="middle" class="lbl-strong">LLM</text>`;
      SERVERS.forEach((sv, i) => {
        const y = 50 + i * 58;
        s += `<rect x="160" y="${y}" width="130" height="40" rx="6" fill="var(--bg-raised)" stroke="${col(sv.c)}"/><text x="225" y="${y + 18}" text-anchor="middle" class="lbl-strong">MCP client ${i + 1}</text><text x="225" y="${y + 32}" text-anchor="middle" class="lbl" style="font-size:9px">1:1 connection</text>`;
        s += `<line x1="290" y1="${y + 20}" x2="440" y2="${y + 20}" stroke="${col(sv.c)}" stroke-width="2" ${tr && P().tr === "http" ? 'stroke-dasharray="6 3"' : ""}/><text x="365" y="${y + 14}" text-anchor="middle" class="lbl" style="font-size:9px">${P().tr === "http" ? "JSON-RPC / HTTP" : "JSON-RPC / stdio"}</text>`;
        s += `<rect x="440" y="${y - 4}" width="240" height="48" rx="8" fill="color-mix(in srgb, ${col(sv.c)} 14%, transparent)" stroke="${col(sv.c)}"/><text x="452" y="${y + 13}" class="lbl-strong">${esc(sv.name)} server</text><text x="452" y="${y + 28}" class="lbl" style="font-size:9.5px">tools: ${sv.tools.join(", ")}</text><text x="452" y="${y + 40}" class="lbl" style="font-size:9.5px">resource: ${esc(sv.res)}</text>`;
        s += `<line x1="116" y1="76" x2="160" y2="${y + 20}" stroke="var(--text-faint)"/>`;
      });
      return s + `</svg>`;
    }
    function render(f) {
      const st = f.st, p = P(), T = lab.R("top"), Bt = lab.R("bottom");
      if (st.view === "arch") { T.innerHTML = archSVG(st.tr); Bt.innerHTML = st.tr ? `<div class="note">${p.tr === "http" ? "Remote: one server process can serve many hosts; authorisation via OAuth 2.1." : "Local: the host spawns the server; it inherits the user's machine permissions, so install only trusted servers."}</div>` : ""; }
      else if (st.view === "seq") {
        const msgs = st.msgs;
        LLM.seq(T, { actors: [{ id: "llm", label: "LLM", sub: "model" }, { id: "host", label: "host app" }, { id: "client", label: "MCP client" }, { id: "server", label: "MCP server", sub: "orders DB" }], msgs: msgs.map((m) => ({ from: m.from, to: m.to, label: m.label, kind: m.kind })), upto: st.upto, w: 720, rowH: 21, top: 46 });
        const cur = msgs[st.upto];
        Bt.innerHTML = cur.body ? `<div class="g2"><div><div class="sub-cap">JSON-RPC message</div><div class="json" style="font-size:11px">${LLM.json(cur.body)}</div></div><div>${cur.http ? `<div class="sub-cap">HTTP headers</div><div class="json" style="font-size:11px">${Object.entries(cur.http).map(([k, v]) => `<span class="j-key">${esc(k)}</span>: <span class="j-str">${esc(v)}</span>`).join("<br>") || "<span class='dimtxt'>(none beyond defaults)</span>"}</div>` : ""}<div class="note" style="margin-top:6px">${esc(cur.note)}</div></div></div>` : `<div class="note">${esc(cur.note)}</div>`;
      } else {
        T.innerHTML = `<div class="g2"><div class="box${p.ver === "2025-11-25" ? " on" : ""}"><h5>2025-11-25</h5><div style="font-size:12px">connect → initialize → initialized → (session) → list → call …<br>Load balancer must pin a session to one server instance.</div></div><div class="box${p.ver === "2026-07-28" ? " on" : ""}"><h5>2026-07-28</h5><div style="font-size:12px">(discover, cached) → list → call; each request self-contained.<br>Scale horizontally like any stateless HTTP API.</div></div></div>`;
        Bt.innerHTML = `<div class="note">MCP was introduced by Anthropic in November 2024 and is now governed under the Linux Foundation's Agentic AI Foundation, with SDKs in most major languages and support across major AI hosts.</div>`;
      }
      lab.readout(`<div class="kv"><span>revision</span><b>${p.ver}</b><span>transport</span><b>${p.tr === "http" ? "Streamable HTTP" : "stdio"}</b><span>round trips (client↔server)</span><b>${flow(p).filter((m) => m.from === "client" || m.from === "server").length}</b><span>session state</span><b>${p.ver === "2025-11-25" ? (p.tr === "http" ? "Mcp-Session-Id" : "process lifetime") : "none"}</b></div>`);
    }
    lab.watch(["ver", "tr", "sc"], () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("mcp", {
    traits: { stage: "application", year: "2024", level: 1, math: 0, prod: 3, trend: true },
    tex: [{ name: "Message format", tex: "\\{\\texttt{jsonrpc}:\\text{“2.0”},\\ \\texttt{id},\\ \\texttt{method},\\ \\texttt{params}\\}\\ \\to\\ \\{\\texttt{id},\\ \\texttt{result}\\mid\\texttt{error}\\}" }, { name: "Integration count", tex: "M\\ \\text{hosts}\\times N\\ \\text{tools}\\ \\to\\ M+N\\ \\text{implementations}" }],
    complexity: { train: "n/a (protocol)", predict: "one JSON-RPC round trip per list/call", memory: "tool definitions enter the model's context", note: "The M×N → M+N argument: without a standard every AI app needs a custom connector for every tool; with MCP each side implements the protocol once. Large tool catalogues still cost context tokens; hosts increasingly load tools on demand." },
    history: [
      { year: "Nov 2024", text: "<b>Anthropic</b> open-sources the Model Context Protocol with SDKs and reference servers." },
      { year: "2025", text: "Rapid adoption across AI hosts and IDEs; Streamable HTTP transport and OAuth-based authorisation (2025-03-26, 2025-06-18 revisions); elicitation and structured tool output; registry efforts. <b>2025-11-25</b> revision. In December MCP is donated to the Linux Foundation's <b>Agentic AI Foundation</b>." },
      { year: "Jul 2026", text: "<b>2026-07-28</b> revision: stateless protocol (no initialize/sessions), server/discover, multi-round-trip requests, subscriptions/listen, cacheable results; tasks moved to an extension; Roots, Sampling and Logging deprecated." },
    ],
    libraries: [["MCP Python SDK (FastMCP)", "@mcp.tool() def get_order_status(order_id: str) -> str: ..."], ["MCP TypeScript SDK", "server.registerTool('get_order_status', {inputSchema}, handler)"], ["MCP Inspector", "npx @modelcontextprotocol/inspector  # debug a server"]],
    related: [{ id: "tool-calling", why: "what MCP standardises" }, { id: "react-agent", why: "agents consume MCP tools" }, { id: "prompt-injection", why: "tool descriptions and results are attack surface" }, { id: "agent-patterns", why: "multi-tool systems" }, { id: "context-engineering", why: "tool definitions consume context" }],
  });

  MLApp.register({
    id: "mcp",
    name: "Model Context Protocol (MCP)",
    category: "Model Context Protocol",
    tagline: "one protocol between AI apps and tools",
    isNew: true,
    description: "See how MCP hosts, clients and servers fit together, then step through the JSON-RPC message flow for a tool call, switching between the 2025-11-25 revision (initialize handshake, sessions) and the stateless 2026-07-28 revision (no sessions, cacheable discovery, multi-round-trip requests), over stdio or Streamable HTTP.",
    info: {
      type: "Open protocol - a standard JSON-RPC interface between AI applications (hosts/clients) and external capabilities (servers).",
      scenario: "Connecting assistants, IDEs and agents to tools and data (files, repos, databases, SaaS APIs) without bespoke integrations per app.",
      inputs: "Server capabilities: tools, resources, prompts.",
      output: "Tool definitions and results the host passes to and from the model.",
      intuition: {
        definition: "Tool calling defines how a model asks for an action; MCP defines how an application finds and talks to the thing that performs it. Build one MCP server for your database, and any MCP-capable assistant can use it, much like any USB-C device works with any USB-C laptop.",
        steps: ["Host starts a client per configured server.", "(2025-11-25) initialize handshake; (2026-07-28) optional discover.", "tools/list → host merges tools into the model's tool list.", "Model emits a tool call → host routes it → tools/call.", "Result content returns to the model."],
        applications: ["IDE agents using repo, issue tracker and CI servers", "Desktop assistants reading local files", "Enterprise agents over internal APIs", "Shared tool catalogues across teams"],
      },
      math: [{ title: "Integrations", formula: "M + N instead of M × N", note: "M hosts, N tools." }],
      pipeline: [{ label: "host" }, { label: "client" }, { label: "JSON-RPC (stdio / HTTP)" }, { label: "server" }, { label: "tool / data", accent: "green" }],
      assumptions: [{ name: "Servers are trusted", why: "Tool descriptions and outputs flow into the model's context.", check: "Review servers; pin versions; least privilege." }],
      hyperparameters: [{ name: "transport", range: "stdio / Streamable HTTP", increasing: "-", strategy: "stdio for local, HTTP + OAuth for remote." }],
      metrics: ["Tool call success rate", "Latency per call", "Context tokens spent on tool definitions"],
      typicalUses: ["Plug-in ecosystems for AI apps"],
      diagnostics: ["Tools not appearing → check tools/list and capability negotiation.", "Behind a load balancer, random failures under 2025-11-25 → sticky sessions or upgrade to stateless."],
      advantages: ["Write once, use in any host", "Clear separation of model, app and tools", "Open governance and many SDKs"],
      limitations: [{ name: "Security surface", note: "tool poisoning, prompt injection via results, over-broad permissions", fix: "allow-lists, confirmations, sandboxing" }, { name: "Context cost of many tools", note: "", fix: "load tools on demand" }],
      pitfalls: [{ problem: "Exposing destructive tools without confirmation", solution: "Mark them and require user approval in the host." }, { problem: "Assuming tool descriptions are benign", solution: "Treat third-party descriptions as untrusted input." }],
      workedExample: {
        setup: "A support assistant (host) connected to an orders-DB MCP server over Streamable HTTP, 2026-07-28.",
        steps: ["tools/list returns get_order_status with its JSON Schema (cacheable).", "User: “Where is NB-58213?” → model calls get_order_status.", "Host → client → POST tools/call; no session header needed.", "Server returns content “out for delivery” → model answers."],
        result: "2 JSON-RPC round trips, no session state",
      },
      quickRef: [{ name: "Primitives", formula: "tools · resources · prompts" }, { name: "Wire", formula: "JSON-RPC 2.0" }, { name: "Transports", formula: "stdio · Streamable HTTP" }],
      code: `from mcp.server.fastmcp import FastMCP
mcp = FastMCP("orders-db")

@mcp.tool()
def get_order_status(order_id: str) -> str:
    """Look up an order's delivery status by id (format NB-12345)."""
    return db.lookup(order_id)

if __name__ == "__main__":
    mcp.run()          # stdio by default; HTTP transports also supported`,
      whyChain: [
        { q: "Why did MCP move to a stateless protocol?", a: "Sessions forced sticky routing and made remote servers hard to scale and operate. Self-contained requests let MCP servers run like ordinary stateless web services." },
        { q: "How is MCP different from function calling?", a: "Function calling is the model ↔ app contract (the model emits a call). MCP is the app ↔ tool contract (how the app discovers and invokes tools). They compose." },
      ],
    },
    mount,
  });
})();
