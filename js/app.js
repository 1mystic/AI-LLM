// App shell: registry, sidebar navigation, hash router.
// Each algorithm file calls MLApp.register({...}) when it loads.
const MLApp = (() => {
  const registry = [];
  const order = [
    "Foundations",
    "Words to Tokens",
    "Embeddings",
    "Language Modelling",
    "Transformer Architecture",
    "Attention & Long Context",
    "Modern Architecture & Training",
    "Post-training & Alignment",
    "Fine-tuning",
    "Inference & Serving",
    "Prompting & Context",
    "LLM Case Studies",
    "Multimodal Models",
    "Tool Calling",
    "Retrieval-Augmented Generation",
    "Model Context Protocol",
    "AI Agents",
    "Frameworks & Engineering",
    "Evaluation",
    "Interpretability & Safety",
  ];
  const I = (body) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
  const CATEGORY_META = {
    "Foundations": { color: "var(--series-3)", icon: I(`<circle cx="4" cy="7" r="1.5"/><circle cx="4" cy="17" r="1.5"/><circle cx="12" cy="12" r="1.8"/><circle cx="20" cy="12" r="1.5"/><path d="M5.4 7.7 10.4 11M5.4 16.3 10.4 13M13.8 12h4.7"/>`) },
    "Words to Tokens": { color: "var(--series-4)", icon: I(`<rect x="2.5" y="8" width="6" height="8" rx="1.5"/><rect x="9.5" y="8" width="5" height="8" rx="1.5"/><rect x="15.5" y="8" width="6" height="8" rx="1.5"/>`) },
    "Embeddings": { color: "var(--series-1)", icon: I(`<path d="M4 20V4M4 20h16"/><path d="M4 20 15 7"/><path d="M4 20 18 14"/><circle cx="15" cy="7" r="1.4" fill="currentColor" stroke="none"/><circle cx="18" cy="14" r="1.4" fill="currentColor" stroke="none"/>`) },
    "Language Modelling": { color: "var(--series-5)", icon: I(`<path d="M3 7h9M3 12h6M3 17h8"/><path d="M15 9l5 3-5 3z" fill="currentColor" stroke="none"/>`) },
    "Transformer Architecture": { color: "var(--series-6)", icon: I(`<rect x="5" y="3" width="14" height="5" rx="1.4"/><rect x="5" y="10" width="14" height="5" rx="1.4"/><path d="M12 15v6M12 8v2"/><path d="M3 12.5h2M19 12.5h2"/><path d="M3 5.5h2"/>`) },
    "Attention & Long Context": { color: "var(--series-2)", icon: I(`<circle cx="4" cy="18" r="1.4" fill="currentColor" stroke="none"/><circle cx="10" cy="18" r="1.4" fill="currentColor" stroke="none"/><circle cx="16" cy="18" r="1.4" fill="currentColor" stroke="none"/><circle cx="21" cy="18" r="1.4"/><path d="M21 16.5C19 9 6 9 4 16.5"/><path d="M21 16.5C19.5 12 12 12 10 16.5"/><path d="M21 16.5c-1-2.5-3.5-2.5-5 0"/>`) },
    "Modern Architecture & Training": { color: "var(--series-7)", icon: I(`<rect x="3" y="3" width="7" height="7" rx="1.3"/><rect x="14" y="3" width="7" height="7" rx="1.3"/><rect x="3" y="14" width="7" height="7" rx="1.3"/><rect x="14" y="14" width="7" height="7" rx="1.3" fill="currentColor" stroke="none" opacity="0.45"/>`) },
    "Post-training & Alignment": { color: "var(--pastel-green)", icon: I(`<path d="M12 3 4 6v6c0 4.5 3.4 7.7 8 9 4.6-1.3 8-4.5 8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>`) },
    "Fine-tuning": { color: "var(--series-4)", icon: I(`<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>`) },
    "Inference & Serving": { color: "var(--series-1)", icon: I(`<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>`) },
    "Prompting & Context": { color: "var(--series-5)", icon: I(`<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9h8M8 12h5"/>`) },
    "LLM Case Studies": { color: "var(--series-6)", icon: I(`<path d="M4 4h12l4 4v12H4z"/><path d="M16 4v4h4"/><path d="M8 12h8M8 16h6"/>`) },
    "Multimodal Models": { color: "var(--series-3)", icon: I(`<rect x="3" y="4" width="18" height="13" rx="2"/><circle cx="8.5" cy="9" r="1.6"/><path d="M3 15l5-4 4 3 3-2 6 4"/><path d="M8 21h8"/>`) },
    "Tool Calling": { color: "var(--series-7)", icon: I(`<path d="M14.7 6.3a4 4 0 0 0-5.4 5.2L3 17.8V21h3.2l6.3-6.3a4 4 0 0 0 5.2-5.4l-2.6 2.6-2.4-.6-.6-2.4z"/>`) },
    "Retrieval-Augmented Generation": { color: "var(--series-2)", icon: I(`<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l6 6"/><path d="M8 9h5M8 12h4"/>`) },
    "Model Context Protocol": { color: "var(--series-5)", icon: I(`<circle cx="12" cy="12" r="2.4"/><circle cx="4.5" cy="5" r="1.8"/><circle cx="19.5" cy="5" r="1.8"/><circle cx="4.5" cy="19" r="1.8"/><circle cx="19.5" cy="19" r="1.8"/><path d="M6 6.3l4.2 4M18 6.3l-4.2 4M6 17.7l4.2-4M18 17.7l-4.2-4"/>`) },
    "AI Agents": { color: "var(--series-4)", icon: I(`<rect x="5" y="8" width="14" height="11" rx="3"/><path d="M12 4v4"/><circle cx="12" cy="3.3" r="1"/><circle cx="9.5" cy="13" r="1.2" fill="currentColor" stroke="none"/><circle cx="14.5" cy="13" r="1.2" fill="currentColor" stroke="none"/><path d="M2.5 12v3M21.5 12v3"/>`) },
    "Frameworks & Engineering": { color: "var(--series-6)", icon: I(`<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><path d="M10 6.5h4a3 3 0 0 1 3 3V14"/><path d="M14 17.5h-4a3 3 0 0 1-3-3V10"/>`) },
    "Evaluation": { color: "var(--series-1)", icon: I(`<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>`) },
    "Interpretability & Safety": { color: "var(--pastel-red)", icon: I(`<circle cx="11" cy="11" r="7"/><path d="M16 16l5 5"/><path d="M8 11h6M11 8v6"/>`) },
  };

  let active = null;
  let activeCleanup = null;
  // Section slug to reveal after the next algorithm render, set when a search
  // result points at a specific passage rather than the page as a whole.
  let pendingFocus = null;

  function register(algo) { registry.push(algo); }

  function byId(id) { return registry.find((a) => a.id === id); }

  // Sidebar groups start collapsed so the rail stays readable. Navigating to an
  // algorithm auto-opens its group, but that is only a default: the user can
  // collapse it again like any other, and every choice is remembered.
  const openGroups = (() => {
    try { return new Set(JSON.parse(localStorage.getItem("llm-open-groups") || "[]")); }
    catch (e) { return new Set(); }
  })();
  // Categories the user explicitly collapsed, so auto-open does not undo them.
  const closedGroups = new Set();

  function persistOpenGroups() {
    try { localStorage.setItem("llm-open-groups", JSON.stringify([...openGroups])); } catch (e) {}
  }

  function renderSidebar() {
    const nav = document.getElementById("sidebar-nav");
    MLU.clearNode(nav);
    const activeAlgo = active ? byId(active) : null;
    const activeCat = activeAlgo ? activeAlgo.category : null;

    for (const cat of order) {
      const items = registry.filter((a) => a.category === cat);
      if (!items.length) continue;
      const meta = CATEGORY_META[cat] || { color: "var(--text)", icon: "" };
      const isOpen = openGroups.has(cat) || (cat === activeCat && !closedGroups.has(cat));

      const group = document.createElement("div");
      group.className = "sidebar-group" + (isOpen ? " open" : "");
      group.style.setProperty("--cat-color", meta.color);

      const title = document.createElement("button");
      title.className = "sidebar-group-title";
      title.type = "button";
      title.setAttribute("aria-expanded", String(isOpen));
      title.innerHTML = `
        <span class="sg-icon">${meta.icon}</span>
        <span class="sg-label">${cat}</span>
        <span class="sg-count">${items.length}</span>
        <span class="sg-chevron" aria-hidden="true">›</span>`;
      title.onclick = () => {
        if (isOpen) { openGroups.delete(cat); closedGroups.add(cat); }
        else { openGroups.add(cat); closedGroups.delete(cat); }
        persistOpenGroups();
        renderSidebar();
      };
      group.appendChild(title);

      const body = document.createElement("div");
      body.className = "sidebar-group-body";
      for (const algo of items) {
        const item = document.createElement("div");
        item.className = "nav-item" + (algo.id === active ? " active" : "");
        item.tabIndex = 0;
        const nm = algo.name.split(" "), last = nm.pop();
        item.innerHTML = `<span class="name">${nm.length ? nm.join(" ") + " " : ""}<span class="nw">${last}${algo.isNew ? `<span class="new-dot" title="new"></span>` : ""}</span></span><span class="tag">${algo.tagline}</span>`;
        const go = () => { location.hash = "#/" + algo.id; };
        item.onclick = go;
        item.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } };
        body.appendChild(item);
      }
      group.appendChild(body);
      nav.appendChild(group);
    }
  }

  // ---- home: the launcher -------------------------------------------------
  const PATHS = [
    { name: "Zero to transformer", color: "var(--series-3)", cat: "Foundations", note: "From one neuron to a full transformer block predicting the next token.", ids: ["mlp-backprop", "softmax-ce", "tokenization", "embeddings", "ngram", "neural-lm", "multi-head-attention", "transformer-block"] },
    { name: "Inside a modern LLM", color: "var(--series-6)", cat: "Transformer Architecture", note: "The upgrades that separate 2017's transformer from today's frontier models.", ids: ["modern-block", "positional-encoding", "gqa-mla", "moe", "efficient-attention", "flash-attention", "scaling-laws", "case-studies"] },
    { name: "Base model to assistant", color: "var(--pastel-green)", cat: "Post-training & Alignment", note: "How raw next-token predictors become helpful, honest reasoning models.", ids: ["pretraining-data", "sft", "rlhf", "dpo", "grpo", "system1-system2"] },
    { name: "Shipping LLMs", color: "var(--series-1)", cat: "Inference & Serving", note: "Make it cheap, fast and yours: decoding, caching, quantising, adapting.", ids: ["decoding", "kv-cache", "quantization", "speculative-decoding", "serving", "lora"] },
    { name: "RAG engineer", color: "var(--series-2)", cat: "Retrieval-Augmented Generation", note: "Ground a model in your own documents, then prove it works.", ids: ["chunking", "hybrid-search", "vector-search", "reranking", "rag-pipeline", "advanced-rag", "rag-evals", "cag"] },
    { name: "Agent builder", color: "var(--series-4)", cat: "AI Agents", note: "Give a model tools, protocols, memory and a loop.", ids: ["prompting", "structured-output", "tool-calling", "mcp", "langgraph", "harness-engineering", "loop-engineering", "react-agent", "agent-patterns", "context-engineering"] },
    { name: "Trust & safety", color: "var(--pastel-red)", cat: "Interpretability & Safety", note: "Measure it, look inside it, and defend it.", ids: ["benchmarks", "llm-judge", "logit-lens", "sae-features", "hallucination", "prompt-injection"] },
  ];

  function recentList() {
    try { return JSON.parse(localStorage.getItem("llm-recent") || "[]").filter((id) => byId(id)); } catch (e) { return []; }
  }
  function pushRecent(id) {
    try {
      const r = [id, ...recentList().filter((x) => x !== id)].slice(0, 8);
      localStorage.setItem("llm-recent", JSON.stringify(r));
    } catch (e) {}
  }

  function navOrder() {
    const out = [];
    for (const cat of order) for (const a of registry) if (a.category === cat && a.kind !== "guide") out.push(a);
    return out;
  }

  const dots = (n, max = 3) => n == null ? `<span class="dots"><span class="off">–</span></span>` :
    `<span class="dots" title="${n} of ${max}">${"●".repeat(n)}<span class="off">${"●".repeat(max - n)}</span></span>`;

  // Topic atlas: traits live in MLExtras[id].traits =
  // { stage, year, level 1-3, math 1-3, prod 1-3, trend }
  function atlasRows(filter) {
    const X = window.MLExtras || {};
    return navOrder().map((a) => ({ a, t: (X[a.id] && X[a.id].traits) || {} }))
      .filter((r) => filter === "all" || (filter === "trending" ? r.t.trend : r.t.stage === filter));
  }

  function renderAtlas(el, state) {
    const rows = atlasRows(state.filter);
    const cols = [["name", "topic"], ["cat", "family"], ["stage", "stage"], ["year", "since"], ["level", "difficulty"], ["math", "maths"], ["prod", "used in production"], ["trend", "2026 trend"]];
    const val = (r, k) => k === "name" ? r.a.name : k === "cat" ? r.a.category : k === "stage" ? (r.t.stage || "") : k === "year" ? (parseInt(r.t.year) || 0) : r.t[k] == null ? -1 : typeof r.t[k] === "boolean" ? +r.t[k] : r.t[k];
    if (state.sort) rows.sort((p, q) => {
      const a = val(p, state.sort), b = val(q, state.sort);
      return (typeof a === "string" ? a.localeCompare(b) : b - a) * (state.dir || 1);
    });
    el.innerHTML = `<table class="cmp"><thead><tr>${cols.map(([k, t]) => `<th data-k="${k}" title="sort by ${t}">${t}${state.sort === k ? (state.dir > 0 ? " ↓" : " ↑") : ""}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>
        <td><a href="#/${r.a.id}">${r.a.name}</a></td>
        <td>${r.a.category}</td><td>${r.t.stage || "–"}</td><td>${r.t.year || "–"}</td>
        <td>${dots(r.t.level)}</td><td>${dots(r.t.math)}</td><td>${dots(r.t.prod)}</td>
        <td>${r.t.trend ? `<span class="pill good">trending</span>` : "–"}</td></tr>`).join("")}</tbody></table>`;
    el.querySelectorAll("th").forEach((th) => th.onclick = () => {
      const k = th.dataset.k;
      state.dir = state.sort === k ? -(state.dir || 1) : 1;
      state.sort = k;
      renderAtlas(el, state);
    });
  }

  // Hero: a landing-worthy toy decoder. A single-line context strip grows token
  // by token; soft attention arcs from the newest token fan back over the
  // context (with the classic sink on position 0), and a compact ranked
  // distribution below shows what was sampled. Fixed lanes + measured chips
  // keep every frame inside the card with no overlap or dead space.
  function heroAnimation(svgEl) {
    const W = 560, H = 352;
    const svg = d3.select(svgEl).attr("viewBox", `0 0 ${W} ${H}`).attr("preserveAspectRatio", "xMidYMid meet");
    svg.selectAll("*").remove();
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    // flat wash + faint grid so the card feels full, not empty
    svg.append("rect").attr("x", 0).attr("y", 0).attr("width", W).attr("height", H).attr("fill", "var(--accent)").attr("opacity", 0.05).attr("rx", 10);
    const grid = svg.append("g").attr("opacity", 0.5);
    for (let gx = 20; gx < W; gx += 28) grid.append("line").attr("x1", gx).attr("x2", gx).attr("y1", 0).attr("y2", H).attr("stroke", "var(--border-soft)").attr("stroke-width", 0.6).attr("opacity", 0.45);
    for (let gy = 20; gy < H; gy += 28) grid.append("line").attr("x1", 0).attr("x2", W).attr("y1", gy).attr("y2", gy).attr("stroke", "var(--border-soft)").attr("stroke-width", 0.6).attr("opacity", 0.45);
    // fixed lanes: title / tokens+arcs / distribution / footer
    const TITLE_Y = 28, TOK_Y = 88, ARC_BASE = TOK_Y, DIST_TOP = 176, ROW_H = 26;
    svg.append("text").attr("x", 20).attr("y", TITLE_Y - 12).style("font-family", "var(--mono)").style("font-size", "10px").style("letter-spacing", "1.5px").attr("fill", "var(--text-faint)").text("TOY DECODER · LIVE");
    svg.append("text").attr("x", W - 20).attr("y", TITLE_Y - 12).attr("text-anchor", "end").style("font-family", "var(--mono)").style("font-size", "10px").attr("fill", "var(--text-faint)").attr("class", "hero-step");
    svg.append("line").attr("x1", 20).attr("x2", W - 20).attr("y1", TITLE_Y - 2).attr("y2", TITLE_Y - 2).attr("stroke", "var(--border-soft)");
    svg.append("text").attr("x", 20).attr("y", DIST_TOP - 12).style("font-family", "var(--mono)").style("font-size", "10px").style("letter-spacing", "1px").attr("fill", "var(--text-faint)").attr("class", "hero-cap");
    svg.append("text").attr("x", 20).attr("y", H - 12).style("font-family", "var(--mono)").style("font-size", "10px").attr("fill", "var(--text-faint)").text("causal attention · softmax sampling · τ = 1.0");
    const arcG = svg.append("g"), tokG = svg.append("g"), barG = svg.append("g"), embG = svg.append("g");
    const SENTS = [
      ["<bos>", "The", " cat", " sat", " on", " the", " warm", " mat", "."],
      ["<bos>", "Attention", " is", " all", " you", " need", "."],
      ["<bos>", "Retrieve", " the", " facts", ",", " then", " answer", "."],
      ["<bos>", "Tokens", " become", " vectors", " become", " words", "."],
    ];
    const POOL = [" dog", " ran", " under", " a", " cold", " rug", " was", " not", " data", " first", " always", " and", " text", " model"];
    let alive = true, timer = null, si = 0;
    const chipW = (t) => t === "<bos>" ? 52 : Math.min(92, Math.max(44, t.replace(/^ /, "").length * 9.5 + 26));
    function layout(toks, upto) {
      // single centred row of the visible prefix; even spacing, never wraps
      const vis = toks.slice(0, upto);
      const ws = vis.map(chipW), gap = 7;
      const total = ws.reduce((a, b) => a + b, 0) + gap * (ws.length - 1);
      let x = Math.max(20, (W - total) / 2);
      return vis.map((t, i) => { const o = { x, y: TOK_Y, w: ws[i] }; x += ws[i] + gap; return o; });
    }
    function run() {
      if (!alive) return;
      const toks = SENTS[si % SENTS.length]; si++;
      tokG.selectAll("*").remove(); arcG.selectAll("*").remove(); barG.selectAll("*").remove(); embG.selectAll("*").remove();
      let k = 1, lastBars = null;
      function draw() {
        if (!alive) return;
        const pos = layout(toks, k);
        svg.select(".hero-step").text(`step ${k} / ${toks.length} · ctx ${k}`);
        // tokens
        const bind = tokG.selectAll("g.ht").data(toks.slice(0, k), (d, i) => i);
        bind.exit().remove();
        const en = bind.enter().append("g").attr("class", "ht").style("opacity", 0);
        en.append("rect").attr("height", 30).attr("rx", 8);
        en.append("text").attr("y", 19).attr("text-anchor", "middle").style("font-family", "var(--mono)").style("font-size", "12px");
        en.merge(bind)
          .attr("transform", (d, i) => `translate(${pos[i].x},${pos[i].y})`)
          .each(function (d, i) {
            const g = d3.select(this);
            g.select("rect").attr("width", pos[i].w)
              .attr("fill", i === k - 1 ? "color-mix(in srgb, var(--accent) 22%, var(--bg-inset))" : "var(--bg-inset)")
              .attr("stroke", i === k - 1 ? "var(--accent)" : "var(--border)").attr("stroke-width", i === k - 1 ? 1.8 : 1);
            g.select("text").attr("x", pos[i].w / 2)
              .attr("fill", d === "<bos>" ? "var(--text-faint)" : "var(--text)")
              .text(d === "<bos>" ? "⟨bos⟩" : d.replace(/^ /, "␣"));
          });
        en.transition().duration(reduced ? 0 : 280).style("opacity", 1);
        // embedding dots under each chip (vector hint)
        embG.selectAll("*").remove();
        pos.forEach((p, i) => {
          if (i === k - 1) return;
          for (let d = 0; d < 4; d++) embG.append("circle").attr("cx", p.x + 10 + d * 9).attr("cy", p.y + 36).attr("r", 2.1)
            .attr("fill", "var(--series-1)").attr("opacity", 0.22 + 0.16 * ((i * 5 + d * 3 + k) % 4));
        });
        // attention arcs: newest token fans back, sink on 0, decaying tail.
        // Lift stays inside the token lane so arcs never collide with the title.
        arcG.selectAll("*").remove();
        if (k > 1) {
          const q = k - 1, cx = pos[q].x + pos[q].w / 2;
          const raw = pos.map((_, j) => j === q ? 0 : j === 0 ? 1.1 : j === q - 1 ? 1.7 : Math.max(0.12, 1.0 - (q - j) * 0.34));
          const s = raw.reduce((a, b) => a + b, 0);
          raw.forEach((r, j) => {
            if (j === q || r <= 0) return;
            const wgt = r / s, x2 = pos[j].x + pos[j].w / 2;
            const span = Math.abs(cx - x2), lift = 14 + Math.min(30, span * 0.14);
            arcG.append("path").attr("d", `M${cx},${ARC_BASE} C${cx},${ARC_BASE - lift} ${x2},${ARC_BASE - lift} ${x2},${ARC_BASE}`)
              .attr("fill", "none").attr("stroke", j === 0 ? "var(--series-4)" : "var(--series-1)")
              .attr("stroke-width", 1 + wgt * 8).attr("stroke-opacity", 0.16 + wgt * 1.4).attr("stroke-linecap", "round");
            if (wgt > 0.15) arcG.append("circle").attr("cx", (cx + x2) / 2).attr("cy", ARC_BASE - lift).attr("r", 2.2).attr("fill", "var(--accent)").attr("opacity", 0.85);
          });
          // query pulse on newest chip
          arcG.append("circle").attr("cx", cx).attr("cy", ARC_BASE).attr("r", 3.2).attr("fill", "none").attr("stroke", "var(--accent)").attr("stroke-width", 1.4)
            .transition().duration(reduced ? 0 : 620).attr("r", 9).attr("opacity", 0).remove();
        }
        // distribution panel; the final frame keeps the last distribution
        // (dimmed) so the card never shows an empty box
        barG.selectAll("*").remove();
        const cap = svg.select(".hero-cap");
        const panelY = DIST_TOP, panelH = 4 * ROW_H + 14;
        barG.append("rect").attr("x", 14).attr("y", panelY - 6).attr("width", W - 28).attr("height", panelH).attr("rx", 10).attr("fill", "var(--bg-inset)").attr("stroke", "var(--border-soft)");
        const maxBW = W - 220;
        const paintRows = (items, dim) => {
          items.forEach((it, i) => {
            const y = panelY + 6 + i * ROW_H, bw = Math.max(26, it.p * maxBW * 1.55);
            const row = barG.append("g").attr("opacity", dim ? 0.45 : 1);
            row.append("text").attr("x", 118).attr("y", y + 13).attr("text-anchor", "end").style("font-family", "var(--mono)").style("font-size", "11px")
              .attr("fill", i === 0 ? "var(--text)" : "var(--text-faint)").attr("font-weight", i === 0 ? 700 : 400)
              .text((i === 0 ? "▸ " : "· ") + it.t.replace(/^ /, "␣"));
            row.append("rect").attr("x", 128).attr("y", y + 2).attr("width", maxBW).attr("height", 14).attr("rx", 7).attr("fill", "transparent").attr("stroke", "var(--border-soft)").attr("stroke-width", 0.7).attr("opacity", 0.7);
            row.append("rect").attr("x", 128).attr("y", y + 2).attr("height", 14).attr("rx", 7).attr("width", dim ? bw : 0)
              .attr("fill", i === 0 ? "var(--series-3)" : "var(--text-faint)").attr("opacity", i === 0 ? 0.95 : 0.35)
              .transition().duration(dim || reduced ? 0 : 380).attr("width", bw);
            row.append("text").attr("x", 134 + maxBW).attr("y", y + 13).style("font-family", "var(--mono)").style("font-size", "10.5px").attr("fill", i === 0 ? "var(--text)" : "var(--text-faint)").text((it.p * 100).toFixed(0) + "%");
            if (i === 0) row.append("circle").attr("cx", 128 + bw).attr("cy", y + 9).attr("r", 3).attr("fill", "var(--series-3)");
          });
        };
        if (k < toks.length) {
          const truth = toks[k];
          const others = POOL.filter((p) => p !== truth).slice((k * 3) % 9, (k * 3) % 9 + 3);
          const ps = [0.48 + ((k * 37) % 22) / 100, 0.17, 0.10, 0.055];
          const tot = ps.reduce((a, b) => a + b, 0);
          const items = [truth, ...others].map((t, i) => ({ t, p: ps[i] / tot }));
          lastBars = items;
          cap.text(`p( next | context )  →  sampled  "${truth.replace(/^ /, "")}"`);
          paintRows(items, false);
        } else if (lastBars) {
          cap.text("end of sequence  ·  new prompt next");
          paintRows(lastBars, true);
        } else cap.text("end of sequence  ·  new prompt next");
        k++;
        timer = setTimeout(k <= toks.length ? draw : run, reduced ? 1200 : k <= toks.length ? 1050 : 1800);
      }
      draw();
    }
    run();
    return () => { alive = false; clearTimeout(timer); };
  }

  const openCats = (() => {
    try { const v = JSON.parse(localStorage.getItem("llm-home-open") || "null"); if (Array.isArray(v)) return new Set(v); } catch (e) {}
    return new Set([order[0]]);
  })();
  function persistCats() { try { localStorage.setItem("llm-home-open", JSON.stringify([...openCats])); } catch (e) {} }

  function renderHome() {
    if (typeof activeCleanup === "function") { try { activeCleanup(); } catch (e) {} }
    activeCleanup = null;
    active = null;
    status({ algo: "home", phase: "", frame: "" });
    const main = document.getElementById("main");
    const algos = navOrder();
    const nCats = order.filter((c) => registry.some((a) => a.category === c)).length;
    const recent = recentList();
    const X = window.MLExtras || {};
    const nTrend = algos.filter((a) => X[a.id] && X[a.id].traits && X[a.id].traits.trend).length;
    main.innerHTML = `
      <div class="home-hero">
        <div>
          <div class="guide-kicker">AI-LLM Lab</div>
          <h1>How large language models work, built up from scratch.</h1>
          <p>Every lab is a small working model you can poke: a tokenizer that learns its merges, attention that computes real matrices, LoRA that trains a low-rank update, a RAG pipeline that ranks documents. Each run is recorded frame by frame so you can play, pause and scrub it; the architecture diagram lights up the active stage, the narration typesets the equation behind it, and a full reference sheet sits one tab away.</p>
          <div class="hero-stats">
            <div class="hero-stat"><b>${algos.length}</b><span>interactive labs</span></div>
            <div class="hero-stat"><b>${nCats}</b><span>families</span></div>
            <div class="hero-stat"><b>${nTrend}</b><span>2026 trend topics</span></div>
            <div class="hero-stat"><b>0</b><span>servers needed</span></div>
          </div>
          <div class="btn-row">
            <button class="primary" id="home-random">open a random lab</button>
            <button id="home-atlas">topic atlas ↓</button>
            <button id="home-keys">keyboard shortcuts</button>
          </div>
          <p class="note" style="margin-top:12px">Sister site: <a href="https://1mystic.github.io/ML-Algos/" target="_blank" rel="noopener">ML Explorer Lab</a> covers the classic algorithms (regression to GANs) in the same format.</p>
        </div>
        <div class="hero-viz"><svg id="hero-svg" role="img" aria-label="animated next-token generation with attention arcs"></svg><div class="hv-cap"><span class="hv-live"></span>live · a toy decoder writing one token at a time</div></div>
      </div>
      ${recent.length ? `<div class="home-section-title"><span>recently opened</span></div>
        <div class="recent-row">${recent.map((id) => `<a href="#/${id}">${byId(id).name}</a>`).join("")}</div>` : ""}
      <div class="home-section-title"><span>learning paths</span><span style="text-transform:none;letter-spacing:0">each path builds on the one before it</span></div>
      <div class="paths">${PATHS.map((p) => {
        const ids = p.ids.filter(byId);
        const icon = (CATEGORY_META[p.cat] || {}).icon || "";
        return `
        <div class="path-card" style="--pc:${p.color}">
          <div class="path-head"><span class="path-glyph">${icon}</span><div><h4>${p.name}</h4><p>${p.note}</p></div><span class="path-meta">${ids.length} steps</span></div>
          <ol class="path-steps">${ids.map((id, i) => `<li><a href="#/${id}"><span class="step-n">${i + 1}</span><span class="step-name">${byId(id).name}</span>${recent.includes(id) ? `<span class="step-seen">opened</span>` : ""}</a></li>`).join("")}</ol>
        </div>`;
      }).join("")}</div>
      <div class="home-section-title"><span>all labs by family</span><span style="text-transform:none;letter-spacing:0">click a family to expand it</span></div>
      <div class="cat-accordion" id="cat-accordion">
        ${order.map((cat, ci) => {
          const items = registry.filter((a) => a.category === cat);
          if (!items.length) return "";
          const meta = CATEGORY_META[cat] || { color: "var(--text)", icon: "" };
          const open = openCats.has(cat);
          const bodyId = "cat-body-" + ci;
          return `
          <div class="cat-row${open ? " open" : ""}" data-cat="${cat}" style="--cat-color:${meta.color}">
            <button class="cat-head" type="button" aria-expanded="${open}" aria-controls="${bodyId}">
              <span class="category-icon">${meta.icon}</span>
              <span class="cat-title"><b><span class="cat-num">${String(ci).padStart(2, "0")}</span> ${cat}</b><span>${items.length} lab${items.length > 1 ? "s" : ""}${items.some((a) => a.isNew) ? ` · ${items.filter((a) => a.isNew).length} trending` : ""}</span></span>
              <span class="cat-chips">${items.map((a) => `<span>${a.name.replace(/ \(.*\)/, "")}</span>`).join("")}</span>
              <span class="cat-chev" aria-hidden="true">›</span>
            </button>
            <div class="cat-body" id="${bodyId}"><div class="algo-grid">
              ${items.map((a) => `
                <div class="algo-row" data-id="${a.id}" tabindex="${open ? 0 : -1}" role="button">
                  <div class="algo-icon">${meta.icon}</div>
                  <div class="algo-info">
                    <div class="algo-name">${a.name}${a.isNew ? ` <span class="new-badge">2026</span>` : ""}</div>
                    <div class="algo-desc">${a.description}</div>
                  </div>
                </div>`).join("")}
            </div></div>
          </div>`;
        }).join("")}
      </div>
      <div class="home-section-title" id="atlas-anchor"><span>topic atlas</span>
        <div class="cmp-filter" id="atlas-filter">${["all", "foundations", "model", "training", "inference", "application", "evaluation", "trending"].map((f, i) => `<button data-f="${f}" class="${i ? "" : "on"}">${f}</button>`).join("")}</div></div>
      <div class="cmp-wrap" id="atlas"></div>
      <p class="note">Difficulty, maths and production ratings are rules of thumb, not measurements. Click a column to sort.</p>
    `;
    main.querySelectorAll(".algo-row").forEach((el) => {
      const go = () => { location.hash = "#/" + el.dataset.id; };
      el.onclick = go;
      el.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } };
    });
    main.querySelectorAll(".cat-row").forEach((row) => {
      const head = row.querySelector(".cat-head");
      head.onclick = () => {
        const open = !row.classList.contains("open");
        row.classList.toggle("open", open);
        head.setAttribute("aria-expanded", String(open));
        row.querySelectorAll(".algo-row").forEach((r) => (r.tabIndex = open ? 0 : -1));
        if (open) openCats.add(row.dataset.cat); else openCats.delete(row.dataset.cat);
        persistCats();
      };
    });
    const atlasState = { filter: "all", sort: null, dir: 1 };
    renderAtlas(document.getElementById("atlas"), atlasState);
    document.getElementById("atlas-filter").onclick = (e) => {
      const b = e.target.closest("button"); if (!b) return;
      atlasState.filter = b.dataset.f;
      document.querySelectorAll("#atlas-filter button").forEach((x) => x.classList.toggle("on", x === b));
      renderAtlas(document.getElementById("atlas"), atlasState);
    };
    document.getElementById("home-random").onclick = () => { location.hash = "#/" + algos[Math.floor(Math.random() * algos.length)].id; };
    document.getElementById("home-atlas").onclick = () => document.getElementById("atlas-anchor").scrollIntoView({ behavior: "smooth" });
    document.getElementById("home-keys").onclick = showKeys;
    activeCleanup = heroAnimation(document.getElementById("hero-svg"));
    renderSidebar();
  }

  // ---- status bar + keyboard help ------------------------------------------
  function status({ algo, phase, frame } = {}) {
    const set = (id, v) => { const el = document.getElementById(id); if (el && v != null) el.textContent = v; };
    set("sb-algo", algo);
    set("sb-phase", phase ? `phase: ${phase}` : "");
    set("sb-frame", frame ? `step ${frame}` : "");
  }

  function showKeys() {
    if (document.querySelector(".kb-overlay")) return;
    const ov = document.createElement("div");
    ov.className = "kb-overlay";
    ov.innerHTML = `<div class="kb-box" role="dialog" aria-label="keyboard shortcuts"><h3>Keyboard shortcuts</h3><table>
      <tr><td><kbd>space</kbd></td><td>play / pause the animation</td></tr>
      <tr><td><kbd>←</kbd> <kbd>→</kbd></td><td>step one frame back / forward</td></tr>
      <tr><td><kbd>Home</kbd> <kbd>End</kbd></td><td>jump to the first / last frame</td></tr>
      <tr><td><kbd>/</kbd> or <kbd>Ctrl</kbd> <kbd>K</kbd></td><td>search topics and concepts</td></tr>
      <tr><td><kbd>[</kbd> <kbd>]</kbd></td><td>previous / next lab</td></tr>
      <tr><td><kbd>L</kbd> <kbd>R</kbd></td><td>switch to the Lab / Reference tab</td></tr>
      <tr><td><kbd>B</kbd></td><td>collapse / expand the sidebar</td></tr>
      <tr><td><kbd>?</kbd></td><td>show this panel</td></tr></table>
      <div class="btn-row" style="margin-top:14px;justify-content:flex-end"><button class="primary" id="kb-close">close</button></div></div>`;
    document.body.appendChild(ov);
    const close = () => ov.remove();
    ov.onclick = (e) => { if (e.target === ov) close(); };
    ov.querySelector("#kb-close").onclick = close;
    ov.querySelector("#kb-close").focus();
    ov.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }

  const PRINT_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9V3h12v6"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="7" rx="1"/></svg>`;

  // Supplementary pages have no interactive demo, so they skip the tab bar and
  // render their prose straight into the reference container.
  function renderGuide(algo) {
    currentShowTab = null;
    const main = document.getElementById("main");
    main.innerHTML = `
      <div class="main-header">
        <h1>${algo.name}</h1>
        <p>${algo.description}</p>
      </div>
      <div class="guide-bar">
        <span class="guide-kicker">Supplementary guide</span>
        <button class="print-btn" id="print-btn" title="Print this guide (A4)">${PRINT_ICON} print</button>
      </div>
      <div id="tab-ref"></div>
    `;
    renderSidebar();
    renderGuideBody(document.getElementById("tab-ref"), algo.guide);
    const printBtn = document.getElementById("print-btn");
    if (printBtn) printBtn.onclick = () => window.print();
    applyPendingFocus();
  }

  function applyPendingFocus() {
    if (!pendingFocus) return;
    const target = pendingFocus;
    pendingFocus = null;
    const el = document.querySelector(`[data-section="${target}"]`);
    if (el) {
      el.scrollIntoView({ block: "start", behavior: "smooth" });
      el.classList.add("section-flash");
      setTimeout(() => el.classList.remove("section-flash"), 1600);
    }
  }

  function neighbours(id) {
    const list = navOrder();
    const i = list.findIndex((a) => a.id === id);
    if (i < 0) return {};
    return { prev: list[(i - 1 + list.length) % list.length], next: list[(i + 1) % list.length] };
  }

  function renderAlgo(id) {
    const algo = byId(id);
    if (!algo) { renderHome(); return; }
    if (typeof activeCleanup === "function") { try { activeCleanup(); } catch (e) {} }
    activeCleanup = null;
    active = id;
    pushRecent(id);
    status({ algo: algo.name, phase: "", frame: "" });
    if (algo.kind === "guide") { renderGuide(algo); return; }
    const { prev, next } = neighbours(id);
    const meta = CATEGORY_META[algo.category] || { color: "var(--text)" };
    const main = document.getElementById("main");
    main.innerHTML = `
      <div class="main-header algo-head" style="--cat-color:${meta.color}">
        <div class="algo-crumbs"><span class="crumb-cat">${algo.category}</span>${algo.isNew ? `<span class="new-badge">2026 trend</span>` : ""}</div>
        <h1>${algo.name}</h1>
        <p>${algo.description}</p>
      </div>
      <div class="tabs">
        <div class="tab active" data-tab="play" role="tab" tabindex="0">Lab</div>
        <div class="tab" data-tab="ref" role="tab" tabindex="0">Reference</div>
        <div class="tabs-right">
          ${prev ? `<a class="nav-arrow" href="#/${prev.id}" title="previous: ${prev.name} ([)">‹ ${prev.name}</a>` : ""}
          ${next ? `<a class="nav-arrow" href="#/${next.id}" title="next: ${next.name} (])">${next.name} ›</a>` : ""}
          <button class="print-btn" id="print-btn" title="Print the reference sheet (A4)">${PRINT_ICON} print</button>
        </div>
      </div>
      <div id="tab-play"></div>
      <div id="tab-ref" style="display:none"></div>
    `;
    renderSidebar();
    const desc = main.querySelector(".algo-head p");
    if (desc) { desc.title = "click to expand"; desc.onclick = () => { desc.classList.toggle("expanded"); desc.title = desc.classList.contains("expanded") ? "click to collapse" : "click to expand"; }; }
    const playRoot = document.getElementById("tab-play");
    try {
      const cleanup = algo.mount(playRoot, MLU);
      if (typeof cleanup === "function") activeCleanup = cleanup;
    } catch (e) {
      console.error(e);
      playRoot.innerHTML = `<div class="callout accent-red"><div class="callout-title">This lab failed to start</div><div class="callout-text">${String(e && e.message || e)}</div></div>`;
    }
    let refRendered = false;
    const renderRef = () => {
      if (refRendered || !algo.info) return;
      refRendered = true;
      renderInfo(document.getElementById("tab-ref"), algo.info, algo);
    };

    function showTab(which) {
      if (which === "ref") renderRef();
      main.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === which));
      document.getElementById("tab-play").style.display = which === "play" ? "" : "none";
      document.getElementById("tab-ref").style.display = which === "ref" ? "" : "none";
    }
    currentShowTab = showTab;

    main.querySelectorAll(".tab").forEach((tab) => {
      tab.onclick = () => showTab(tab.dataset.tab);
      tab.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); showTab(tab.dataset.tab); } };
    });

    const printBtn = document.getElementById("print-btn");
    if (printBtn) printBtn.onclick = () => { showTab("ref"); window.print(); };

    if (pendingFocus) { showTab("ref"); applyPendingFocus(); }
  }
  let currentShowTab = null;

  // ---- reference-tab rendering helpers -------------------------------------
  const list = (arr) => `<ul class="info-list">${arr.map((x) => `<li>${x}</li>`).join("")}</ul>`;

  // A titled full-width section of the reference page. Returns "" when the
  // section has no content, so every part of the schema below is optional and
  // algorithms can be migrated to the expanded format one at a time.
  // `slug` matches the SECTIONS keys below so a search hit can scroll here.
  function section(num, title, body, slug) {
    if (!body) return "";
    return `<section class="ref-section"${slug ? ` data-section="${slug}"` : ""}>
      <h2 class="ref-h2"><span class="ref-num">${num}</span>${title}</h2>
      ${body}
    </section>`;
  }

  // Generic table: headers + rows of cells. First column is emphasised.
  function table(headers, rows) {
    if (!rows || !rows.length) return "";
    return `<div class="hscroll"><table class="ref-table">
      <thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>`;
  }

  // Left-to-right flow of labelled boxes, used in place of a mermaid diagram
  // so the page keeps working with no extra dependency.
  function flow(nodes) {
    if (!nodes || !nodes.length) return "";
    return `<div class="flow">${nodes.map((n, i) => `
      ${i ? `<div class="flow-arrow" aria-hidden="true">→</div>` : ""}
      <div class="flow-node${n.accent ? " accent-" + n.accent : ""}">
        <div class="flow-label">${n.label}</div>
        ${n.note ? `<div class="flow-note">${n.note}</div>` : ""}
      </div>`).join("")}</div>`;
  }

  // Numbered derivation: each step is a formula with a short explanation.
  function steps(items) {
    if (!items || !items.length) return "";
    return `<div class="math-steps">${items.map((s, i) => `
      <div class="math-step">
        <div class="math-step-head"><span class="math-step-num">${i + 1}</span>${s.title}</div>
        ${s.formula ? `<p class="formula">${s.formula}</p>` : ""}
        ${s.note ? `<p class="math-step-note">${s.note}</p>` : ""}
      </div>`).join("")}</div>`;
  }

  // Examiner-style Q&A chain - the "why does that follow?" drill-down.
  function whyChain(items) {
    if (!items || !items.length) return "";
    return `<div class="why-chain">${items.map((qa) => `
      <div class="why-item">
        <div class="why-q">${qa.q}</div>
        <div class="why-a">${qa.a}</div>
      </div>`).join("")}</div>`;
  }

  // A decision chart: one question, several labelled outcomes. Outcomes wrap
  // onto their own rows on narrow screens rather than scrolling sideways.
  function branch(node) {
    if (!node) return "";
    return `<div class="branch">
      <div class="branch-q">${node.q}</div>
      <div class="branch-arms">${(node.arms || []).map((a) => `
        <div class="branch-arm${a.accent ? " accent-" + a.accent : ""}">
          <div class="branch-when">${a.when}</div>
          <div class="branch-then">${a.then}</div>
          ${a.note ? `<div class="branch-note">${a.note}</div>` : ""}
        </div>`).join("")}</div>
    </div>`;
  }

  // A phased pipeline: named stages, each holding an ordered list of steps.
  // Stages sit side by side on desktop and stack on mobile.
  function lanes(stages) {
    if (!stages || !stages.length) return "";
    return `<div class="lanes">${stages.map((s, i) => `
      <div class="lane${s.accent ? " accent-" + s.accent : ""}">
        <div class="lane-head"><span class="lane-num">${i + 1}</span>${s.name}</div>
        ${s.note ? `<div class="lane-note">${s.note}</div>` : ""}
        <ul class="lane-items">${(s.items || []).map((it) => `<li>${it}</li>`).join("")}</ul>
      </div>`).join("")}</div>`;
  }

  // A short highlighted aside, tinted green for guidance and red for warnings.
  function callout(c) {
    if (!c) return "";
    return `<div class="callout accent-${c.tone || "green"}">
      <div class="callout-title">${c.title}</div>
      <div class="callout-text">${c.text}</div>
    </div>`;
  }

  function codeBlock(src) {
    if (!src) return "";
    const esc = src.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return `<pre class="code-block"><code>${esc}</code></pre>`;
  }

  // Syntax-highlighted, titled code block with a copy button (highlight.js when loaded).
  function codePanel(c) {
    const esc = String(c.src).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return `<div class="code-panel"><div class="code-head"><span class="code-lang">${c.lang || "code"}</span>${c.title ? `<span class="code-title">${c.title}</span>` : ""}<button class="code-copy" type="button" aria-label="Copy code">copy</button></div><pre class="code-block hlc"><code class="language-${c.lang || "plaintext"}">${esc}</code></pre>${c.note ? `<div class="code-note">${c.note}</div>` : ""}</div>`;
  }
  function highlightIn(root) {
    if (!root || typeof hljs === "undefined") return;
    root.querySelectorAll("pre.code-block code").forEach((el) => {
      if (el.dataset.hl) return; el.dataset.hl = "1";
      try {
        if ([...el.classList].some((c) => c.startsWith("language-"))) hljs.highlightElement(el);
        else { const r = hljs.highlightAuto(el.textContent, ["python", "javascript", "typescript", "bash", "json", "yaml", "sql"]); el.innerHTML = r.value; el.classList.add("hljs", "language-" + (r.language || "plaintext")); }
      } catch (e) {}
    });
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest && e.target.closest(".code-copy"); if (!b) return;
    const code = b.closest(".code-panel").querySelector("code").textContent;
    const done = () => { b.textContent = "copied"; setTimeout(() => (b.textContent = "copy"), 1400); };
    try { navigator.clipboard.writeText(code).then(done, () => { selectText(b); }); } catch (err) { selectText(b); }
  });
  function selectText(b) { const r = document.createRange(); r.selectNodeContents(b.closest(".code-panel").querySelector("code")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = "selected"; }
  // Interview bank: each item {q, a, level, tags, follow: [..]} rendered as expandable cards.
  function interview(items) {
    if (!items || !items.length) return "";
    return `<div class="iv-list">${items.map((it, k) => `<details class="iv-item"${k === 0 ? " open" : ""}><summary><span class="iv-level iv-${(it.level || "core").replace(/\s+/g, "-")}">${it.level || "core"}</span><span class="iv-q">${it.q}</span>${(it.tags || []).map((t) => `<span class="iv-tag">${t}</span>`).join("")}</summary><div class="iv-a">${it.a}${it.follow && it.follow.length ? `<div class="iv-follow"><b>Likely follow-ups</b><ul>${it.follow.map((f) => `<li>${f}</li>`).join("")}</ul></div>` : ""}${it.red ? `<div class="iv-red"><b>Red flag answer</b> ${it.red}</div>` : ""}</div></details>`).join("")}<div class="iv-src">Compiled from questions reported in 2026 AI-engineer and LLM interview loops, e.g. <a href="https://prachub.com/resources/ai-engineer-interview-questions-2026-rag-agents-evals-and-production-systems" target="_blank" rel="noopener">PracHub</a>, <a href="https://www.techinterview.org/post/3233476821/what-llm-interviewers-ask-about-transformers/" target="_blank" rel="noopener">techinterview.org</a>, <a href="https://letsdatascience.com/blog/50-llm-and-ai-engineer-interview-questions-for-2026" target="_blank" rel="noopener">LetsDataScience</a>; answers written for this lab.</div></div>`;
  }

  // Guide pages describe their content as an ordered list of typed blocks, so a
  // page can mix prose, tables and diagrams without a fixed schema.
  function renderBlock(b) {
    if (typeof b === "string") return `<p class="guide-p">${b}</p>`;
    if (b.p) return `<p class="guide-p">${b.p}</p>`;
    if (b.list) return list(b.list);
    if (b.olist) return `<ol class="info-list">${b.olist.map((x) => `<li>${x}</li>`).join("")}</ol>`;
    if (b.table) return table(b.table.headers, b.table.rows);
    if (b.steps) return steps(b.steps);
    if (b.flow) return `<div class="flow-wrap">${b.title ? `<div class="flow-title">${b.title}</div>` : ""}${flow(b.flow)}</div>`;
    if (b.lanes) return lanes(b.lanes);
    if (b.branch) return branch(b.branch);
    if (b.callout) return callout(b.callout);
    if (b.qa) return whyChain(b.qa);
    if (b.code && typeof b.code === "object") return codePanel(b.code);
    if (b.codes) return `<div class="code-stack">${b.codes.map(codePanel).join("")}</div>`;
    if (b.diagram) return `<div class="ref-diagram hscroll">${typeof LLM !== "undefined" ? LLM.flowDiagram(b.diagram) : ""}${b.diagram.caption ? `<div class="flow-title" style="margin-top:6px">${b.diagram.caption}</div>` : ""}</div>`;
    if (b.h) return `<h3 class="ref-h3">${b.h}</h3>`;
    if (b.code) return codeBlock(b.code);
    if (b.cards) {
      return `<div class="info-grid">${b.cards.map((c) => `
        <div class="info-block${c.span ? " span2" : ""}">
          <h4>${c.name}</h4>
          ${c.list ? list(c.list) : `<p>${c.note}</p>`}
        </div>`).join("")}</div>`;
    }
    return "";
  }

  function renderGuideBody(container, guide) {
    let n = 0;
    container.innerHTML = (guide || []).map((sec) =>
      section(++n, sec.title, (sec.body || []).map(renderBlock).join(""), sec.slug)
    ).join("");
  }

  function renderInfo(container, info, algo) {
    const i = info;
    const X = (algo && window.MLExtras && MLExtras[algo.id]) || {};
    const tex = (src, d = true) => (typeof Lab !== "undefined" ? Lab.texHTML(src, d) : src);
    const num = (() => { let n = 0; return () => ++n; })();

    // 1 - Core concept: definition, intuition steps, real-world uses.
    const overview = `
      <div class="info-grid">
        ${i.intuition && i.intuition.definition ? `<div class="info-block span2 lede"><p>${i.intuition.definition}</p></div>` : ""}
        <div class="info-block"><h4>What it is</h4><p>${i.type}</p></div>
        <div class="info-block"><h4>Where it shows up</h4><p>${i.scenario}</p></div>
        <div class="info-block"><h4>Inputs</h4><p>${i.inputs}</p></div>
        <div class="info-block"><h4>Output</h4><p>${i.output}</p></div>
        ${i.intuition && i.intuition.steps ? `<div class="info-block"><h4>Core intuition</h4>${list(i.intuition.steps)}</div>` : ""}
        ${i.intuition && i.intuition.applications ? `<div class="info-block"><h4>Real-world applications</h4>${list(i.intuition.applications)}</div>` : ""}
      </div>`;

    const mathBody = [
      steps(i.math),
      i.pipeline ? `<div class="flow-wrap"><div class="flow-title">Pipeline</div>${flow(i.pipeline)}</div>` : "",
      !i.decisionFunction ? "" : `<div class="info-grid"><div class="info-block span2">
        <h4>Core mechanism</h4>
        <p class="formula">${i.decisionFunction.text}</p>
        <p>${i.decisionFunction.mechanism}</p>
        ${i.decisionFunction.plot ? `<div class="plot-slot" id="plot-decision"></div><div class="plot-caption">${i.decisionFunction.plot.caption || ""}</div>` : ""}
      </div></div>`,
    ].join("");

    const lossBody = [
      !i.lossFunction ? "" : `<div class="info-grid"><div class="info-block span2">
        <p class="formula">${i.lossFunction.text}</p>
        <p>${i.lossFunction.mechanism}</p>
        ${i.lossFunction.plot ? `<div class="plot-slot" id="plot-loss"></div><div class="plot-caption">${i.lossFunction.plot.caption || ""}</div>` : ""}
      </div></div>`,
      i.optimization ? steps(i.optimization) : "",
    ].join("");

    const eqBody = X.tex ? `<div class="eq-grid">${X.tex.map((e) => `
        <div class="eq-card"><div class="eq-name">${e.name}</div><div class="eq-body">${tex(e.tex)}</div>${e.note ? `<div class="eq-note">${e.note}</div>` : ""}</div>`).join("")}</div>` : "";
    const cx = X.complexity;
    const cxv = (v) => (/[\\^_]/.test(v) ? tex(v, false) : v);
    const cxBody = cx ? `<div class="cx-grid">
        ${cx.train ? `<div class="cx-card"><div class="cx-k">training time</div><div class="cx-v">${cxv(cx.train)}</div></div>` : ""}
        ${cx.predict ? `<div class="cx-card"><div class="cx-k">prediction time</div><div class="cx-v">${cxv(cx.predict)}</div></div>` : ""}
        ${cx.memory ? `<div class="cx-card"><div class="cx-k">memory</div><div class="cx-v">${cxv(cx.memory)}</div></div>` : ""}
      </div>${cx.note ? `<p class="guide-p">${cx.note}</p>` : ""}` : "";
    const histBody = X.history ? `<div class="timeline">${X.history.map((h) => `<div class="tl-item"><span class="tl-year">${h.year}</span>${h.text}</div>`).join("")}</div>` : "";
    const libBody = X.libraries ? table(["Library", "Entry point", "Notes"], X.libraries.map((l) => [l[0], `<span class="inline-formula">${l[1]}</span>`, l[2] || ""])) : "";
    const relBody = X.related ? `<div class="related-row">${X.related.filter((r) => byId(r.id || r)).map((r) => {
        const id = r.id || r; const a = byId(id);
        return `<a href="#/${id}" title="${(r.why || a.tagline).replace(/"/g, "&quot;")}">${a.name}${r.why ? ` <span style="color:var(--text-faint)">· ${r.why}</span>` : ""}</a>`;
      }).join("")}</div>` : "";

    container.innerHTML = [
      section(num(), "Core concept", overview, "concept"),
      eqBody ? section(num(), "Key equations, typeset", eqBody, "equations") : "",
      section(num(), "How it works: maths &amp; mechanism", mathBody, "math"),
      (i.lossFunction || i.optimization) ? section(num(), "Objective &amp; training", lossBody, "loss") : "",
      i.assumptions ? section(num(), "Key assumptions",
        table(["Assumption", "Why it matters", "How to check"], i.assumptions.map((a) => [a.name, a.why, a.check])), "assumptions") : "",
      i.regularization ? section(num(), "Variants &amp; extensions",
        table(["Variant", "Formula", "Effect"], i.regularization.map((r) => [r.name, `<span class="inline-formula">${r.formula}</span>`, r.note])), "regularization") : "",
      (i.hyperparameters || i.parameters) ? section(num(), "Knobs &amp; settings",
        i.hyperparameters
          ? table(["Setting", "Typical range", "Effect of increasing", "How to choose"],
              i.hyperparameters.map((h) => [h.name, `<span class="inline-formula">${h.range}</span>`, h.increasing, h.strategy]))
          : table(["Parameter", "Effect"], i.parameters.map((p) => [p.name, p.effect])), "hyperparameters") : "",
      (i.metrics || i.typicalUses || i.diagnostics) ? section(num(), "Evaluation &amp; diagnostics", `
        <div class="info-grid">
          ${i.metrics ? `<div class="info-block"><h4>How to measure it</h4>${list(i.metrics)}</div>` : ""}
          ${i.typicalUses ? `<div class="info-block"><h4>Typical uses</h4>${list(i.typicalUses)}</div>` : ""}
          ${i.diagnostics ? `<div class="info-block span2"><h4>Diagnostics</h4>${list(i.diagnostics)}</div>` : ""}
        </div>`, "evaluation") : "",
      (i.advantages || i.limitations) ? section(num(), "Advantages &amp; limitations", `
        <div class="pro-con">
          ${i.advantages ? `<div class="info-block pros"><h4>Advantages</h4>${list(i.advantages)}</div>` : ""}
          ${i.limitations ? `<div class="info-block cons"><h4>Limitations</h4>${list(i.limitations.map((l) => typeof l === "string" ? l : `${l.name} - ${l.note}${l.fix ? ` <i>Fix: ${l.fix}</i>` : ""}`))}</div>` : ""}
        </div>
        ${i.alternatives ? table(["Reach for instead", "When"], i.alternatives.map((a) => [a.name, a.when])) : ""}`, "proscons") : "",
      i.pitfalls ? section(num(), "Common pitfalls",
        table(["Pitfall", "Solution"], i.pitfalls.map((p) => [p.problem, p.solution])), "pitfalls") : "",
      i.workedExample ? section(num(), "Worked example - by hand", `
        <div class="info-grid"><div class="info-block span2 worked-example">
          <p><b>${i.workedExample.setup}</b></p>
          <ol class="info-list">${i.workedExample.steps.map((s) => `<li>${s}</li>`).join("")}</ol>
          <p class="formula">${i.workedExample.result}</p>
        </div></div>`, "worked") : "",
      (X.deep || []).map((d) => section(num(), d.title, (d.blocks || []).map(renderBlock).join(""), d.slug || "deep")).join(""),
      (i.quickRef || i.code) ? section(num(), "Quick reference", [
        i.quickRef ? table(["Component", "Formula"], i.quickRef.map((q) => [q.name, `<span class="inline-formula">${q.formula}</span>`])) : "",
        codeBlock(i.code),
      ].join(""), "quickref") : "",
      i.whyChain ? section(num(), "Why-chain - interview drill", whyChain(i.whyChain), "whychain") : "",
      interview(window.LLM_INTERVIEW && algo && LLM_INTERVIEW[algo.id]) ? section(num(), "Interview deep-dive: what 2026 loops actually ask", interview(LLM_INTERVIEW[algo.id]), "interview") : "",
      cxBody ? section(num(), "Complexity &amp; scaling", cxBody, "complexity") : "",
      histBody ? section(num(), "History &amp; key papers", histBody, "history") : "",
      libBody ? section(num(), "In the libraries", libBody, "libraries") : "",
      relBody ? section(num(), "Related labs", relBody, "related") : "",
    ].join("");

    highlightIn(container);
    if (i.decisionFunction && i.decisionFunction.plot) MLU.plotFn(container.querySelector("#plot-decision"), i.decisionFunction.plot);
    if (i.lossFunction && i.lossFunction.plot) MLU.plotFn(container.querySelector("#plot-loss"), i.lossFunction.plot);
  }

  function router() {
    const sidebar = document.getElementById("sidebar-nav");
    if (sidebar) sidebar.classList.remove("open"); // collapse the mobile drawer on navigation
    const hash = location.hash.replace(/^#\/?/, "");
    if (!hash) renderHome();
    else renderAlgo(hash);
    // Land at the top of the new page rather than inheriting the previous
    // route's offset. `.main` is the scroll container on desktop; the window
    // scrolls instead once the layout stacks on mobile.
    const main = document.getElementById("main");
    if (main) main.scrollTop = 0;
    window.scrollTo(0, 0);
  }

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} },
  };
  let sessionTheme = null;
  function currentTheme() {
    const stored = sessionTheme || store.get("llm-theme");
    if (stored) return stored;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function updateThemeToggleUI(theme) {
    const moon = document.getElementById("theme-icon-moon");
    const sun = document.getElementById("theme-icon-sun");
    const label = document.getElementById("theme-toggle-label");
    if (moon) moon.style.display = theme === "dark" ? "" : "none";
    if (sun) sun.style.display = theme === "dark" ? "none" : "";
    if (label) label.textContent = theme;
  }

  function applyTheme(theme) {
    sessionTheme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    store.set("llm-theme", theme);
    updateThemeToggleUI(theme);
    window.dispatchEvent(new Event("llm-theme"));
  }

  function initTheme() {
    updateThemeToggleUI(currentTheme());
    const stored = store.get("llm-theme");
    if (stored) document.documentElement.setAttribute("data-theme", stored);
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.addEventListener("click", () => applyTheme(currentTheme() === "dark" ? "light" : "dark"));
    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onChange = () => { if (!sessionTheme && !store.get("llm-theme")) { updateThemeToggleUI(currentTheme()); window.dispatchEvent(new Event("llm-theme")); } };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
    }
  }

  function initShortcuts() {
    document.addEventListener("keydown", (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      const typing = tag === "input" || tag === "textarea" || tag === "select" || e.target.isContentEditable;
      if ((e.ctrlKey || e.metaKey) && (e.key === "k" || e.key === "K")) {
        e.preventDefault();
        const inp = document.getElementById("search-input"); if (inp) inp.focus();
        return;
      }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "?") { e.preventDefault(); showKeys(); }
      else if (e.key === "[" || e.key === "]") {
        if (!active) return;
        const { prev, next } = neighbours(active);
        const t = e.key === "[" ? prev : next;
        if (t) location.hash = "#/" + t.id;
      } else if ((e.key === "l" || e.key === "L") && currentShowTab) currentShowTab("play");
      else if ((e.key === "r" || e.key === "R") && currentShowTab) currentShowTab("ref");
      else if (e.key === "b" || e.key === "B") toggleSide();
    });
  }

  // ---- header search --------------------------------------------------------
  // Two kinds of hit: the algorithm itself (name/tagline/category), and any
  // passage inside its reference page, so a concept or interview question can be
  // found without knowing which model it belongs to.

  // Where each indexed passage lives, mapped to the section slug it scrolls to.
  const SECTIONS = {
    concept:        { label: "Core concept",    slug: "concept" },
    math:           { label: "Mathematics",     slug: "math" },
    loss:           { label: "Loss & optim.",   slug: "loss" },
    assumptions:    { label: "Assumptions",     slug: "assumptions" },
    regularization: { label: "Regularization",  slug: "regularization" },
    hyperparameters:{ label: "Hyperparameters", slug: "hyperparameters" },
    evaluation:     { label: "Evaluation",      slug: "evaluation" },
    proscons:       { label: "Pros & cons",     slug: "proscons" },
    pitfalls:       { label: "Pitfalls",        slug: "pitfalls" },
    worked:         { label: "Worked example",  slug: "worked" },
    quickref:       { label: "Quick reference", slug: "quickref" },
    whychain:       { label: "Interview Q",     slug: "whychain" },
    interview:      { label: "Interview deep-dive", slug: "interview" },
    deep:           { label: "Guide",           slug: "deep" },
    equations:      { label: "Equations",       slug: "equations" },
    complexity:     { label: "Complexity",      slug: "complexity" },
    history:        { label: "History",         slug: "history" },
    libraries:      { label: "Libraries",       slug: "libraries" },
    related:        { label: "Related",         slug: "related" },
  };

  const strip = (s) => String(s).replace(/<[^>]*>/g, "");

  // Badge text for a hit. Algorithm pages use the fixed SECTIONS table; guide
  // pages label hits with their own section title.
  function sectionLabel(algo, slug) {
    if (algo.kind === "guide") {
      const sec = (algo.guide || []).find((s) => s.slug === slug);
      if (sec) return sec.title.replace(/&amp;/g, "&");
    }
    const dp = ((window.MLExtras && MLExtras[algo.id] && MLExtras[algo.id].deep) || []).find((d) => (d.slug || "deep") === slug);
    if (dp) return dp.title.replace(/&amp;/g, "&");
    return SECTIONS[slug] ? SECTIONS[slug].label : slug;
  }

  // Flattens one algorithm's info into { section, text } passages. Built once,
  // lazily, because every algorithm file must have registered first.
  function buildEntries(a) {
    const i = a.info || {};
    const out = [];
    const push = (sec, text) => { if (text) out.push({ section: sec, text: strip(text) }); };
    const pushAll = (sec, arr, fn) => (arr || []).forEach((x) => push(sec, fn(x)));

    // Guide pages carry typed blocks instead of the algorithm schema; index each
    // block against its own section so hits scroll to the right place.
    if (a.kind === "guide") {
      for (const sec of a.guide || []) {
        const s = sec.slug;
        for (const b of sec.body || []) {
          if (typeof b === "string") { push(s, b); continue; }
          if (b.p) push(s, b.p);
          if (b.list) b.list.forEach((x) => push(s, x));
          if (b.olist) b.olist.forEach((x) => push(s, x));
          if (b.table) b.table.rows.forEach((r) => push(s, r.join(" - ")));
          if (b.steps) b.steps.forEach((x) => push(s, `${x.title}: ${x.formula || ""} ${x.note || ""}`));
          if (b.flow) b.flow.forEach((x) => push(s, `${x.label} ${x.note || ""}`));
          if (b.lanes) b.lanes.forEach((l) => { push(s, `${l.name}: ${l.note || ""}`); (l.items || []).forEach((it) => push(s, it)); });
          if (b.branch) { push(s, b.branch.q); (b.branch.arms || []).forEach((x) => push(s, `${x.when}: ${x.then} ${x.note || ""}`)); }
          if (b.callout) push(s, `${b.callout.title}: ${b.callout.text}`);
          if (b.qa) b.qa.forEach((qa) => { push(s, qa.q); push(s, `${qa.q} ${qa.a}`); });
          if (b.cards) b.cards.forEach((c) => push(s, `${c.name}: ${c.note || (c.list || []).join(" ")}`));
          if (b.code) push(s, b.code);
        }
      }
      // Attribute the page summary to the first section, since guides have no
      // fixed "concept" anchor to scroll to.
      const first = (a.guide || [])[0];
      if (first) push(first.slug, a.description);
      return out;
    }

    if (i.intuition) {
      push("concept", i.intuition.definition);
      pushAll("concept", i.intuition.steps, (s) => s);
      pushAll("concept", i.intuition.applications, (s) => s);
    }
    push("concept", i.type); push("concept", i.scenario);
    push("concept", i.inputs); push("concept", i.output);

    pushAll("math", i.math, (m) => `${m.title}: ${m.formula || ""} ${m.note || ""}`);
    pushAll("math", i.pipeline, (p) => `${p.label} ${p.note || ""}`);
    if (i.decisionFunction) push("math", `${i.decisionFunction.text} ${i.decisionFunction.mechanism}`);
    if (i.lossFunction) push("loss", `${i.lossFunction.text} ${i.lossFunction.mechanism}`);
    pushAll("loss", i.optimization, (o) => `${o.title}: ${o.formula || ""} ${o.note || ""}`);

    pushAll("assumptions", i.assumptions, (x) => `${x.name}: ${x.why} ${x.check}`);
    pushAll("regularization", i.regularization, (x) => `${x.name}: ${x.formula} ${x.note}`);
    pushAll("hyperparameters", i.hyperparameters, (h) => `${h.name} (${h.range}): ${h.increasing} ${h.strategy}`);
    pushAll("hyperparameters", i.parameters, (p) => `${p.name}: ${p.effect}`);

    pushAll("evaluation", i.metrics, (s) => s);
    pushAll("evaluation", i.typicalUses, (s) => s);
    pushAll("evaluation", i.diagnostics, (s) => s);

    pushAll("proscons", i.advantages, (s) => s);
    pushAll("proscons", i.limitations, (l) => typeof l === "string" ? l : `${l.name}: ${l.note} ${l.fix || ""}`);
    pushAll("proscons", i.alternatives, (x) => `${x.name}: ${x.when}`);

    pushAll("pitfalls", i.pitfalls, (p) => `${p.problem} -> ${p.solution}`);
    pushAll("quickref", i.quickRef, (q) => `${q.name}: ${q.formula}`);
    push("quickref", i.code);

    if (i.workedExample) {
      push("worked", i.workedExample.setup);
      pushAll("worked", i.workedExample.steps, (s) => s);
    }
    // Indexed as question and answer separately so a question-shaped query
    // matches the question text directly.
    (i.whyChain || []).forEach((qa) => { push("whychain", qa.q); push("whychain", `${qa.q} ${qa.a}`); });
    ((window.LLM_INTERVIEW && LLM_INTERVIEW[a.id]) || []).forEach((qa) => { push("interview", qa.q); push("interview", `${qa.q} ${qa.a}`); });
    ((window.MLExtras && MLExtras[a.id] && MLExtras[a.id].deep) || []).forEach((d) => { push(d.slug || "deep", d.title); (d.blocks || []).forEach((b) => { if (typeof b === "string") push(d.slug || "deep", b); else if (b.p) push(d.slug || "deep", b.p); else if (b.h) push(d.slug || "deep", b.h); else if (b.code && b.code.title) push(d.slug || "deep", b.code.title); else if (b.table) b.table.rows.forEach((r) => push(d.slug || "deep", r.join(" "))); }); });

    const X = (window.MLExtras && MLExtras[a.id]) || {};
    pushAll("equations", X.tex, (e) => `${e.name}: ${e.note || ""}`);
    if (X.complexity) push("complexity", `training ${X.complexity.train || ""} prediction ${X.complexity.predict || ""} memory ${X.complexity.memory || ""} ${X.complexity.note || ""}`);
    pushAll("history", X.history, (h) => `${h.year} ${h.text}`);
    pushAll("libraries", X.libraries, (l) => l.join(" "));
    return out;
  }

  let searchIndex = null;
  function getIndex() {
    if (!searchIndex) {
      searchIndex = registry.map((a) => ({ algo: a, entries: buildEntries(a) }));
    }
    return searchIndex;
  }

  // Dropped before matching so a typed-out question ("why does L1 produce
  // sparse weights") is judged on its content words, not its grammar.
  const STOPWORDS = new Set(["a","an","the","is","are","was","were","be","do","does","did","of","to","in","on","for","and","or","with","that","this","it","its","as","at","by","from","how","what","why","when","which","who","i","you","we","my","me","can","could","should","would","if","not","no","vs","versus"]);

  function queryTerms(q) {
    const raw = q.split(/\s+/).filter(Boolean);
    const kept = raw.filter((t) => !STOPWORDS.has(t) && t.length > 1);
    return kept.length ? kept : raw;   // an all-stopword query still searches
  }

  // How many of the terms appear in the text.
  function termHits(text, terms) {
    let n = 0;
    for (const t of terms) if (text.includes(t)) n++;
    return n;
  }

  // Rarity weight per term, so a distinctive word ("l1", "hessian") outranks a
  // ubiquitous one ("sparse", "model") when results have to be relaxed.
  function termWeights(terms) {
    const idx = getIndex();
    const w = new Map();
    for (const t of terms) {
      let df = 0;
      for (const { algo, entries } of idx) {
        const inAlgo = algo.name.toLowerCase().includes(t) || entries.some((e) => e.text.toLowerCase().includes(t));
        if (inAlgo) df++;
      }
      w.set(t, 1 / Math.log(1 + Math.max(df, 1)));
    }
    return w;
  }

  function weightedScore(text, terms, weights) {
    let s = 0;
    for (const t of terms) if (text.includes(t)) s += weights.get(t) || 0;
    return s;
  }

  // Returns [{ algo, score, hits: [{section, text}] }], best algorithm first.
  // Long natural-language queries rarely match every word, so a majority is
  // enough; if even that finds nothing, relax until something surfaces rather
  // than dead-ending on a phrasing the notes happen to word differently.
  function searchAll(query) {
    const q = query.trim().toLowerCase();
    if (q.length < 2) return [];
    const terms = queryTerms(q);
    const strict = terms.length <= 2 ? terms.length : Math.ceil(terms.length * 0.6);
    const weights = termWeights(terms);
    for (let need = strict; need >= 1; need--) {
      const found = searchPass(q, terms, need, weights);
      if (found.length) return found;
    }
    return [];
  }

  function searchPass(q, terms, need, weights) {
    const results = [];

    for (const { algo, entries } of getIndex()) {
      const name = algo.name.toLowerCase();
      const meta = `${name} ${algo.tagline} ${algo.category} ${algo.description}`.toLowerCase();

      // Algorithm-level relevance: a name prefix beats a name substring, which
      // beats a mention anywhere in the summary text.
      let score = 100;
      if (name.startsWith(q)) score = 0;
      else if (name.includes(q)) score = 1;
      else if (termHits(meta, terms) === terms.length) score = 2;

      // Content-level relevance: term coverage, weighted so rare terms dominate.
      const scoredHits = [];
      for (const e of entries) {
        const low = e.text.toLowerCase();
        const n = termHits(low, terms);
        if (n < need) continue;
        // Prefer a passage containing the query verbatim.
        const exact = low.includes(q) ? 1 : 0;
        scoredHits.push({ entry: e, n, exact, w: weightedScore(low, terms, weights) });
      }
      scoredHits.sort((x, y) => y.exact - x.exact || y.w - x.w || y.n - x.n);
      const hits = scoredHits.slice(0, 4).map((h) => h.entry);
      const best = scoredHits.length ? scoredHits[0].w : 0;

      if (score === 100 && !hits.length) continue;
      // An algorithm with content hits but no name match still ranks below
      // direct name matches, and above nothing.
      if (score === 100) score = 3;
      results.push({ algo, score, hits, hitCount: hits.length, best });
    }

    return results
      .sort((x, y) => x.score - y.score || y.best - x.best || y.hitCount - x.hitCount
                      || x.algo.name.localeCompare(y.algo.name))
      .slice(0, 6);
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // Marks every query term, so a multi-word query lights up each word it hit.
  function highlight(text, query) {
    const safe = escapeHtml(text);
    const terms = queryTerms(query.trim().toLowerCase())
      .filter(Boolean)
      .sort((a, b) => b.length - a.length)          // longest first, so nesting cannot occur
      .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!terms.length) return safe;
    return safe.replace(new RegExp(`(${terms.join("|")})`, "gi"), "<mark>$1</mark>");
  }

  // Trims a long passage to a window around the earliest matching term, so the
  // reason the result matched is actually visible in the snippet.
  function snippet(text, query, width = 130) {
    const low = text.toLowerCase();
    const q = query.trim().toLowerCase();
    let i = low.indexOf(q);                          // whole phrase if present
    if (i === -1) {
      for (const t of queryTerms(q)) {
        const at = low.indexOf(t);
        if (at !== -1 && (i === -1 || at < i)) i = at;
      }
    }
    if (i === -1) {
      return highlight(text.slice(0, width) + (text.length > width ? "…" : ""), query);
    }
    const start = Math.max(0, i - Math.floor(width / 3));
    const end = Math.min(text.length, start + width);
    const cut = (start > 0 ? "…" : "") + text.slice(start, end) + (end < text.length ? "…" : "");
    return highlight(cut, query);
  }

  function initSearch() {
    const box = document.getElementById("search");
    const input = document.getElementById("search-input");
    const panel = document.getElementById("search-results");
    if (!box || !input || !panel) return;

    // Flat list of selectable rows, in DOM order, so the arrow keys can walk
    // across group boundaries. Each row is { algo, section? }.
    let rows = [];
    let cursor = -1;

    function close() {
      panel.hidden = true;
      input.setAttribute("aria-expanded", "false");
      cursor = -1;
    }

    function go(row) {
      if (!row) return;
      pendingFocus = row.section || null;
      const sameAlgo = active === row.algo.id;
      location.hash = "#/" + row.algo.id;
      // hashchange does not fire when the hash is unchanged, so re-route by hand.
      if (sameAlgo) router();
      input.value = "";
      close();
      input.blur();
    }

    function paint() {
      const els = panel.querySelectorAll(".search-item");
      els.forEach((el, i) => el.classList.toggle("active", i === cursor));
      if (cursor >= 0 && els[cursor]) els[cursor].scrollIntoView({ block: "nearest" });
    }

    function render() {
      const q = input.value;
      cursor = -1;
      rows = [];
      if (q.trim().length < 2) { close(); return; }

      const results = searchAll(q);

      if (!results.length) {
        panel.innerHTML = `<div class="search-empty">Nothing matches “${escapeHtml(q)}”</div>`;
      } else {
        panel.innerHTML = results.map((r) => {
          const meta = CATEGORY_META[r.algo.category] || { color: "var(--text)", icon: "" };
          // The group header itself is a row: it opens the algorithm page.
          rows.push({ algo: r.algo });
          const head = `<div class="search-group-head">
              <span class="search-item-icon">${meta.icon}</span>
              <span class="search-group-name">${highlight(r.algo.name, q)}</span>
              <span class="search-group-cat">${escapeHtml(r.algo.category)}</span>
            </div>`;
          const openRow = `<div class="search-item search-item-open" role="option">
              <span class="search-badge">Open</span>
              <span class="search-item-text"><span class="search-item-meta">${escapeHtml(r.algo.tagline)}</span></span>
            </div>`;
          const hitRows = r.hits.map((h) => {
            rows.push({ algo: r.algo, section: h.section });
            return `<div class="search-item" role="option">
              <span class="search-badge">${escapeHtml(sectionLabel(r.algo, h.section))}</span>
              <span class="search-item-text"><span class="search-item-snippet">${snippet(h.text, q)}</span></span>
            </div>`;
          }).join("");
          return `<div class="search-group" style="--cat-color:${meta.color}">${head}${openRow}${hitRows}</div>`;
        }).join("");

        panel.querySelectorAll(".search-item").forEach((el, i) => {
          el.onmousedown = (e) => { e.preventDefault(); go(rows[i]); };
          el.onmouseenter = () => { cursor = i; paint(); };
        });
        panel.querySelectorAll(".search-group-head").forEach((el) => {
          el.onmousedown = (e) => {
            e.preventDefault();
            const g = el.parentElement;
            const idx = [...panel.querySelectorAll(".search-item")].indexOf(g.querySelector(".search-item"));
            go(rows[idx]);
          };
        });
      }
      panel.hidden = false;
      input.setAttribute("aria-expanded", "true");
    }

    input.addEventListener("input", render);
    input.addEventListener("focus", () => { if (input.value.trim()) render(); });
    input.addEventListener("blur", () => setTimeout(close, 120));

    input.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { input.value = ""; close(); input.blur(); return; }
      if (panel.hidden || !rows.length) return;
      if (e.key === "ArrowDown") { e.preventDefault(); cursor = (cursor + 1) % rows.length; paint(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); cursor = (cursor - 1 + rows.length) % rows.length; paint(); }
      else if (e.key === "Enter") { e.preventDefault(); go(rows[cursor >= 0 ? cursor : 0]); }
    });

    // "/" focuses the box from anywhere, as long as you are not already typing.
    document.addEventListener("keydown", (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      if (e.key === "/" && tag !== "input" && tag !== "textarea" && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        input.focus();
      }
    });
  }

  function initMobileNav() {
    const btn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar-nav");
    if (btn && sidebar) btn.addEventListener("click", () => sidebar.classList.toggle("open"));
    const st = document.getElementById("side-toggle");
    if (st) st.addEventListener("click", toggleSide);
    if (store.get("llm-side") === "collapsed") setSide(true, false);
  }
  function setSide(collapsed, persist = true) {
    document.body.classList.toggle("side-collapsed", collapsed);
    const st = document.getElementById("side-toggle");
    if (st) { st.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar"); st.title = (collapsed ? "expand" : "collapse") + " sidebar (B)"; st.setAttribute("aria-pressed", String(collapsed)); }
    if (persist) store.set("llm-side", collapsed ? "collapsed" : "open");
    // the stage refits once the width transition settles
    setTimeout(() => window.dispatchEvent(new Event("resize")), 240);
  }
  function toggleSide() { setSide(!document.body.classList.contains("side-collapsed")); }

  function init() {
    initTheme();
    initShortcuts();
    initSearch();
    initMobileNav();
    window.addEventListener("hashchange", router);
    router();
  }

  // `registry` and `renderInfo` are exposed so the reference pages can be
  // rendered headlessly and checked for gaps without a browser.
  return { register, init, registry, renderInfo, renderGuideBody, searchAll, status, byId };
})();
