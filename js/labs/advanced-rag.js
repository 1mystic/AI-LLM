(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = LLM.DOCS, IDS = DOCS.map((d) => d.id);
  const B = LLM.bm25(DOCS);
  const hybrid = (q) => { const br = LLM.rankOf(B.score(q), { positive: true }).rank, dr = LLM.rankOf(LLM.denseScores(DOCS, q)).rank; return LLM.rankOf(LLM.rrf([br, dr], IDS)); };
  const doc = (id) => DOCS.find((d) => d.id === id);
  // ---- knowledge graph (entities hand-extracted from the 12 articles, as an LLM extractor would)
  const ENT = [
    ["NB-220X", "product", ["D4"]], ["NB-410T", "product", ["D5"]], ["battery", "part", ["D1", "D3", "D4", "D5", "D8"]], ["motor", "part", ["D1", "D4", "D5", "D7"]],
    ["warranty", "policy", ["D1"]], ["refund", "policy", ["D2"]], ["E07", "error", ["D7"]], ["E12", "error", ["D8"]], ["service centre", "place", ["D7", "D9"]],
    ["Bengaluru", "place", ["D6", "D9"]], ["shipping", "policy", ["D6"]], ["SafeRide", "org", ["D10"]], ["trade-in", "policy", ["D11"]], ["helmet", "part", ["D12"]], ["licence rules", "policy", ["D12"]],
  ];
  const REL = [["NB-220X", "battery", "has 504Wh"], ["NB-410T", "battery", "has 720Wh"], ["NB-220X", "motor", "250W hub"], ["NB-410T", "motor", "85Nm mid-drive"], ["E07", "motor", "over-temperature of"], ["E07", "service centre", "if repeated → book"], ["E12", "battery", "communication fault"], ["warranty", "motor", "covers 2 yrs"], ["warranty", "battery", "covers 2 yrs"], ["service centre", "Bengaluru", "located in (Mon-Sat 9-7)"], ["shipping", "Bengaluru", "3-5 days to"], ["SafeRide", "NB-220X", "insures"], ["licence rules", "motor", "≤250W exempt"], ["refund", "shipping", "after warehouse receipt"], ["trade-in", "refund", "credit not cash"]];
  const COMM = [{ name: "Products & hardware", ents: ["NB-220X", "NB-410T", "battery", "motor", "helmet"], c: 0, summary: "Two models (commuter NB-220X, trekking NB-410T) differing in motor type, battery size and range; battery care and safety gear." }, { name: "Faults & service", ents: ["E07", "E12", "service centre", "Bengaluru"], c: 2, summary: "Error codes map to motor overheating (E07) and battery communication faults (E12); recurring faults lead to service-centre bookings." }, { name: "Money & policy", ents: ["warranty", "refund", "shipping", "SafeRide", "trade-in", "licence rules"], c: 4, summary: "Warranty terms, 30-day refunds, shipping fees, third-party insurance (SafeRide), trade-in credit and Indian e-bike rules." }];
  const POS = { "NB-220X": [120, 70], "NB-410T": [120, 190], battery: [250, 100], motor: [250, 190], helmet: [60, 130], E07: [400, 210], E12: [390, 60], "service centre": [520, 230], Bengaluru: [620, 160], warranty: [380, 140], refund: [470, 40], shipping: [590, 70], SafeRide: [40, 30], "trade-in": [560, 300], "licence rules": [200, 290] };

  const MODES = {
    hyde: { name: "query rewriting & HyDE", c: 0 },
    multi: { name: "multi-query + fusion", c: 4 },
    graph: { name: "GraphRAG (entities & communities)", c: 2 },
    agentic: { name: "agentic RAG (retrieve → judge → retry)", c: 3 },
    mm: { name: "multimodal RAG (page images, ColPali)", c: 5 },
  };
  function buildFrames(P) {
    const F = [];
    if (P.mode === "hyde") {
      const q = "Who pays out if my bike is stolen?", g = "D10";
      const r0 = hybrid(q), rw = "Which insurance covers bike theft, and who handles theft claims?", r1 = hybrid(rw);
      const hyde = "If your e-bike is stolen, theft cover from an insurance partner pays out. Claims are filed with the insurer.", r2 = hybrid(hyde);
      F.push({ phase: "q", major: true, title: `Original query: gold ${g} at #${r0.rank[g]}`, text: "Users phrase questions in their own words; documents use the company's words. “Pays out … stolen” shares almost nothing with “Theft and accident cover … claims are filed with SafeRide”.", tex: "", st: { view: "rank", q, r: r0, g } });
      F.push({ phase: "rewrite", major: true, title: `Rewrite with an LLM: gold at #${r1.rank[g]}`, text: "Ask a small model to restate the question in explicit, document-like terms (expand synonyms, resolve pronouns, add the product name from chat history).", tex: "q'=\\text{LLM}_{\\text{rewrite}}(q,\\text{history})", st: { view: "rank", q: rw, r: r1, g, note: "rewritten" } });
      F.push({ phase: "rewrite", title: `HyDE: embed a hypothetical answer instead: gold at #${r2.rank[g]}`, text: "Hypothetical Document Embeddings (Gao et al., 2022): let the LLM write a fake answer, then search with it. Answers look like documents, so they land near the real one, even if the fake contains wrong details (the details are never shown to the user).", tex: "\\hat d=\\text{LLM}(\\text{“write a passage answering } q\\text{”}),\\ \\ \\text{search with } f(\\hat d)", st: { view: "rank", q: hyde, r: r2, g, note: "hypothetical answer" } });
    } else if (P.mode === "multi") {
      const q = "Battery not detected by the bike, what should I do?", g = "D8";
      const qs = [q, "battery connection fault error", "bike does not recognise the battery", "battery contacts problem"];
      const rs = qs.map(hybrid);
      const fused = LLM.rankOf(LLM.rrf(rs.map((r) => r.rank), IDS));
      rs.forEach((r, i) => F.push({ phase: i ? "multi" : "q", major: i < 2, title: i ? `Variant ${i}: “${qs[i]}” → gold at #${r.rank[g]}` : `Original: gold ${g} at #${r.rank[g]}`, text: i ? "An LLM generates several reformulations, each retrieving a slightly different set." : "One phrasing, one shot at retrieval.", tex: "", st: { view: "rank", q: qs[i], r, g } }));
      F.push({ phase: "fuse", major: true, title: `Fuse all ${qs.length} result lists with RRF → gold at #${fused.rank[g]}`, text: "Documents that keep appearing across phrasings rise; one-off matches sink. Cost: several retrievals (cheap) and one extra LLM call to write the variants.", tex: "\\text{RRF}(d)=\\sum_{i}\\frac1{60+\\text{rank}_i(d)}", st: { view: "rank", q: "(fused)", r: fused, g } });
    } else if (P.mode === "graph") {
      const q = "My NB-220X keeps showing E07. Where and when can I get it fixed?";
      F.push({ phase: "index", major: true, title: "Indexing: extract entities and relations into a graph", text: "An LLM reads every chunk and emits (entity, relation, entity) triples. The graph links facts that live in different documents: E07 → service centre (D7) and service centre → Bengaluru hours (D9).", tex: "G=(V,E),\\ (h,r,t)\\leftarrow\\text{LLM}_{\\text{extract}}(\\text{chunk})", st: { view: "graph" } });
      F.push({ phase: "index", title: "Cluster into communities and pre-write summaries", text: "Community detection (Leiden in Microsoft's GraphRAG) groups densely linked entities; an LLM writes a summary per community. These summaries answer global “what is this corpus about?” questions that no single chunk can.", tex: "", st: { view: "graph", comm: true } });
      F.push({ phase: "local", major: true, title: "Local search: link query entities, walk the graph", text: `Query: “${q}”. Entity linking finds NB-220X and E07. Following edges: E07 → (if repeated → book) → service centre → (located in) → Bengaluru. Plain top-k vector search tends to return only the E07 article: the opening hours sit in a different document that shares no words with the question.`, tex: "\\text{context}=\\bigcup_{v\\in\\text{path}}\\text{chunks}(v)", st: { view: "graph", path: ["NB-220X", "motor", "E07", "service centre", "Bengaluru"] } });
      F.push({ phase: "global", major: true, title: "Global search: map-reduce over community summaries", text: "“What topics does the help centre cover?” Each community summary is answered in parallel (map), then combined (reduce). Expensive to index (LLM calls per chunk), but uniquely good at sense-making questions over a whole corpus.", tex: "", st: { view: "global" } });
    } else if (P.mode === "agentic") {
      const q = "My NB-220X keeps showing E07. Where and when can I get it fixed?";
      const r1 = hybrid(q), top1 = r1.order.slice(0, 2).map((x) => x.id);
      const q2 = "service centre opening hours Bengaluru", r2 = hybrid(q2), top2 = r2.order.slice(0, 2).map((x) => x.id);
      F.push({ phase: "q", major: true, title: "The agent plans: what do I need to know?", text: `Question: “${q}”. Two sub-questions: what E07 means and what to do; where/when a service centre is open.`, tex: "", st: { view: "agent", step: 0, q, q2, top1, top2 } });
      F.push({ phase: "retrieve", major: true, title: `Retrieve #1 → ${top1.join(", ")}`, text: "The first search finds the E07 article: stop, cool down, and if it repeats, book a service. It says nothing about where or when.", tex: "", st: { view: "agent", step: 1, q, q2, top1, top2 } });
      F.push({ phase: "judge", major: true, title: "Judge: is the evidence sufficient? No: location and hours missing", text: "The model inspects what it has against the question (self-reflection, as in Self-RAG / CRAG) and writes a new, targeted query rather than answering with half the facts.", tex: "\\text{sufficient}(q,C)\\in\\{\\text{yes},\\text{no}\\}\\ \\Rightarrow\\ q_{2}=\\text{LLM}(q,C)", st: { view: "agent", step: 2, q, q2, top1, top2 } });
      F.push({ phase: "retrieve", title: `Retrieve #2 (“${q2}”) → ${top2.join(", ")}`, text: "The follow-up search finds the servicing article with Bengaluru opening hours.", tex: "", st: { view: "agent", step: 3, q, q2, top1, top2 } });
      F.push({ phase: "answer", major: true, title: "Answer with both sources", text: "“E07 means the motor overheated; since it keeps returning, book a service. Bengaluru service centres are open Monday-Saturday, 9am-7pm [D7][D9].” Two retrievals, three LLM calls: more latency and cost, much better multi-hop answers. Cap the loop.", tex: "", st: { view: "agent", step: 4, q, q2, top1, top2 } });
    } else {
      F.push({ phase: "q", major: true, title: "Documents are pages, not plain text", text: "Spec sheets, slide decks and manuals hold answers in tables, charts and layout. Text extraction (OCR / PDF parsing) flattens a comparison table into a word soup and drops the chart entirely.", tex: "", st: { view: "page", mode: "text" } });
      F.push({ phase: "rewrite", major: true, title: "Option A: parse → caption → embed text", text: "Run layout parsing and OCR, have a VLM write descriptions of figures and tables, then index the text as usual. Works with any text retriever, but each conversion step loses information and costs compute.", tex: "", st: { view: "page", mode: "caption" } });
      F.push({ phase: "multi", major: true, title: "Option B: embed the page image directly (ColPali)", text: "ColPali (Faysse et al., 2024) feeds the page image to a VLM (PaliGemma) and keeps one embedding per image patch. Query tokens are matched to patches with ColBERT-style MaxSim, so “range of the trekking model” lights up the table cell and chart bar. No OCR at all.", tex: "s(q,\\text{page})=\\sum_{i\\in q}\\max_{p\\in\\text{patches}}\\langle E_{q_i},E_p\\rangle", st: { view: "page", mode: "patch" } });
      F.push({ phase: "fuse", major: true, title: "Then generate with a VLM over the retrieved page images", text: "Pass the top pages as images to a vision-language model to answer. Hybrid setups keep text indexes for prose and page-image indexes for visually rich pages. Storage is heavier (≈ 1,000 patch vectors per page), so token pooling and quantisation are common.", tex: "", st: { view: "page", mode: "answer" } });
    }
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "arag", fps: 0.45, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "technique", html: ui.select("mode", "advanced RAG pattern", Object.entries(MODES).map(([k, v]) => [k, v.name]), "graph") }],
      phases: { q: { label: "baseline", color: 6 }, rewrite: { label: "transform", color: 0 }, multi: { label: "expand", color: 4 }, fuse: { label: "fuse / answer", color: 3 }, index: { label: "graph index", color: 2 }, local: { label: "local search", color: 0 }, global: { label: "global search", color: 4 }, retrieve: { label: "retrieve", color: 0 }, judge: { label: "judge", color: 1 }, answer: { label: "answer", color: 3 } },
      panels: [{ id: "cmp", title: "when to reach for which pattern", html: `<div data-r="cmp" style="font-size:12px"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ mode: lab.val("mode") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); cmp(); }
    function cmp() {
      const rows = [["query rewriting / HyDE", "vocabulary mismatch, vague or conversational queries", "+1 small LLM call"], ["multi-query + RRF", "ambiguous queries, recall matters", "+1 LLM call, N retrievals"], ["GraphRAG", "multi-hop facts across documents; global sense-making", "heavy indexing (LLM per chunk)"], ["agentic RAG", "open-ended, multi-step research questions", "several LLM calls, variable latency"], ["multimodal (ColPali)", "PDFs, slides, scans with tables and charts", "≈1k vectors/page; VLM to answer"]];
      lab.R("cmp").innerHTML = `<table class="ref-table" style="width:100%;border-collapse:collapse"><tr><th style="text-align:left">pattern</th><th style="text-align:left">fixes</th><th style="text-align:left">costs</th></tr>${rows.map((r, i) => `<tr style="${Object.keys(MODES)[i] === P().mode ? "color:var(--accent);font-weight:600" : ""}"><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("")}</table>`;
    }
    function rankList(st) {
      return `<div class="sub-cap">${st.note ? st.note + ": " : "query: "}<b>${esc(st.q)}</b></div><div class="rank-list">${st.r.order.slice(0, 5).map((x, k) => `<div class="doc-card${x.id === st.g ? " hit on" : ""}"><div class="dc-head"><span>#${k + 1}</span><b>${x.id}</b><span>${esc(doc(x.id).title)}</span><span class="dc-score">${fmt(x.s, 4)}</span></div></div>`).join("")}</div>`;
    }
    function graphSVG(st) {
      const W = 680, H = 330, inPath = (a, b) => st.path && st.path.some((v, i) => i > 0 && ((st.path[i - 1] === a && v === b) || (st.path[i - 1] === b && v === a)));
      let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0">`;
      if (st.comm) COMM.forEach((c) => { const ps = c.ents.map((e) => POS[e]); const xs = ps.map((p) => p[0]), ys = ps.map((p) => p[1]); s += `<rect x="${Math.min(...xs) - 50}" y="${Math.min(...ys) - 22}" width="${Math.max(...xs) - Math.min(...xs) + 100}" height="${Math.max(...ys) - Math.min(...ys) + 44}" rx="14" fill="${col(c.c)}" fill-opacity=".08" stroke="${col(c.c)}" stroke-dasharray="4 3"/><text x="${Math.min(...xs) - 44}" y="${Math.min(...ys) - 8}" class="lbl" style="fill:${col(c.c)}">${esc(c.name)}</text>`; });
      REL.forEach(([a, b, l]) => { const [x1, y1] = POS[a], [x2, y2] = POS[b], on = inPath(a, b); s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${on ? "var(--accent)" : "var(--text-faint)"}" stroke-width="${on ? 2.5 : 1}" stroke-opacity="${on ? 1 : 0.6}"/>${on || !st.path ? `<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2 - 3}" text-anchor="middle" class="lbl" style="font-size:8.5px">${esc(l)}</text>` : ""}`; });
      const tc = { product: 0, part: 1, policy: 4, error: 2, place: 3, org: 5 };
      ENT.forEach(([n, t, ds]) => { const [x, y] = POS[n], on = st.path && st.path.includes(n); s += `<circle cx="${x}" cy="${y}" r="${on ? 9 : 7}" fill="${col(tc[t])}" stroke="${on ? "var(--text)" : "var(--bg)"}" stroke-width="2"/><text x="${x}" y="${y + 20}" text-anchor="middle" class="${on ? "lbl-strong" : "lbl"}" style="font-size:9.5px">${esc(n)}</text>`; });
      return s + `</svg>`;
    }
    function page(mode) {
      const cells = [["", "NB-220X", "NB-410T"], ["motor", "250W hub", "85Nm mid"], ["battery", "504Wh", "720Wh"], ["range", "70 km", "110 km"]];
      const patch = mode === "patch" || mode === "answer";
      const hot = (r, c) => patch && ((r === 3 && c === 2) || (r === 0 && c === 2) || (r === 3 && c === 0));
      const tbl = `<table style="border-collapse:collapse;font:10px var(--mono);margin:6px 0">${cells.map((row, r) => `<tr>${row.map((v, c) => `<td style="border:1px solid #bbb;padding:2px 6px;${hot(r, c) ? "background:rgba(250,200,60,.55)" : ""}">${v}</td>`).join("")}</tr>`).join("")}</table>`;
      const bars = `<svg viewBox="0 0 120 50" style="width:120px;height:50px;background:transparent;border:0"><rect x="10" y="${50 - 70 * 0.4}" width="30" height="${70 * 0.4}" fill="#7aa"/><rect x="60" y="${50 - 110 * 0.4}" width="30" height="${110 * 0.4}" fill="${patch ? "#e8b730" : "#7aa"}"/><text x="25" y="48" font-size="7" text-anchor="middle" fill="#333">220X</text><text x="75" y="48" font-size="7" text-anchor="middle" fill="#333">410T</text></svg>`;
      const pg = `<div style="position:relative;width:230px;background:#fbfaf6;color:#222;border-radius:4px;padding:10px;font:10px/1.4 var(--mono);flex:0 0 auto"><b>Model comparison</b><div style="color:#666">Spec sheet p.2</div>${tbl}<div>rated range (km)</div>${bars}${patch ? `<svg viewBox="0 0 16 20" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%;background:transparent;border:0">${Array.from({ length: 15 }, (_, i) => `<line x1="${i + 1}" x2="${i + 1}" y1="0" y2="20" stroke="#000" stroke-opacity=".08" stroke-width=".05"/>`).join("")}${Array.from({ length: 19 }, (_, i) => `<line y1="${i + 1}" y2="${i + 1}" x1="0" x2="16" stroke="#000" stroke-opacity=".08" stroke-width=".05"/>`).join("")}</svg>` : ""}</div>`;
      const right = mode === "text" ? `<div class="sub-cap">what naive text extraction gives</div><div class="json" style="white-space:pre-wrap;font-size:11px">Model comparison Spec sheet p.2 NB-220X NB-410T motor 250W hub 85Nm mid battery 504Wh 720Wh range 70 km 110 km rated range (km) 220X 410T</div><div class="note">Which number belongs to which model? The chart's information is gone.</div>` : mode === "caption" ? `<div class="sub-cap">parsed table + VLM caption (indexed as text)</div><div class="json" style="white-space:pre-wrap;font-size:11px">| | NB-220X | NB-410T |\n| range | 70 km | 110 km |\n…\nFigure: bar chart of rated range; NB-410T (110 km) exceeds NB-220X (70 km).</div><div class="note">Good when parsing is reliable; every step can fail silently.</div>` : mode === "patch" ? `<div class="sub-cap">query: <b>range of the trekking model</b></div>${LLM.pbars([{ l: "“range” → table cell / axis", v: 0.86 }, { l: "“trekking” → NB-410T header", v: 0.74 }, { l: "“model” → column header", v: 0.61 }], { max: 1, pct: false, w: 110 })}<div class="note">illustrative MaxSim of query tokens against page patches (highlighted)</div>` : LLM.chat([{ role: "user", label: "user", text: "What's the range of the trekking model?" }, { role: "assistant", label: "assistant (VLM over page image)", text: "The NB-410T trekking model has a rated range of 110 km (spec sheet p.2, table and chart)." }]);
      return `<div style="display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap">${pg}<div style="flex:1;min-width:240px">${right}</div></div>`;
    }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.view === "rank") el.innerHTML = rankList(st);
      else if (st.view === "graph") el.innerHTML = graphSVG(st);
      else if (st.view === "global") el.innerHTML = `<div class="sub-cap">query: <b>What topics does the help centre cover?</b></div><div class="g3">${COMM.map((c) => `<div class="box" style="border-color:${col(c.c)}"><h5>map · ${esc(c.name)}</h5><div style="font-size:11.5px">${esc(c.summary)}</div></div>`).join("")}</div><div class="box on" style="margin-top:10px"><h5>reduce</h5><div style="font-size:12px">Three themes: the two bike models and their hardware; error codes and servicing; and money matters (warranty, refunds, shipping, insurance, trade-in, legal rules).</div></div>`;
      else if (st.view === "agent") {
        const steps = [["plan", `sub-questions: (1) what does E07 mean / what to do? (2) where & when is a service centre open?`], ["retrieve", `search(“${st.q}”) → ${st.top1.join(", ")}`], ["judge", "have (1); missing (2) → new query"], ["retrieve", `search(“${st.q2}”) → ${st.top2.join(", ")}`], ["answer", "compose with citations [D7][D9]"]];
        el.innerHTML = `<div class="rank-list">${steps.map(([k, t], i) => `<div class="doc-card${i === st.step ? " on" : ""}${i > st.step ? " miss" : ""}"><div class="dc-head"><b>${i + 1}. ${k}</b></div><div style="font-size:12px">${esc(t)}</div></div>`).join("")}</div>` + (st.step >= 1 ? `<div class="g2" style="margin-top:10px">${(st.step >= 3 ? st.top1.concat(st.top2) : st.top1).slice(0, 4).map((id) => `<div class="doc-card${["D7", "D9"].includes(id) ? " hit" : ""}"><div class="dc-head"><b>${id}</b><span>${esc(doc(id).title)}</span></div><div style="font-size:11px">${esc(doc(id).text.slice(0, 120))}…</div></div>`).join("")}</div>` : "");
      } else if (st.view === "page") el.innerHTML = page(st.mode);
      lab.readout(`<div class="kv"><span>pattern</span><b>${esc(MODES[P().mode].name.split(" (")[0])}</b>${st.r && st.g ? `<span>gold rank</span><b>#${st.r.rank[st.g]}</b>` : ""}</div>`);
    }
    lab.watch(["mode"], () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("advanced-rag", {
    traits: { stage: "application", year: "2024", level: 2, math: 1, prod: 3, trend: true },
    tex: [
      { name: "HyDE", tex: "\\hat d\\sim\\text{LLM}(\\cdot\\mid q),\\ \\ \\text{retrieve by } f(\\hat d)" },
      { name: "Multi-query fusion", tex: "\\text{RRF}(d)=\\sum_{i=1}^{m}\\frac{1}{k+\\text{rank}(d\\mid q_i)}" },
      { name: "Graph local context", tex: "C=\\text{chunks}\\big(\\mathcal N_h(\\text{link}(q))\\big)" },
      { name: "ColPali scoring", tex: "s(q,p)=\\sum_i\\max_j\\langle E_{q_i},E_{p_j}\\rangle" },
    ],
    complexity: { train: "GraphRAG indexing: LLM call per chunk + per community", predict: "extra LLM calls per query (rewrite, judge, map-reduce)", memory: "graph + summaries; ColPali ≈ 10^3\\ \\text{vectors/page}", note: "Each pattern buys quality with latency and money. Start with hybrid + rerank; add patterns where evals show specific failures." },
    history: [
      { year: "2022", text: "<b>Gao et al.</b>: HyDE (hypothetical document embeddings)." },
      { year: "2023", text: "<b>Self-RAG</b> (Asai et al.): retrieve on demand and critique; <b>FLARE</b>: active retrieval; RAG-Fusion (multi-query + RRF) popularised." },
      { year: "2024", text: "<b>Microsoft GraphRAG</b> (Edge et al.): entity graphs, Leiden communities and summaries for global questions; <b>LightRAG</b>; <b>CRAG</b> (corrective RAG); <b>ColPali</b> (Faysse et al.): retrieval on page images." },
      { year: "2025-26", text: "Agentic / deep-research systems make iterative retrieval the norm for complex questions; visual document retrieval (ColPali-family, ColQwen) and multimodal embeddings enter production." },
    ],
    libraries: [["graphrag (Microsoft)", "graphrag index --root ./ragtest; graphrag query --method global"], ["LlamaIndex", "HyDEQueryTransform, MultiStepQueryEngine, PropertyGraphIndex"], ["byaldi / colpali-engine", "RAGMultiModalModel.from_pretrained('vidore/colpali-v1.2').index(input_path='docs/')"], ["LangGraph", "build retrieve → grade → rewrite loops as graphs"]],
    related: [{ id: "rag-pipeline", why: "the baseline these extend" }, { id: "hybrid-search", why: "RRF is reused" }, { id: "reranking", why: "ColPali uses late interaction" }, { id: "react-agent", why: "agentic RAG is an agent loop" }, { id: "vlm", why: "answering over page images" }, { id: "rag-evals", why: "prove a pattern helps" }],
  });

  MLApp.register({
    id: "advanced-rag",
    name: "Advanced RAG: HyDE, GraphRAG, Agentic & Multimodal",
    category: "Retrieval-Augmented Generation",
    tagline: "rewrite, expand, traverse, iterate, see",
    isNew: true,
    description: "Five patterns beyond basic RAG, each stepped through on the same help centre: query rewriting and HyDE, multi-query fusion (both with real retrieval), GraphRAG local and global search on an entity graph, an agentic retrieve-judge-retry loop for a multi-hop question, and multimodal RAG over page images with ColPali-style patch matching.",
    info: {
      type: "System patterns - extensions to retrieval-augmented generation for hard queries and complex documents.",
      scenario: "When basic retrieve-then-generate fails: vocabulary mismatch, multi-hop questions, corpus-level questions, or visually rich documents.",
      inputs: "A query; an index (text, graph, page images); an LLM for transformation, judging and generation.",
      output: "Better context for the generator, and answers to questions plain top-k can't support.",
      intuition: {
        definition: "Basic RAG makes one search with the user's exact words and hopes the answer is in one chunk. Advanced patterns fix the ways that fails: rephrase the question, ask it several ways, follow links between facts, let the model search again when evidence is missing, and search page images when the answer is in a table or chart.",
        steps: ["Diagnose failures with evals.", "Vocabulary mismatch → rewrite / HyDE / multi-query.", "Multi-hop → graph traversal or agentic loops.", "Corpus-level questions → community summaries (global search).", "Tables/charts/scans → page-image retrieval + VLM."],
        applications: ["Research assistants", "Technical support over manuals", "Due diligence over document rooms", "Financial reports with tables"],
      },
      math: [
        { title: "Cost per query", formula: "retrievals + LLM calls", note: "Each pattern adds one or more." },
        { title: "Graph hop context", formula: "chunks of h-hop neighbourhood", note: "Usually h = 1-2." },
      ],
      pipeline: [{ label: "query" }, { label: "transform / plan" }, { label: "retrieve (text, graph, image)" }, { label: "judge / fuse" }, { label: "generate", accent: "green" }],
      assumptions: [{ name: "Baseline is already solid", why: "Advanced patterns compound, not replace, good chunking + hybrid + rerank.", check: "Compare against the baseline on the same eval set." }],
      hyperparameters: [{ name: "number of query variants", range: "2 - 5", increasing: "Recall up, cost up.", strategy: "3." }, { name: "max agent iterations", range: "2 - 6", increasing: "Better on hard questions, slower.", strategy: "Cap and log." }],
      metrics: ["Multi-hop QA accuracy", "Context recall", "Latency / cost per query", "Comprehensiveness (global questions)"],
      typicalUses: ["Hard enterprise questions"],
      diagnostics: ["HyDE hurts on precise ID queries → route only vague queries through it.", "Agent loops without progress → require new information per step, cap iterations."],
      advantages: ["Handles failure modes plain RAG cannot", "Composable with existing pipelines"],
      limitations: [{ name: "Latency and cost", note: "", fix: "route by query type" }, { name: "Graph extraction errors", note: "", fix: "schema-guided extraction, validation" }],
      pitfalls: [{ problem: "Adding every technique at once", solution: "Add one at a time and keep only what moves your evals." }],
      workedExample: {
        setup: "“My NB-220X keeps showing E07. Where and when can I get it fixed?”",
        steps: ["Plain top-k returns D7 (E07: stop, cool, book service if it repeats).", "Missing: location and hours (they live in D9, which shares no words with the question).", "GraphRAG walks E07 → service centre → Bengaluru; agentic RAG issues “service centre opening hours Bengaluru”.", "Both supply D7 + D9 → complete answer."],
        result: "Two-hop answer with both citations",
      },
      quickRef: [{ name: "Mismatch", formula: "rewrite / HyDE / multi-query" }, { name: "Multi-hop", formula: "graph / agentic" }, { name: "Visual docs", formula: "ColPali + VLM" }],
      code: `# multi-query + RRF
variants = llm(f"Write 3 search queries for: {q}").splitlines()
lists = [hybrid_search(v, k=20) for v in [q, *variants]]
ctx = rrf(lists)[:8]
# agentic loop
for _ in range(3):
    if llm_judge_sufficient(q, ctx): break
    ctx += hybrid_search(llm(f"What is still missing to answer {q}? Write one query."), k=5)`,
      whyChain: [
        { q: "Why does HyDE work if the hypothetical answer may be wrong?", a: "Retrieval only needs the fake answer to resemble the real document's style and vocabulary. Wrong details don't matter because the fake is never shown; the real retrieved passage is." },
        { q: "Why can't vector search answer ‘what are the main themes?’", a: "No single chunk contains the answer, and top-k returns a few similar chunks rather than a survey. GraphRAG's pre-computed community summaries cover the whole corpus." },
      ],
    },
    mount,
  });
})();
