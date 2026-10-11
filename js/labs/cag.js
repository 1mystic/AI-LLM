(() => {
  const { ui, col, fmt, esc } = Lab;
  const MODELS = { s: { name: "8B dense, GQA (Llama-3-8B-like)", kv: 2 * 32 * 8 * 128 * 2, ctx: 131072, prefill: 20000 }, m: { name: "70B dense, GQA (Llama-3-70B-like)", kv: 2 * 80 * 8 * 128 * 2, ctx: 131072, prefill: 6000 }, api: { name: "hosted frontier API (1M context)", kv: null, ctx: 1000000, prefill: 15000 } };
  const RAG_IN = (P) => 300 + P.k * P.chunk + 40; // instructions + k chunks + question
  function costs(P, qpd = P.qpd) {
    const price = P.price / 1e6, out = P.out * P.outPrice / 1e6;
    const rag = qpd * (RAG_IN(P) * price + out);
    const longctx = qpd * ((P.kb + 340) * price + out);
    // cache written once per refresh (KB update or cache expiry), read at a discount afterwards
    const writes = Math.max(P.updates, P.ttlRefresh);
    const cag = writes * P.kb * price * P.writeMul + qpd * (P.kb * price * P.readMul + 340 * price + out);
    return { rag, longctx, cag };
  }
  function buildFrames(P) {
    const M = MODELS[P.model], F = [];
    const fits = P.kb + 2000 <= M.ctx;
    const c = costs(P);
    const kvBytes = M.kv ? P.kb * M.kv : null;
    F.push({ phase: "rag", major: true, title: `RAG: retrieve ${P.k} chunks per query (${RAG_IN(P).toLocaleString()} input tokens)`, text: "Every query runs retrieval, then prefills a small prompt. Cheap per query and scales to any corpus size, but adds a retrieval step that can miss, and needs an index to build and maintain.", tex: "\\text{prompt}=[\\text{instr}\\,\\|\\,\\text{top-}k(q)\\,\\|\\,q]", st: { view: "rag" } });
    F.push({ phase: "cag", major: true, title: `CAG: load the whole knowledge base (${LLM.fmtNum(P.kb)} tokens) into context once`, text: fits ? "Cache-augmented generation (Chan et al., 2024): if the knowledge fits in the context window, skip retrieval. Prefill all documents once and keep the resulting KV cache." : `The knowledge base does not fit: ${LLM.fmtNum(P.kb)} tokens > ${LLM.fmtNum(M.ctx)}-token window. CAG is not an option here; use RAG (or CAG over a subset).`, tex: "\\mathcal C_{KV}=\\text{Prefill}(D_1\\|\\cdots\\|D_n)", st: { view: "cag", step: 0, fits } });
    F.push({ phase: "cag", title: `Precompute the KV cache: ${(P.kb / M.prefill).toFixed(1)} s of prefill${kvBytes ? `, ${LLM.fmtBytes(kvBytes)} of cache` : ""}`, text: kvBytes ? `Self-hosted, the cache is ${LLM.fmtNum(P.kb)} tokens × ${LLM.fmtBytes(M.kv)} per token. It can live in GPU memory (fast reuse) or be saved to CPU RAM / disk and reloaded.` : "With a hosted API this is prompt caching: mark the documents as a cacheable prefix; the provider stores the KV cache for a limited time and bills cached reads at a discount.", tex: "\\text{bytes}=n_{\\text{KB}}\\cdot 2\\,L\\,h_{kv}\\,d_h\\,b", st: { view: "cag", step: 1, fits } });
    F.push({ phase: "cag", title: "Each query: append the question, generate, then truncate back", text: "Only the question's tokens need prefilling; attention reads the cached documents. After answering, drop the appended tokens so the cache is clean for the next query (or rely on prefix matching in the serving engine / API).", tex: "y\\sim p_\\theta(\\cdot\\mid\\mathcal C_{KV},q);\\ \\ \\mathcal C_{KV}\\leftarrow\\mathcal C_{KV}[:n_{\\text{KB}}]", st: { view: "cag", step: 2, fits } });
    F.push({ phase: "cost", major: true, title: `Cost per day at ${P.qpd.toLocaleString()} queries: RAG ${fmt(c.rag, 2)} · CAG ${fmt(c.cag, 2)} · uncached long context ${fmt(c.longctx, 2)} USD`, text: "CAG reads the whole knowledge base on every query, just at a discount, so RAG stays cheaper per query unless the knowledge base is small. CAG's case is simplicity and no retrieval misses; uncached long context is almost never the right choice.", tex: "\\text{CAG/day}=n_{\\text{writes}}\\,n_{KB}\\,p\\,w+Q\\,(n_{KB}\\,p\\,r+n_q\\,p)", st: { view: "cost" } });
    F.push({ phase: "update", major: true, title: `Knowledge changes ${P.updates}× per day → the cache must be rebuilt each time`, text: "Any edit to the documents invalidates the cache from the first changed token onward. Put the most stable documents first, append volatile ones last, and batch updates. Frequently changing, very large corpora favour RAG.", tex: "", st: { view: "update" } });
    F.push({ phase: "decide", major: true, title: fits ? (c.cag < c.rag ? "Here CAG is competitive" : "Here RAG is cheaper; CAG trades money for simplicity") : "Here: RAG (knowledge base too large)", text: "Rule of thumb: small, stable, frequently queried knowledge (a product manual, a policy handbook, a codebase slice) → CAG / prompt caching. Large, fast-changing or permissioned corpora → RAG. Many systems combine them: cache the core docs, retrieve the long tail. Quality also matters: models use very long contexts less reliably than short, focused ones, so test both.", tex: "", st: { view: "decide", fits, c } });
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "cag", fps: 0.45, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "knowledge & traffic", html: ui.select("model", "model", Object.entries(MODELS).map(([k, v]) => [k, v.name]), "api") + ui.select("kb", "knowledge base size", [[20000, "20k tokens (a manual)"], [100000, "100k tokens"], [400000, "400k tokens"], [900000, "900k tokens"], [5000000, "5M tokens (a wiki)"]], 100000) + ui.select("qpd", "queries per day", [[100, "100"], [1000, "1,000"], [10000, "10,000"], [100000, "100,000"]], 1000) + ui.range("updates", "knowledge updates / day", 0, 48, 1, 1) },
        { title: "RAG settings", html: ui.range("k", "chunks per query", 1, 20, 1, 5) + ui.select("chunk", "chunk size", [[300, "300 tokens"], [500, "500 tokens"], [1000, "1,000 tokens"]], 500) },
        { title: "pricing (illustrative)", html: ui.range("price", "input $ / M tokens", 0.1, 15, 0.1, 3) + ui.range("readMul", "cached read multiplier", 0.05, 1, 0.05, 0.1) + ui.range("writeMul", "cache write multiplier", 1, 2, 0.05, 1.25) },
      ],
      phases: { rag: { label: "RAG", color: 0 }, cag: { label: "CAG", color: 3 }, cost: { label: "cost", color: 4 }, update: { label: "updates", color: 1 }, decide: { label: "decision", color: 2 } },
      panels: [{ id: "curve", title: "daily input cost vs traffic", sub: "log-log, current settings", html: `<div data-r="curve"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ model: lab.val("model"), kb: +lab.val("kb"), qpd: +lab.val("qpd"), updates: lab.val("updates"), ttlRefresh: 24, k: lab.val("k"), chunk: +lab.val("chunk"), price: lab.val("price"), readMul: lab.val("readMul"), writeMul: lab.val("writeMul"), out: 300, outPrice: lab.val("price") * 5 });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); curve(); }
    function curve() {
      const p = P(), W = 620, H = 200, qs = d3.range(0, 41).map((i) => Math.pow(10, 1 + (i / 40) * 4));
      const series = [["RAG", "rag", col(0)], ["CAG / prompt cache", "cag", col(3)], ["uncached long context", "longctx", col(1)]];
      const vals = qs.map((q) => costs(p, q));
      const fits = p.kb + 2000 <= MODELS[p.model].ctx;
      const all = vals.flatMap((v) => [v.rag, v.cag, v.longctx]).filter((v) => v > 0);
      const x = d3.scaleLog().domain([10, 1e5]).range([50, W - 130]), y = d3.scaleLog().domain([Math.max(1e-3, d3.min(all)), d3.max(all)]).range([H - 26, 10]).nice();
      let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0">`;
      y.ticks(4).forEach((t) => { s += `<line x1="50" x2="${W - 130}" y1="${y(t)}" y2="${y(t)}" stroke="var(--border-soft)"/><text x="46" y="${y(t) + 3}" text-anchor="end" class="lbl" style="font-size:9px">$${t >= 1 ? d3.format(",")(t) : t}</text>`; });
      [10, 100, 1000, 1e4, 1e5].forEach((t) => { s += `<text x="${x(t)}" y="${H - 10}" text-anchor="middle" class="lbl" style="font-size:9px">${d3.format(",")(t)}/day</text>`; });
      series.forEach(([l, k, c], i) => { if (!fits && k !== "rag") return; const d = d3.line()(qs.map((q, j) => [x(q), y(Math.max(1e-3, vals[j][k]))])); s += `<path d="${d}" fill="none" stroke="${c}" stroke-width="2"/><text x="${W - 124}" y="${y(Math.max(1e-3, vals[vals.length - 1][k])) + 3}" class="lbl" style="font-size:9.5px;fill:${c}">${l}</text>`; });
      s += `<line x1="${x(p.qpd)}" x2="${x(p.qpd)}" y1="10" y2="${H - 26}" stroke="var(--text-faint)" stroke-dasharray="3 3"/></svg>`;
      lab.R("curve").innerHTML = s + `<div class="note">${fits ? "" : "Knowledge base exceeds the context window: only RAG is shown. "}Input-side cost with output cost included at 5× the input price per token, 300 output tokens. Prices are illustrative; check your provider's current rates and cache rules (minimum cacheable size, TTL).</div>`;
    }
    function render(f) {
      const st = f.st, p = P(), M = MODELS[p.model], el = lab.R("st"), c = costs(p);
      if (st.view === "rag") el.innerHTML = LLM.pipe([{ label: "question" }, { id: "r", label: "retrieve", sub: `top-${p.k} of index` }, { label: "prompt", sub: `${RAG_IN(p).toLocaleString()} tok` }, { label: "LLM" }], { active: "r" }) + `<div style="margin-top:12px">${LLM.stack([{ label: "instructions", value: 300, color: "var(--series-5)" }, { label: `${p.k} chunks`, value: p.k * p.chunk, color: "var(--series-1)" }, { label: "question", value: 40, color: "var(--series-4)" }], Math.min(M.ctx, Math.max(RAG_IN(p) * 4, 8000)))}</div>`;
      else if (st.view === "cag") {
        const steps = [{ id: "0", label: "load all docs", sub: `${LLM.fmtNum(p.kb)} tok` }, { id: "1", label: "prefill once → KV cache", sub: M.kv ? LLM.fmtBytes(p.kb * M.kv) : "provider-side" }, { id: "2", label: "per query: + question → answer", sub: "~340 new tokens" }];
        el.innerHTML = LLM.pipe(steps, { active: String(st.step), done: steps.slice(0, st.step).map((s) => s.id) }) + `<div style="margin-top:12px">${LLM.stack([{ label: "knowledge base (cached)", value: p.kb, color: "var(--series-6)" }, { label: "question + answer", value: 340, color: "var(--series-4)" }], M.ctx)}</div>` + (st.fits ? "" : `<div class="note">over the ${LLM.fmtNum(M.ctx)}-token window</div>`);
      } else if (st.view === "cost") {
        const items = [{ l: "RAG", v: c.rag, color: col(0) }, { l: "CAG", v: c.cag, color: col(3) }, { l: "long ctx", v: c.longctx, color: col(1) }];
        el.innerHTML = `<div class="sub-cap">estimated $ per day (input + output)</div>` + LLM.pbars(items.map((d) => ({ ...d, text: "$" + fmt(d.v, 2) })), { max: Math.max(...items.map((d) => d.v)), pct: false, w: 320 }) + `<div class="g3" style="margin-top:12px"><div class="box"><h5>RAG input / query</h5><div class="big-num">${RAG_IN(p).toLocaleString()}</div></div><div class="box"><h5>CAG cached read / query</h5><div class="big-num">${LLM.fmtNum(p.kb)}</div><div class="dimtxt" style="font-size:11px">at ${p.readMul}× price</div></div><div class="box"><h5>TTFT (prefill)</h5><div style="font-size:12px">RAG ≈ ${fmt(RAG_IN(p) / M.prefill, 2)} s · CAG ≈ ${fmt(340 / M.prefill, 2)} s + cache load · uncached ≈ ${fmt(p.kb / M.prefill, 1)} s</div></div></div>`;
      } else if (st.view === "update") {
        const w = Math.max(p.updates, p.ttlRefresh);
        el.innerHTML = `<div class="g2"><div class="box"><h5>cache rebuilds per day</h5><div class="big-num">${w}</div><div style="font-size:12px">${p.updates} knowledge updates; cache also refreshed at least ${p.ttlRefresh}× / day (expiry)</div></div><div class="box"><h5>rebuild cost / day</h5><div class="big-num">$${fmt((w * p.kb * p.price * p.writeMul) / 1e6, 2)}</div><div style="font-size:12px">${LLM.fmtNum(p.kb)} tokens × ${p.writeMul}× write price × ${w}</div></div></div><div class="note" style="margin-top:8px">Order the context by stability: system prompt → stable docs → volatile docs → question, so most edits only invalidate the tail.</div>`;
      } else {
        el.innerHTML = `<div class="branch"><div class="branch-q">Does the knowledge fit (comfortably) in context, and is it stable?</div><div class="branch-arms"><div class="branch-arm${st.fits ? " accent-green" : ""}"><div class="branch-when">yes: small, stable, heavily queried</div><div class="branch-then">CAG / prompt caching</div><div class="branch-note">no retriever to build or miss; watch long-context quality</div></div><div class="branch-arm${!st.fits ? " accent-green" : ""}"><div class="branch-when">no: large, changing, per-user permissions</div><div class="branch-then">RAG</div><div class="branch-note">cheap per query, scales, citeable chunks</div></div><div class="branch-arm"><div class="branch-when">both</div><div class="branch-then">hybrid</div><div class="branch-note">cache the core, retrieve the long tail</div></div></div></div>`;
      }
      lab.readout(`<div class="kv"><span>context window</span><b>${LLM.fmtNum(M.ctx)}</b><span>KB fits</span><b>${p.kb + 2000 <= M.ctx ? "yes" : "no"}</b>${M.kv ? `<span>KV cache for KB</span><b>${LLM.fmtBytes(p.kb * M.kv)}</b>` : ""}<span>$/day RAG · CAG</span><b>${fmt(c.rag, 2)} · ${fmt(c.cag, 2)}</b></div>`);
    }
    lab.watch(["model", "kb", "qpd", "updates", "k", "chunk", "price", "readMul", "writeMul"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("cag", {
    traits: { stage: "application", year: "2024", level: 1, math: 1, prod: 2, trend: true },
    tex: [
      { name: "Precomputed cache", tex: "\\mathcal C_{KV}=\\text{KV}\\big(\\text{Prefill}(D)\\big)" },
      { name: "Inference", tex: "y\\sim p_\\theta(\\cdot\\mid\\mathcal C_{KV},\\,q)" },
      { name: "Reset", tex: "\\mathcal C_{KV}\\leftarrow\\mathcal C_{KV}[1{:}n_D]" },
      { name: "Daily cost (prompt caching)", tex: "W\\,n_D\\,p\\,w+Q\\,(n_D\\,p\\,r+n_q\\,p)" },
    ],
    complexity: { train: "none", predict: "prefill O(n_q) per query; decode attends over n_D+n_q", memory: "KV cache O(n_D\\cdot 2Lh_{kv}d_h)", note: "Decode steps attend over the whole cached knowledge base, so per-token latency grows with its size even though prefill is skipped." },
    history: [
      { year: "2023", text: "<b>PagedAttention / vLLM</b> and <b>SGLang RadixAttention</b> make prefix KV reuse practical in serving." },
      { year: "2024", text: "Provider <b>prompt caching</b> launches (Anthropic, OpenAI, Google context caching) with discounted cached-input pricing. <b>Chan et al.</b> (Dec): “Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks” (arXiv 2412.15605)." },
      { year: "2025-26", text: "Million-token context windows widen CAG's applicability; studies of long-context degradation (‘context rot’) temper it; hybrid cache-the-core + retrieve-the-tail designs become common." },
    ],
    libraries: [["transformers", "DynamicCache; model(**kb_inputs, past_key_values=cache, use_cache=True); cache.crop(n_kb)"], ["vLLM", "LLM(model, enable_prefix_caching=True)"], ["Anthropic API", "{'type': 'text', 'text': docs, 'cache_control': {'type': 'ephemeral'}}"], ["OpenAI API", "automatic prompt caching for long shared prefixes"]],
    related: [{ id: "kv-cache", why: "what is being reused" }, { id: "rag-pipeline", why: "the alternative" }, { id: "context-engineering", why: "ordering context for cache hits" }, { id: "serving", why: "prefix caching in engines" }, { id: "efficient-attention", why: "long contexts made affordable" }],
  });

  MLApp.register({
    id: "cag",
    name: "Cache-Augmented Generation (CAG)",
    category: "Retrieval-Augmented Generation",
    tagline: "preload the knowledge, skip retrieval",
    isNew: true,
    description: "Compare RAG with cache-augmented generation: load a whole knowledge base into context once, reuse its KV cache (or provider prompt cache) for every query, and see when that wins on cost, latency and simplicity, how updates invalidate the cache, and when the knowledge simply doesn't fit.",
    info: {
      type: "System pattern - put the entire (small) knowledge base in the context, precompute and reuse its KV cache instead of retrieving per query.",
      scenario: "Assistants over a bounded, slowly changing knowledge set: a product manual, policy handbook, API docs, a specific codebase.",
      inputs: "Knowledge documents that fit within the context window; queries.",
      output: "Answers conditioned on all documents.",
      intuition: {
        definition: "RAG is like looking up the right page for every question. CAG is like reading the whole (short) book once and keeping it open: no lookup step, nothing to miss, and thanks to KV caching you don't pay to ‘re-read’ it in full each time.",
        steps: ["Concatenate the knowledge documents (stable ones first).", "Prefill once; store the KV cache (or mark as cacheable prefix in an API).", "For each query: append it, generate, truncate back.", "Rebuild the cache when documents change or the cache expires."],
        applications: ["Manual / handbook assistants", "Coding agents with a pinned repo slice", "Multi-turn chats over the same documents", "Evaluation harnesses with shared context"],
      },
      math: [
        { title: "Per-query input", formula: "n_q fresh + n_D cached", note: "vs RAG's k·chunk fresh." },
        { title: "Cache memory", formula: "n_D × 2 L h_kv d_h b", note: "100k tokens on a 70B GQA model ≈ 33 GB in BF16." },
      ],
      pipeline: [{ label: "all docs" }, { label: "prefill once" }, { label: "KV cache" }, { label: "+ query" }, { label: "answer, truncate", accent: "green" }],
      assumptions: [{ name: "Knowledge fits with headroom", why: "Context window is a hard limit.", check: "n_D + query + answer < window." }, { name: "Model uses long context well", why: "Quality can drop as context grows.", check: "Evaluate needle-style and real questions at full length." }],
      hyperparameters: [{ name: "document order", range: "-", increasing: "-", strategy: "Stable → volatile; most important near the end or start." }, { name: "cache lifetime", range: "minutes - hours", increasing: "Fewer rebuilds, more storage.", strategy: "Match traffic patterns." }],
      metrics: ["Answer accuracy vs RAG", "TTFT and per-token latency", "Cost per query", "Cache hit rate"],
      typicalUses: ["Small, stable, frequently queried knowledge"],
      diagnostics: ["Cache misses every request → prefix changed (timestamps, reordered docs); make it byte-identical.", "Answers miss details deep in context → try RAG or hybrid; check long-context quality."],
      advantages: ["No retrieval errors or index", "Low TTFT after warm-up", "Whole-corpus reasoning in one pass"],
      limitations: [{ name: "Bounded by context size", note: "", fix: "hybrid with RAG" }, { name: "Every query attends over everything", note: "cost and possible distraction", fix: "keep the cached set focused" }, { name: "Updates invalidate the cache", note: "", fix: "order by stability; batch updates" }],
      pitfalls: [{ problem: "Putting a timestamp or user name at the top of the prompt", solution: "Variable content goes after the cached prefix." }],
      workedExample: {
        setup: "100k-token manual, 1,000 queries/day, $3/M input, cached reads at 0.1×, writes at 1.25×, 24 refreshes/day.",
        steps: ["Cache writes: 24 × 100k × $3/M × 1.25 = $9.00/day.", "Cached reads: 1,000 × 100k × $3/M × 0.1 = $30.00/day.", "RAG input (5 × 500-token chunks + 340): 1,000 × 2,840 × $3/M = $8.52/day.", "Uncached long context: 1,000 × 100k × $3/M ≈ $300/day."],
        result: "CAG ≈ $39 vs RAG ≈ $9 vs uncached ≈ $300 (input side)",
      },
      quickRef: [{ name: "Use when", formula: "small + stable + hot" }, { name: "Order", formula: "stable → volatile → question" }, { name: "Reset", formula: "crop cache to n_D" }],
      code: `from transformers import DynamicCache
kb = tok(knowledge_text, return_tensors="pt").to(dev)
cache = DynamicCache(); model(**kb, past_key_values=cache, use_cache=True)   # prefill once
n_kb = kb.input_ids.shape[1]
def answer(q):
    ids = tok(q, return_tensors="pt").input_ids.to(dev)
    out = model.generate(torch.cat([kb.input_ids, ids], 1), past_key_values=cache, max_new_tokens=200)
    cache.crop(n_kb)                       # drop the question and answer tokens
    return tok.decode(out[0, n_kb + ids.shape[1]:])`,
      whyChain: [
        { q: "If cached reads are discounted, why isn't CAG always cheaper?", a: "You still pay for (and attend over) every cached token on every query. RAG sends only a few thousand relevant tokens. CAG wins on simplicity and robustness, and on cost only when the knowledge base is small relative to RAG's prompt." },
        { q: "Why does document order matter?", a: "Caches match prefixes. Any change invalidates everything after it, so stable content first maximises reuse; also, models attend most reliably to the beginning and end of long contexts." },
      ],
    },
    mount,
  });
})();
