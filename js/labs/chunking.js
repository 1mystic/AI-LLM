(() => {
  const { ui, col, fmt, esc } = Lab;
  // One long "owner's manual" built from the help-centre articles.
  const SECS = LLM.DOCS.map((d) => ({ id: d.id, title: d.title, head: `# ${d.title}`, body: d.text }));
  const TEXT = SECS.map((s) => s.head + "\n" + s.body).join("\n\n");
  const secAt = (pos) => { let p = 0; for (const s of SECS) { const L = s.head.length + 1 + s.body.length; if (pos < p + L + 2) return s; p += L + 2; } return SECS[SECS.length - 1]; };
  const wordsIn = (a, b) => (TEXT.slice(a, b).match(/\S+/g) || []).length;
  // word spans with offsets
  const WORDS = []; { const re = /\S+/g; let m; while ((m = re.exec(TEXT))) WORDS.push([m.index, m.index + m[0].length]); }
  // sentence-like units with offsets (headings count as units)
  const UNITS = []; { const re = /[^\n.!?]+(?:[.!?]+|(?=\n)|$)/g; let m; while ((m = re.exec(TEXT))) { const t = m[0]; const lead = t.length - t.trimStart().length; if (t.trim()) UNITS.push([m.index + lead, m.index + t.trimEnd().length]); } }

  const STRATS = {
    fixed: { name: "fixed-size windows", c: 1, desc: "Cut every N words, sliding by N × (1 − overlap). Simple and predictable, but boundaries land mid-sentence and mid-fact." },
    sentence: { name: "sentence packing", c: 4, desc: "Never split a sentence: pack whole sentences until the size limit; optional one-sentence overlap." },
    recursive: { name: "recursive (structure-aware)", c: 0, desc: "Try the biggest natural separator first (sections, then lines, then sentences, then words) and only split further when a piece is too big. The common default (LangChain's RecursiveCharacterTextSplitter)." },
    semantic: { name: "semantic breakpoints", c: 3, desc: "Embed each sentence and cut where adjacent sentences are least similar, so each chunk stays on one topic. Quality depends on the embedding model." },
    contextual: { name: "recursive + contextual prefix", c: 2, desc: "Recursive chunks, but each is indexed with a short generated context (here: its section title), as in Anthropic's Contextual Retrieval. Fixes chunks that are meaningless out of context (“It weighs 22 kg…”)." },
  };
  function chunk(kind, size, overlap) {
    const out = [];
    if (kind === "fixed") {
      const stride = Math.max(1, Math.round(size * (1 - overlap)));
      for (let i = 0; i < WORDS.length; i += stride) { const j = Math.min(WORDS.length, i + size); out.push([WORDS[i][0], WORDS[j - 1][1]]); if (j === WORDS.length) break; }
    } else if (kind === "sentence") {
      let cur = [];
      const flush = () => { if (cur.length) out.push([cur[0][0], cur[cur.length - 1][1]]); };
      for (const u of UNITS) {
        const w = wordsIn(u[0], u[1]);
        const cw = cur.reduce((s, x) => s + wordsIn(x[0], x[1]), 0);
        if (cur.length && cw + w > size) { flush(); cur = overlap > 0 ? [cur[cur.length - 1]] : []; }
        cur.push(u);
      }
      flush();
    } else if (kind === "recursive" || kind === "contextual") {
      const seps = ["\n\n", "\n", ". ", " "];
      const split = (a, b, level) => {
        if (wordsIn(a, b) <= size || level >= seps.length) return [[a, b]];
        const sep = seps[level], parts = []; let p = a;
        while (p < b) { let q = TEXT.indexOf(sep, p); if (q < 0 || q >= b) q = b; else q += sep.length; parts.push([p, q]); p = q; }
        // merge small neighbours greedily, recurse into oversize parts
        const merged = []; let cur = null;
        for (const pt of parts) {
          if (wordsIn(pt[0], pt[1]) > size) { if (cur) { merged.push(cur); cur = null; } merged.push(...split(pt[0], pt[1], level + 1)); continue; }
          if (cur && wordsIn(cur[0], pt[1]) <= size) cur = [cur[0], pt[1]]; else { if (cur) merged.push(cur); cur = pt; }
        }
        if (cur) merged.push(cur);
        return merged;
      };
      for (const c of split(0, TEXT.length, 0)) { let [a, b] = c; while (/\s/.test(TEXT[a]) && a < b) a++; while (/\s/.test(TEXT[b - 1]) && b > a) b--; if (b > a) out.push([a, b]); }
    } else if (kind === "semantic") {
      const emb = UNITS.map((u) => LLM.embedText(TEXT.slice(u[0], u[1])));
      const sims = emb.slice(1).map((e, i) => LLM.cos(emb[i], e));
      const total = WORDS.length, want = Math.max(1, Math.round(total / size) - 1);
      const cuts = new Set(sims.map((s, i) => [s, i]).sort((x, y) => x[0] - y[0]).slice(0, want).map((x) => x[1]));
      let start = 0;
      UNITS.forEach((u, i) => { if (cuts.has(i) || i === UNITS.length - 1) { out.push([UNITS[start][0], u[1]]); start = i + 1; } });
    }
    return out.map(([a, b], i) => ({ i, a, b, text: TEXT.slice(a, b), w: wordsIn(a, b), sec: secAt(a) }));
  }
  function evaluate(chunks, kind) {
    const docs = chunks.map((c) => ({ id: "C" + c.i, text: (kind === "contextual" ? `[Nimbus manual, section: ${c.sec.title}] ` : "") + c.text }));
    const B = LLM.bm25(docs), ids = docs.map((d) => d.id);
    return LLM.QA.map((qa) => {
      const br = LLM.rankOf(B.score(qa.q), { positive: true }).rank, dr = LLM.rankOf(LLM.denseScores(docs, qa.q)).rank;
      const order = LLM.rankOf(LLM.rrf([br, dr], ids)).order.map((x) => +x.id.slice(1));
      const has = (k) => order.slice(0, k).some((ci) => chunks[ci].text.includes(qa.ev));
      return { qa, order, top1: has(1), top3: has(3) };
    });
  }

  function buildFrames(P) {
    const chunks = chunk(P.kind, P.size, P.overlap), ev = evaluate(chunks, P.kind), S = STRATS[P.kind];
    const frames = [];
    frames.push({ phase: "doc", major: true, title: `A ${WORDS.length}-word owner's manual with ${SECS.length} sections`, text: "Retrieval works on chunks, not whole documents: embeddings of long texts blur many topics together, and the LLM's context is precious. How you cut decides what can be found.", tex: "", st: { chunks: null } });
    frames.push({ phase: "split", major: true, title: `${S.name}: ${chunks.length} chunks, ${fmt(chunks.reduce((s, c) => s + c.w, 0) / chunks.length, 0)} words on average`, text: S.desc, tex: P.kind === "fixed" ? `\\text{stride}=N(1-o)=${Math.max(1, Math.round(P.size * (1 - P.overlap)))}` : "", st: { chunks } });
    frames.push({ phase: "index", title: `Index every chunk (BM25 + embeddings, fused with RRF)`, text: `${chunks.length} chunks × (${P.kind === "contextual" ? "context prefix + " : ""}text) are indexed. Smaller chunks are more precise to match but carry less context; larger ones carry context but dilute the embedding and cost more tokens when retrieved.`, tex: "", st: { chunks } });
    const pick = [0, 3, 4, 10].map((i) => ev[i]);
    pick.forEach((e, k) => frames.push({ phase: "query", major: k === 0, title: `“${e.qa.q}” → top chunk ${e.top1 ? "contains" : "misses"} the answer`, text: e.top1 ? `The evidence “${e.qa.ev}” sits fully inside the retrieved chunk.` : e.top3 ? `The evidence “${e.qa.ev}” is only in chunk #2 or #3, or the best match was cut away from its context.` : `The evidence “${e.qa.ev}” is not in the top 3 chunks: either it was split across a boundary or the chunk holding it does not look like the question.`, tex: "", st: { chunks, q: e } }));
    const t1 = ev.filter((e) => e.top1).length, t3 = ev.filter((e) => e.top3).length;
    frames.push({ phase: "score", major: true, title: `Evidence in top-1: ${t1}/${ev.length} · in top-3: ${t3}/${ev.length}`, text: "The panel compares every strategy at the same size. Measure on your own questions: the best chunker depends on document structure, the embedding model and the reranker downstream.", tex: "\\text{hit@}k=\\tfrac1{|Q|}\\sum_q\\mathbb 1[\\text{evidence}_q\\subseteq\\bigcup_{i\\le k}\\text{chunk}_{(i)}]", st: { chunks } });
    return { frames, chunks, ev };
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "chunk", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div data-r="doc" style="font-size:12px;line-height:1.7;white-space:pre-wrap;font-family:var(--mono)"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "chunker", html: ui.select("kind", "strategy", Object.entries(STRATS).map(([k, v]) => [k, v.name]), "recursive") + ui.range("size", "max chunk size (words)", 10, 120, 5, 25) + ui.range("overlap", "overlap (fixed / sentence)", 0, 0.5, 0.05, 0.15) }],
      phases: { doc: { label: "document", color: 6 }, split: { label: "split", color: 0 }, index: { label: "index", color: 4 }, query: { label: "retrieve", color: 3 }, score: { label: "evaluate", color: 2 } },
      panels: [{ id: "cmp", title: "all strategies at this size", sub: "questions whose evidence is in the top-1 / top-3 chunks", html: `<div data-r="cmp"></div>`, wide: true }],
      onFrame: render,
    });
    let cur = null;
    const P = () => ({ kind: lab.val("kind"), size: lab.val("size"), overlap: lab.val("overlap") });
    function rebuild(at = "start") { cur = buildFrames(P()); lab.load(cur.frames, { at, play: at === "start" }); compare(); }
    function compare() {
      const p = P();
      const rows = Object.entries(STRATS).map(([k, s]) => { const ch = chunk(k, p.size, p.overlap), ev = evaluate(ch, k); return { k, s, n: ch.length, t1: ev.filter((e) => e.top1).length, t3: ev.filter((e) => e.top3).length, avg: ch.reduce((a, c) => a + c.w, 0) / ch.length }; });
      const n = LLM.QA.length;
      lab.R("cmp").innerHTML = `<div class="g2"><div><div class="sub-cap">hit@1</div>${LLM.pbars(rows.map((r) => ({ l: r.s.name, v: r.t1 / n, text: `${r.t1}/${n}`, color: col(r.s.c), on: r.k === p.kind })), { max: 1, w: 120 })}</div><div><div class="sub-cap">hit@3 · chunks · avg words</div>${LLM.pbars(rows.map((r) => ({ l: r.s.name, v: r.t3 / n, text: `${r.t3}/${n} · ${r.n} · ${fmt(r.avg, 0)}`, color: col(r.s.c), on: r.k === p.kind })), { max: 1, w: 90 })}</div></div>`;
    }
    function render(f) {
      const st = f.st, p = P();
      const chunks = st.chunks;
      if (!chunks) { lab.R("cap").textContent = "the full document"; lab.R("doc").innerHTML = esc(TEXT).replace(/^# (.*)$/gm, "<b>$1</b>"); lab.readout(`<div class="kv"><span>words</span><b>${WORDS.length}</b><span>≈ tokens</span><b>${Math.round(WORDS.length * 1.3)}</b><span>sections</span><b>${SECS.length}</b></div>`); return; }
      const top = st.q ? st.q.order.slice(0, 3) : [];
      const pts = new Set([0, TEXT.length]); chunks.forEach((c) => { pts.add(c.a); pts.add(c.b); });
      if (st.q) { const ci = top[0]; const k = chunks[ci].text.indexOf(st.q.qa.ev); const k2 = TEXT.indexOf(st.q.qa.ev); if (k2 >= 0) { pts.add(k2); pts.add(k2 + st.q.qa.ev.length); } }
      const cuts = [...pts].sort((a, b) => a - b);
      const evA = st.q ? TEXT.indexOf(st.q.qa.ev) : -1, evB = evA + (st.q ? st.q.qa.ev.length : 0);
      let html = "";
      for (let i = 0; i < cuts.length - 1; i++) {
        const a = cuts[i], b = cuts[i + 1]; if (b <= a) continue;
        const cov = chunks.filter((c) => c.a <= a && c.b >= b);
        const seg = esc(TEXT.slice(a, b)).replace(/^# (.*)$/gm, "<b>$1</b>");
        if (!cov.length) { html += `<span style="opacity:.45">${seg}</span>`; continue; }
        const c0 = cov[0];
        const isTop = st.q && cov.some((c) => c.i === top[0]);
        const dim = st.q && !cov.some((c) => top.includes(c.i));
        const bg = cov.length > 1 ? `repeating-linear-gradient(45deg, color-mix(in srgb, var(--series-${(c0.i % 2) ? 4 : 1}) 30%, transparent) 0 5px, color-mix(in srgb, var(--series-${(cov[1].i % 2) ? 4 : 1}) 30%, transparent) 5px 10px)` : `color-mix(in srgb, var(--series-${(c0.i % 2) ? 4 : 1}) ${isTop ? 34 : 18}%, transparent)`;
        const ev = a >= evA && b <= evB && evA >= 0;
        html += `<span${isTop ? " data-top" : ""} title="chunk ${cov.map((c) => c.i + 1).join(" & ")}" style="background:${bg};${dim ? "opacity:.35;" : ""}${isTop ? "outline:1px solid var(--accent);" : ""}${ev ? "text-decoration:underline 2px var(--series-3);font-weight:600;" : ""}border-radius:2px">${seg}</span>`;
      }
      lab.R("doc").innerHTML = html;
      const box = lab.R("doc").parentElement, tgt = box.querySelector("[data-top]");
      box.scrollTop = tgt ? box.scrollTop + tgt.getBoundingClientRect().top - box.getBoundingClientRect().top - 50 : 0;
      lab.R("cap").innerHTML = st.q ? `query: <b>${esc(st.q.qa.q)}</b> · outlined = top-1 chunk, faded = not in top 3 · underlined = evidence` : `${chunks.length} chunks · alternating colours · striped = overlap between neighbouring chunks`;
      const sizes = chunks.map((c) => c.w);
      lab.readout(`<div class="kv"><span>chunks</span><b>${chunks.length}</b><span>words min / avg / max</span><b>${Math.min(...sizes)} / ${fmt(sizes.reduce((a, b) => a + b, 0) / sizes.length, 0)} / ${Math.max(...sizes)}</b><span>index size (words)</span><b>${sizes.reduce((a, b) => a + b, 0)}${p.kind === "contextual" ? " + prefixes" : ""}</b>${st.q ? `<span>top-1 chunk</span><b>#${top[0] + 1} (${chunks[top[0]].w} words)</b>` : ""}</div>`);
    }
    lab.watch(["kind", "size", "overlap"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("chunking", {
    traits: { stage: "application", year: "2023", level: 1, math: 0, prod: 3, trend: false },
    tex: [
      { name: "Fixed windows", tex: "c_k=w_{[ks,\\ ks+N)},\\ s=N(1-o)" },
      { name: "Semantic breakpoints", tex: "\\text{cut after } i\\ \\text{if}\\ \\cos(e_i,e_{i+1})<\\theta" },
      { name: "Contextual chunk", tex: "\\tilde c_k=\\text{context}(D,c_k)\\,\\|\\,c_k" },
      { name: "Hit rate", tex: "\\text{hit@}k=\\Pr[\\text{evidence}\\subseteq\\text{top-}k\\text{ chunks}]" },
    ],
    complexity: { train: "none", predict: "O(\\text{doc length})\\ \\text{(semantic: + 1 embedding per sentence)}", memory: "\\#\\text{chunks}\\times(\\text{vector}+\\text{text})", note: "Overlap multiplies index size by about 1/(1−o). Contextual prefixes cost one LLM call per chunk at indexing time (cheap with prompt caching of the document)." },
    history: [
      { year: "2020", text: "<b>Lewis et al.</b>: RAG retrieves 100-word Wikipedia passages; <b>DPR</b> uses the same passage unit." },
      { year: "2023", text: "LangChain / LlamaIndex popularise recursive and sentence-window splitters; semantic chunking appears." },
      { year: "2024", text: "<b>Anthropic Contextual Retrieval</b> (Sept): contextual embeddings + contextual BM25 cut retrieval failures substantially; <b>late chunking</b> (Jina) embeds the whole document then pools per chunk." },
      { year: "2025-26", text: "Layout-aware parsing (tables, figures, PDFs as images), long-context embedding models and agentic retrieval reduce but do not remove the need for good chunking." },
    ],
    libraries: [["LangChain", "RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)"], ["LlamaIndex", "SentenceSplitter / SemanticSplitterNodeParser(embed_model=...)"], ["chonkie", "lightweight chunkers (token, sentence, semantic, late)"]],
    related: [{ id: "hybrid-search", why: "how chunks are retrieved" }, { id: "rag-pipeline", why: "where chunking sits" }, { id: "rag-evals", why: "measure retrieval quality" }, { id: "advanced-rag", why: "multimodal and graph-based alternatives" }, { id: "embeddings", why: "why long chunks blur" }],
  });

  MLApp.register({
    id: "chunking",
    name: "Chunking Strategies",
    category: "Retrieval-Augmented Generation",
    tagline: "how you cut decides what you find",
    description: "Split a small owner's manual five ways (fixed windows with overlap, sentence packing, recursive structure-aware, semantic breakpoints, contextual prefixes) and see chunk boundaries on the text. Retrieval really runs per chunk, and a hit-rate table compares the strategies at any chunk size.",
    info: {
      type: "Data preparation for retrieval - splitting documents into retrievable units.",
      scenario: "Every RAG system over documents longer than a few paragraphs.",
      inputs: "Parsed documents (text plus structure), a target chunk size, overlap.",
      output: "Chunks (with metadata such as source, section, page) ready to embed and index.",
      intuition: {
        definition: "Search engines and embeddings match a question against pieces of text. Make pieces too big and each covers many topics, so it matches nothing sharply; too small and the answer gets separated from what it is about. Good chunking keeps each fact together with enough context to be recognisable.",
        steps: ["Parse the document and keep structure (headings, lists, tables).", "Split along the strongest natural boundaries that fit the size.", "Optionally overlap or add a context prefix.", "Attach metadata (source, section, page).", "Embed / index; evaluate hit rate on real questions."],
        applications: ["Help-centre bots", "Legal and policy search", "Code search (split by function)", "Research assistants over PDFs"],
      },
      math: [
        { title: "Index growth with overlap", formula: "≈ 1 / (1 − o)", note: "25% overlap → 1.33× chunks." },
        { title: "Tokens sent to the LLM", formula: "k × chunk size", note: "Bigger chunks cost more per query." },
      ],
      pipeline: [{ label: "parse" }, { label: "split" }, { label: "context / metadata" }, { label: "embed + index" }, { label: "evaluate", accent: "green" }],
      assumptions: [{ name: "Facts are local", why: "A chunk can only answer what it contains.", check: "Multi-hop questions need graph or agentic retrieval." }],
      hyperparameters: [{ name: "chunk size", range: "100 - 1,000 tokens", increasing: "More context, less precise matching, more tokens.", strategy: "Start ~300-500 tokens; tune on your eval set." }, { name: "overlap", range: "0 - 25%", increasing: "Fewer split facts, bigger index.", strategy: "10-15% for fixed windows; 0 for structure-aware." }],
      metrics: ["Hit rate / recall@k of evidence", "Answer faithfulness downstream", "Index size and cost"],
      typicalUses: ["Any document RAG"],
      diagnostics: ["Answers cut off mid-fact → structure-aware splitting or overlap.", "Chunks retrieved but useless out of context → contextual prefixes, parent-document retrieval."],
      advantages: ["Cheap to change and measure", "Large effect on retrieval quality"],
      limitations: [{ name: "No universal best size", note: "", fix: "evaluate per corpus" }, { name: "Tables and figures break text splitters", note: "", fix: "layout-aware parsing or page-image retrieval (ColPali)" }],
      pitfalls: [{ problem: "Splitting PDFs extracted as raw text with broken lines", solution: "Parse layout first; clean headers/footers." }, { problem: "Dropping section titles", solution: "Keep them as metadata or prefixes: they are often the best keywords." }],
      workedExample: {
        setup: "Spec text: “The NB-220X commuter has a 250W hub motor… It weighs 22 kg…”. Fixed 10-word windows.",
        steps: ["Window 2 starts at “It weighs 22 kg and supports riders up to 120 kg.”", "Query “How heavy is the NB-220X?”: window 2 contains the answer but not the model name.", "BM25 and embeddings both match window 1 (has ‘NB-220X’) instead.", "Contextual prefix “[section: NB-220X specifications]” on window 2 fixes it."],
        result: "Context prefix turns a miss into a hit",
      },
      quickRef: [{ name: "Default", formula: "recursive, ~400 tokens" }, { name: "Overlap", formula: "10-15% (fixed)" }, { name: "Boost", formula: "contextual prefix" }],
      code: `from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100,
                                          separators=["\\n\\n", "\\n", ". ", " "])
chunks = splitter.create_documents([manual_text], metadatas=[{"source": "manual.pdf"}])
# contextual retrieval: prepend a short LLM-written context to each chunk before indexing
ctx = [llm(f"<doc>{manual_text}</doc> Situate this chunk in one sentence: {c.page_content}") for c in chunks]`,
      whyChain: [
        { q: "Why not just embed whole documents?", a: "One vector for a 20-page document averages many topics, so specific questions match poorly, and retrieving it would flood the LLM with irrelevant text." },
        { q: "Why does a context prefix help so much?", a: "Chunks often refer to their subject implicitly (‘it’, ‘this model’). The prefix restores the missing keywords for BM25 and the missing meaning for embeddings." },
      ],
    },
    mount,
  });
})();
