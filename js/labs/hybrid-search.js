(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = LLM.DOCS, IDS = DOCS.map((d) => d.id);
  function search(q, P) {
    const B = LLM.bm25(DOCS, { k1: P.k1, b: P.b });
    const bs = B.score(q), ds = LLM.denseScores(DOCS, q);
    const br = LLM.rankOf(bs, { positive: true }), dr = LLM.rankOf(ds);
    let fused;
    if (P.fuse === "rrf") fused = LLM.rrf([br.rank, dr.rank], IDS, P.k);
    else {
      const mm = (arr) => { const v = arr.map((x) => x.s), lo = Math.min(...v), hi = Math.max(...v); return Object.fromEntries(arr.map((x) => [x.id, hi - lo < 1e-12 ? 0 : (x.s - lo) / (hi - lo)])); };
      const nb = mm(bs), nd = mm(ds);
      fused = IDS.map((id) => ({ id, s: P.alpha * nd[id] + (1 - P.alpha) * nb[id] }));
    }
    const fr = LLM.rankOf(fused);
    return { B, bs, ds, br, dr, fused, fr, qt: B.qTokens(q) };
  }
  function metrics(P) {
    const out = { bm25: [], dense: [], hybrid: [] };
    for (const qa of LLM.QA) {
      const r = search(qa.q, P), g = qa.gold[0];
      out.bm25.push(r.br.rank[g] || 99); out.dense.push(r.dr.rank[g]); out.hybrid.push(r.fr.rank[g]);
    }
    const agg = (ranks) => ({ r1: ranks.filter((x) => x <= 1).length / ranks.length, r3: ranks.filter((x) => x <= 3).length / ranks.length, mrr: ranks.reduce((s, x) => s + (x < 99 ? 1 / x : 0), 0) / ranks.length });
    return { bm25: agg(out.bm25), dense: agg(out.dense), hybrid: agg(out.hybrid), raw: out };
  }

  function buildFrames(P) {
    const qa = LLM.QA[P.qi], r = search(qa.q, P), g = qa.gold[0];
    const frames = [];
    const idf = r.qt.map((w) => [w, r.B.idf(w), r.B.df.get(w) || 0]);
    frames.push({ phase: "lexical", major: true, title: `Lexical: tokenise the query → ${r.qt.map((w) => `“${w}”`).join(", ") || "(no content words)"}`, text: `Stop words removed and words lightly stemmed. Rare terms get high IDF: ${idf.length ? idf.map(([w, v, df]) => `${w} appears in ${df}/${DOCS.length} docs (idf ${fmt(v, 2)})`).join("; ") : "nothing to match"}.`, tex: "\\text{idf}(w)=\\ln\\Big(1+\\frac{N-n_w+0.5}{n_w+0.5}\\Big)", st: { col: "bm25" } });
    frames.push({ phase: "lexical", title: `BM25 ranking: gold doc ${g} at ${r.br.rank[g] ? "#" + r.br.rank[g] : "no match"}`, text: "BM25 rewards query terms that are rare in the corpus and frequent in the document, with saturation (k₁) and length normalisation (b). It is exact: codes like E07 or NB-410T match perfectly; paraphrases (“send back” vs “return”) do not match at all.", tex: "\\text{BM25}(q,d)=\\sum_{w\\in q}\\text{idf}(w)\\frac{f_{w,d}(k_1+1)}{f_{w,d}+k_1(1-b+b\\,|d|/\\overline{|d|})}", st: { col: "bm25" } });
    frames.push({ phase: "dense", major: true, title: `Dense (semantic): gold doc ${g} at #${r.dr.rank[g]}`, text: "Embed query and documents into one vector space and rank by cosine. Meaning matches even with no shared words (stolen ↔ theft, bicycle ↔ bike), but exact identifiers blur: to an embedding, E07 and E12 look alike.", tex: "s(q,d)=\\cos\\big(f(q),f(d)\\big)", st: { col: "dense" } });
    const rb = r.br.rank[g], rd = r.dr.rank[g];
    frames.push({ phase: "fuse", major: true, title: P.fuse === "rrf" ? `Reciprocal rank fusion (k = ${P.k})` : `Weighted fusion α = ${P.alpha}`, text: P.fuse === "rrf" ? `Ignore raw scores (they live on different scales) and add 1/(k + rank) from each list. For ${g}: ${rb ? `1/(${P.k}+${rb})` : "0 (no BM25 match)"} + 1/(${P.k}+${rd}) = ${fmt((rb ? 1 / (P.k + rb) : 0) + 1 / (P.k + rd), 4)}. Documents ranked well by both lists rise to the top.` : "Min-max normalise each score list to [0, 1], then mix: α·dense + (1−α)·BM25. Needs tuning and is sensitive to score distributions; RRF is the robust default.", tex: P.fuse === "rrf" ? "\\text{RRF}(d)=\\sum_{r\\in\\{\\text{bm25},\\text{dense}\\}}\\frac{1}{k+\\text{rank}_r(d)}" : "s(d)=\\alpha\\,\\hat s_{\\text{dense}}(d)+(1-\\alpha)\\,\\hat s_{\\text{bm25}}(d)", st: { col: "hybrid" } });
    frames.push({ phase: "fuse", title: `Hybrid result: gold doc ${g} at #${r.fr.rank[g]}`, text: `BM25 #${rb || "–"}, dense #${rd}, hybrid #${r.fr.rank[g]}. Hybrid is rarely the best on every single query, but it is rarely terrible: it fails only when both retrievers fail. Next stage: a reranker re-scores the fused top-k.`, tex: "", st: { col: "hybrid" } });
    const M = metrics(P);
    frames.push({ phase: "eval", major: true, title: `Across all ${LLM.QA.length} questions: MRR BM25 ${fmt(M.bm25.mrr, 2)} · dense ${fmt(M.dense.mrr, 2)} · hybrid ${fmt(M.hybrid.mrr, 2)}`, text: "Each retriever has blind spots: BM25 misses paraphrases, dense misses identifiers. On real enterprise corpora hybrid search plus a reranker is the standard recipe. Change k₁, b, k or α and watch the scoreboard.", tex: "\\text{MRR}=\\frac1{|Q|}\\sum_q\\frac1{\\text{rank}_q}", st: { col: "eval" } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "hyb", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div class="g3" data-r="cols"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "query", html: ui.select("qi", "question", LLM.QA.map((q, i) => [i, q.q]), 8) },
        { title: "BM25", html: ui.range("k1", "k₁ (tf saturation)", 0.2, 3, 0.1, 1.2) + ui.range("b", "b (length norm.)", 0, 1, 0.05, 0.75) },
        { title: "fusion", html: ui.select("fuse", "method", [["rrf", "reciprocal rank fusion"], ["lin", "weighted (min-max)"]], "rrf") + ui.range("k", "RRF k", 1, 100, 1, 60) + ui.range("alpha", "α (dense weight)", 0, 1, 0.05, 0.5) },
      ],
      phases: { lexical: { label: "lexical (BM25)", color: 4 }, dense: { label: "dense", color: 0 }, fuse: { label: "fusion", color: 3 }, eval: { label: "evaluation", color: 2 } },
      panels: [{ id: "map", title: "semantic map", sub: "PCA of document embeddings + query", html: `<div data-r="map"></div>` }, { id: "sc", title: "scoreboard (all questions)", html: `<div data-r="sc"></div>` }],
      onFrame: render,
    });
    const P = () => ({ qi: +lab.val("qi"), k1: lab.val("k1"), b: lab.val("b"), fuse: lab.val("fuse"), k: lab.val("k"), alpha: lab.val("alpha") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); side(); }
    function side() {
      const p = P(), M = metrics(p), qa = LLM.QA[p.qi];
      const rows = [["BM25", M.bm25, col(4)], ["dense", M.dense, col(0)], ["hybrid", M.hybrid, col(3)]];
      lab.R("sc").innerHTML = `<div class="sub-cap">recall@1</div>${LLM.pbars(rows.map(([l, m, c]) => ({ l, v: m.r1, color: c })), { max: 1, w: 120 })}<div class="sub-cap" style="margin-top:6px">recall@3</div>${LLM.pbars(rows.map(([l, m, c]) => ({ l, v: m.r3, color: c })), { max: 1, w: 120 })}<div class="sub-cap" style="margin-top:6px">MRR</div>${LLM.pbars(rows.map(([l, m, c]) => ({ l, v: m.mrr, text: fmt(m.mrr, 2), color: c })), { max: 1, w: 120 })}`;
      // PCA map
      const E = DOCS.map((d) => LLM.embedText(d.title + " " + d.text, { unk: 0.3, codes: true }));
      const qv = LLM.embedText(qa.q, { unk: 0.3, codes: true });
      const pc = LLM.pca2(E.concat([qv]));
      const pts = pc.points;
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const W = 300, H = 200, sx = d3.scaleLinear().domain(d3.extent(xs)).range([30, W - 50]), sy = d3.scaleLinear().domain(d3.extent(ys)).range([H - 16, 16]);
      const r = search(qa.q, p);
      let s = `<svg class="lab-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px">`;
      DOCS.forEach((d, i) => { const gold = qa.gold.includes(d.id); s += `<circle cx="${sx(xs[i])}" cy="${sy(ys[i])}" r="${gold ? 5.5 : 4}" fill="${gold ? col(2) : col(0)}" opacity="${0.35 + 0.65 * Math.max(0, r.ds[i].s)}"/><text x="${sx(xs[i]) + 7}" y="${sy(ys[i]) + 3}" class="lbl" style="font-size:9.5px">${d.id}</text>`; });
      const qi = DOCS.length; s += `<path d="M${sx(xs[qi])},${sy(ys[qi]) - 7}l6,11h-12z" fill="${col(3)}"/><text x="${sx(xs[qi]) + 8}" y="${sy(ys[qi]) + 3}" class="lbl-strong" style="font-size:10px">query</text></svg>`;
      lab.R("map").innerHTML = s + `<div class="note">2-D projection of the toy embeddings; opacity = cosine to the query. Green = gold document.</div>`;
    }
    function hlText(text, terms) { return esc(text).replace(/[A-Za-z0-9₹][A-Za-z0-9\-]*/g, (w) => (terms.includes(LLM.stem(w.toLowerCase())) ? `<mark>${w}</mark>` : w)); }
    function render(f) {
      const p = P(), qa = LLM.QA[p.qi], r = search(qa.q, p), c = f.st.col;
      lab.R("cap").innerHTML = `query: <b>${esc(qa.q)}</b> · gold: <b>${qa.gold[0]}</b> (${esc(DOCS.find((d) => d.id === qa.gold[0]).title)})`;
      const list = (title, order, rank, scoreFmt, on, terms) => `<div class="${on ? "" : "dimtxt"}" style="${on ? "" : "opacity:.45"}"><div class="sub-cap">${title}</div><div class="rank-list">${order.slice(0, 5).map((x, k) => { const d = DOCS.find((dd) => dd.id === x.id); const gold = qa.gold.includes(x.id); return `<div class="doc-card${gold ? " hit" : ""}${k === 0 && on ? " on" : ""}"><div class="dc-head"><span>#${k + 1}</span><b>${d.id}</b><span>${esc(d.title)}</span><span class="dc-score">${scoreFmt(x)}</span></div>${on && k < 2 ? `<div style="font-size:11px">${terms ? hlText(d.text, terms) : esc(d.text.slice(0, 110)) + "…"}</div>` : ""}</div>`; }).join("")}</div></div>`;
      const bOrder = r.br.order.filter((x) => x.s > 0);
      lab.R("cols").innerHTML = list(`BM25 (${bOrder.length} docs match)`, bOrder.length ? bOrder : [], r.br.rank, (x) => fmt(x.s, 2), c === "bm25" || c === "hybrid" || c === "eval", r.qt) + list("dense (cosine)", r.dr.order, r.dr.rank, (x) => fmt(x.s, 3), c === "dense" || c === "hybrid" || c === "eval", null) + list(p.fuse === "rrf" ? "hybrid (RRF)" : "hybrid (weighted)", r.fr.order, r.fr.rank, (x) => fmt(x.s, p.fuse === "rrf" ? 4 : 3), c === "hybrid" || c === "eval", null);
      const g = qa.gold[0];
      lab.readout(`<div class="kv"><span>gold rank: BM25</span><b>${r.br.rank[g] || "–"}</b><span>gold rank: dense</span><b>${r.dr.rank[g]}</b><span>gold rank: hybrid</span><b>${r.fr.rank[g]}</b><span>avg doc length</span><b>${fmt(r.B.avgdl, 1)} terms</b></div>`);
    }
    lab.watch(["qi", "k1", "b", "fuse", "k", "alpha"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("hybrid-search", {
    traits: { stage: "application", year: "2009", level: 1, math: 2, prod: 3, trend: true },
    tex: [
      { name: "BM25", tex: "\\sum_{w\\in q}\\text{idf}(w)\\frac{f_{w,d}(k_1+1)}{f_{w,d}+k_1(1-b+b|d|/\\text{avgdl})}" },
      { name: "Dense", tex: "s(q,d)=\\frac{f(q)^\\top f(d)}{\\lVert f(q)\\rVert\\lVert f(d)\\rVert}" },
      { name: "RRF", tex: "\\text{RRF}(d)=\\sum_r\\frac{1}{k+\\text{rank}_r(d)},\\ k=60" },
      { name: "Learned sparse (SPLADE)", tex: "w_j=\\max_i\\log\\big(1+\\text{ReLU}(\\text{MLM-logit}_{ij})\\big)" },
    ],
    complexity: { train: "BM25: none · dense: embedding model training", predict: "BM25: inverted index O(\\text{postings}) · dense: ANN O(\\log N)", memory: "inverted index + N\\times d\\ \\text{vectors}", note: "Both retrievers run in parallel; fusion is O(k). Hybrid typically adds little latency over dense alone." },
    history: [
      { year: "1972-94", text: "<b>Spärck Jones</b>: IDF (1972); <b>Robertson et al.</b>: Okapi BM25 at TREC (1994)." },
      { year: "2009", text: "<b>Cormack, Clarke & Büttcher</b>: reciprocal rank fusion beats Condorcet and individual systems." },
      { year: "2019-20", text: "<b>Sentence-BERT</b> and <b>DPR</b>: dense bi-encoder retrieval; <b>BEIR</b> (2021) shows BM25 remains a strong zero-shot baseline." },
      { year: "2021-22", text: "<b>SPLADE</b>: learned sparse retrieval; <b>E5</b>, <b>GTE</b>, <b>BGE</b> general-purpose embedders; MTEB benchmark." },
      { year: "2024-26", text: "Hybrid search is built into most vector databases and search engines (Elasticsearch/OpenSearch, Vespa, Weaviate, Qdrant, pgvector + full-text); multi-vector and Matryoshka embeddings widely used." },
    ],
    libraries: [["rank_bm25", "BM25Okapi(tokenized_corpus).get_scores(query_tokens)"], ["sentence-transformers", "util.semantic_search(q_emb, corpus_emb, top_k=10)"], ["Elasticsearch / OpenSearch", "retriever: { rrf: { retrievers: [ {standard: {...}}, {knn: {...}} ] } }"], ["Qdrant", "query_points(prefetch=[sparse, dense], query=FusionQuery(fusion=Fusion.RRF))"]],
    related: [{ id: "vector-search", why: "how dense retrieval scales" }, { id: "reranking", why: "the next stage" }, { id: "embeddings", why: "where the vectors come from" }, { id: "chunking", why: "what gets indexed" }, { id: "rag-evals", why: "recall@k and MRR" }],
  });

  MLApp.register({
    id: "hybrid-search",
    name: "Hybrid Search: BM25 + Dense + RRF",
    category: "Retrieval-Augmented Generation",
    tagline: "lexical + semantic search, fused",
    isNew: true,
    description: "Run real BM25 and toy dense retrieval side by side over a 12-article help centre, see per-term BM25 contributions and a semantic map, fuse the rankings with reciprocal rank fusion or weighted scores, and compare recall and MRR for all three across 13 questions.",
    info: {
      type: "Retrieval method - combine lexical (keyword) and dense (semantic embedding) retrieval and fuse their rankings.",
      scenario: "First-stage retrieval for RAG, site search and enterprise search where queries mix exact identifiers and natural-language paraphrases.",
      inputs: "A query; an inverted index and a vector index over the same chunks.",
      output: "A single ranked list of candidate chunks.",
      intuition: {
        definition: "Keyword search finds documents that share the query's words, perfect for product codes and names, useless for paraphrases. Semantic search finds documents that mean the same thing, great for paraphrases, fuzzy on exact codes. Run both and merge: documents that either one ranks highly make the shortlist.",
        steps: ["Tokenise query; score with BM25 on the inverted index.", "Embed query; nearest neighbours in the vector index.", "Fuse the two ranked lists (RRF or weighted).", "Pass the top-k to a reranker or the LLM."],
        applications: ["RAG over manuals, tickets, code", "E-commerce search", "Legal / patent search", "Semantic search UIs"],
      },
      math: [
        { title: "IDF", formula: "ln(1 + (N − n + 0.5)/(n + 0.5))", note: "Rare words matter more." },
        { title: "RRF", formula: "Σ 1/(k + rank)", note: "Scale-free; k = 60 is the usual default." },
        { title: "Cosine", formula: "q·d / (‖q‖‖d‖)", note: "Normalised embeddings → dot product." },
      ],
      pipeline: [{ label: "query" }, { label: "BM25 ‖ dense" }, { label: "fuse (RRF)" }, { label: "top-k" }, { label: "rerank", accent: "green" }],
      assumptions: [{ name: "Same chunking in both indexes", why: "Fusion matches by chunk id.", check: "One chunk table, two indexes." }],
      hyperparameters: [{ name: "k₁, b", range: "1.2-2.0, 0.75", increasing: "k₁: slower tf saturation; b: stronger length penalty.", strategy: "Defaults are fine; tune on your eval set." }, { name: "RRF k", range: "10 - 100", increasing: "Flatter contribution of top ranks.", strategy: "60." }, { name: "α (weighted)", range: "0 - 1", increasing: "More semantic.", strategy: "Tune; prefer RRF if unsure." }],
      metrics: ["Recall@k (did the gold chunk make the shortlist?)", "MRR, nDCG@k", "Latency p95"],
      typicalUses: ["Default first stage for production RAG"],
      diagnostics: ["Misses on IDs/codes → increase lexical weight or add exact-match filters.", "Misses on paraphrase → better embedding model or query rewriting."],
      advantages: ["Robust across query types", "Cheap: both indexes are standard", "RRF needs no score calibration"],
      limitations: [{ name: "Both can miss", note: "e.g. answer phrased very differently and with no shared terms", fix: "query rewriting, HyDE, rerankers" }],
      pitfalls: [{ problem: "Adding raw BM25 and cosine scores", solution: "They are on different scales: use RRF or normalise first." }, { problem: "Different tokenisation between indexing and query", solution: "Use the same analyzer (stemming, stop words) on both sides." }],
      workedExample: {
        setup: "Gold doc is #3 in BM25 and #1 in dense; a distractor is #1 in BM25 and #8 in dense. k = 60.",
        steps: ["Gold: 1/63 + 1/61 = 0.01587 + 0.01639 = 0.03226.", "Distractor: 1/61 + 1/68 = 0.01639 + 0.01471 = 0.03110.", "Gold wins after fusion."],
        result: "RRF prefers consistent agreement over a single first place",
      },
      quickRef: [{ name: "Lexical", formula: "BM25" }, { name: "Semantic", formula: "cosine of embeddings" }, { name: "Fuse", formula: "RRF, k = 60" }],
      code: `from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
bm25 = BM25Okapi([tok(c) for c in chunks])
enc = SentenceTransformer("BAAI/bge-small-en-v1.5"); C = enc.encode(chunks, normalize_embeddings=True)
def hybrid(q, k=60, top=10):
    b = bm25.get_scores(tok(q)).argsort()[::-1]
    d = (C @ enc.encode(q, normalize_embeddings=True)).argsort()[::-1]
    s = {}
    for ranks in (b, d):
        for r, i in enumerate(ranks[:100]): s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=s.get, reverse=True)[:top]`,
      whyChain: [
        { q: "Why is BM25 still competitive with neural retrieval?", a: "Many real queries hinge on rare exact terms (names, codes, versions). BM25 handles those perfectly and generalises to any domain without training; dense models can be out of domain." },
        { q: "Why fuse ranks instead of scores?", a: "BM25 scores are unbounded and corpus-dependent, cosines sit in [−1, 1] and cluster tightly. Ranks put both on the same footing with no calibration." },
      ],
    },
    mount,
  });
})();
