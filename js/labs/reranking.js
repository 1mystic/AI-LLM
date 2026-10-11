(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = LLM.DOCS, IDS = DOCS.map((d) => d.id);
  const B = LLM.bm25(DOCS);
  const unit = (v) => { const n = LLM.norm(v) || 1; return v.map((x) => x / n); };
  const toks = (t) => LLM.words(t).filter((w) => !LLM.STOP.has(w));
  const tokVec = (w) => unit(LLM.wordVec(w));
  function firstStage(q, K) {
    const br = LLM.rankOf(B.score(q), { positive: true }).rank, dr = LLM.rankOf(LLM.denseScores(DOCS, q)).rank;
    return LLM.rankOf(LLM.rrf([br, dr], IDS)).order.slice(0, K).map((x) => DOCS.find((d) => d.id === x.id));
  }
  // ColBERT-style late interaction: every query token finds its best-matching doc token.
  function maxsim(q, d) {
    const qt = toks(q), dt = toks(d.title + " " + d.text);
    const QV = qt.map(tokVec), DV = dt.map(tokVec);
    const M = QV.map((a) => DV.map((b) => LLM.dot(a, b)));
    const best = M.map((r) => LLM.argmax(r));
    const score = M.reduce((s, r, i) => s + r[best[i]], 0);
    return { qt, dt, M, best, score, norm: score / Math.max(1, qt.length) };
  }
  // Paraphrase knowledge a trained cross-encoder picks up from data (toy table).
  const PARA = [[/send .*back|return/, ["return", "refund"]], [/for (my )?money|money back|pays? out/, ["refund", "claim", "paid"]], [/not detected|no connection/, ["communication", "fault", "contact"]], [/stolen|theft/, ["theft"]], [/crash|accident/, ["accident"]], [/serviced|mechanic/, ["service", "servic"]], [/protected|insur/, ["cover"]], [/how often/, ["every"]], [/exchange|trade/, ["trade", "credit"]], [/charge take|full charge/, ["hour"]]];
  // A toy cross-encoder: joint features of the (query, doc) pair standing in for a trained model.
  function cross(q, d) {
    const ms = maxsim(q, d);
    const qt = B.qTokens(q), dtok = new Set(LLM.irTokens(d.title + " " + d.text));
    const idfHit = qt.filter((w) => dtok.has(w)).reduce((s, w) => s + B.idf(w), 0) / Math.max(1, qt.reduce((s, w) => s + B.idf(w), 0));
    const ql = q.toLowerCase(), dl = (d.title + " " + d.text);
    let type = 0;
    if (/how long|how often|when|open/.test(ql)) type = /\b(hours?|days?|months?|minutes?|km|am|pm|monday|saturday)\b/i.test(dl) ? 1 : 0;
    else if (/how much|cost|price|money|pays?|credit/.test(ql)) type = /[₹$]|refund|credit|cover/i.test(dl) ? 1 : 0;
    else if (/what does|mean|what should|do i need/.test(ql)) type = /\bmeans?\b|indicates|should|do not need|remove|stop/i.test(dl) ? 1 : 0;
    else if (/range|weigh|heavy/.test(ql)) type = /\bkm\b|kg/.test(dl) ? 1 : 0;
    else if (/who/.test(ql)) type = /partner|with [A-Z]/.test(dl) ? 1 : 0;
    const pats = PARA.filter(([re]) => re.test(ql));
    const para = pats.length ? pats.filter(([, ws]) => ws.some((w) => [...dtok].some((t) => t.startsWith(w)))).length / pats.length : 0;
    const s = 0.45 * ms.norm + 0.3 * idfHit + 0.15 * type + 0.22 * para;
    return { s, parts: { semantic: 0.45 * ms.norm, lexical: 0.3 * idfHit, "answer type": 0.15 * type, paraphrase: 0.22 * para } };
  }
  const RR = {
    bi: { name: "bi-encoder (single vector)", c: 0, score: (q, d) => LLM.cos(LLM.embedText(q, { unk: 0.3, codes: true }), LLM.embedText(d.title + " " + d.text, { unk: 0.3, codes: true })) },
    colbert: { name: "late interaction (ColBERT MaxSim)", c: 4, score: (q, d) => maxsim(q, d).score },
    cross: { name: "cross-encoder (toy)", c: 3, score: (q, d) => cross(q, d).s },
  };
  // shared with the RAG pipeline lab
  LLM.toyCross = (q, d) => cross(q, d).s;
  const mrrOf = (ranks) => ranks.reduce((s, r) => s + (r ? 1 / r : 0), 0) / ranks.length;
  const ndcg = (order, gold, k = 5) => { const i = order.slice(0, k).findIndex((d) => gold.includes(d.id)); return i < 0 ? 0 : 1 / Math.log2(i + 2); };
  function evalAll(K) {
    const res = { first: [], bi: [], colbert: [], cross: [] }, nd = { first: [], bi: [], colbert: [], cross: [] };
    for (const qa of LLM.QA) {
      const c = firstStage(qa.q, K), g = qa.gold;
      const rk = (o) => { const i = o.findIndex((d) => g.includes(d.id)); return i < 0 ? 0 : i + 1; };
      res.first.push(rk(c)); nd.first.push(ndcg(c, g));
      for (const k of ["bi", "colbert", "cross"]) { const o = c.map((d) => ({ d, s: RR[k].score(qa.q, d) })).sort((a, b) => b.s - a.s).map((x) => x.d); res[k].push(rk(o)); nd[k].push(ndcg(o, g)); }
    }
    return Object.fromEntries(Object.keys(res).map((k) => [k, { mrr: mrrOf(res[k]), ndcg: nd[k].reduce((a, b) => a + b, 0) / nd[k].length, recall: res[k].filter((r) => r > 0).length / res[k].length }]));
  }

  function buildFrames(P) {
    const qa = LLM.QA[P.qi], cands = firstStage(qa.q, P.K), g = qa.gold[0];
    const rr = RR[P.rr];
    const scored = cands.map((d, i) => ({ d, first: i + 1, s: rr.score(qa.q, d) })).sort((a, b) => b.s - a.s).map((x, i) => ({ ...x, after: i + 1 }));
    const gb = cands.findIndex((d) => d.id === g) + 1, ga = (scored.find((x) => x.d.id === g) || {}).after || 0;
    const frames = [];
    frames.push({ phase: "first", major: true, title: `First stage (hybrid) returns ${P.K} candidates · gold ${g} at ${gb ? "#" + gb : "not retrieved"}`, text: "Retrieval must be fast over the whole corpus, so it uses cheap, independent encodings. It optimises recall: get the right chunk somewhere into the shortlist. A reranker then spends more compute on just these few candidates to fix the order.", tex: "C=\\text{top-}K\\ \\text{by hybrid score}", st: { view: "list", scored: null, cands } });
    frames.push({ phase: "bi", major: true, title: "Bi-encoder: one vector per text, compared once", text: "Query and document are encoded separately into one vector each; their interaction is a single dot product. Document vectors are precomputed, which is what makes first-stage search fast, but all detail must survive compression into one vector.", tex: "s(q,d)=\\langle f(q),\\,f(d)\\rangle", st: { view: "arch", which: "bi", cands } });
    const ms = maxsim(qa.q, DOCS.find((d) => d.id === g));
    frames.push({ phase: "colbert", major: true, title: `Late interaction (ColBERT): MaxSim over token vectors · ${g} scores ${fmt(ms.score, 2)}`, text: "Keep one vector per token. Each query token finds its most similar document token (row maxima, outlined); the score is the sum. Exact tokens match exactly, related tokens partly, and doc token vectors are still precomputable. The price is storage: one vector per token instead of per document.", tex: "s(q,d)=\\sum_{i\\in q}\\max_{j\\in d}\\ \\langle E_{q_i},E_{d_j}\\rangle", st: { view: "maxsim", ms, cands } });
    const cx = cross(qa.q, DOCS.find((d) => d.id === g));
    frames.push({ phase: "cross", major: true, title: "Cross-encoder: read query and document together", text: "Concatenate “[CLS] query [SEP] document” and run a full transformer; every query token attends to every document token, and a head outputs one relevance score. Most accurate, but nothing can be precomputed: one forward pass per (query, candidate) pair. Here a hand-built joint score (token similarity + rare-term overlap + answer-type match + a small paraphrase table) stands in for a trained model.", tex: "s(q,d)=w^\\top\\,\\text{BERT}([\\text{CLS}]\\,q\\,[\\text{SEP}]\\,d)_{\\text{CLS}}", st: { view: "arch", which: "cross", cx, cands } });
    frames.push({ phase: "rerank", major: true, title: `Reranked with ${rr.name}: gold ${g} ${gb ? `#${gb} → #${ga}` : "was not in the candidates"}`, text: gb ? (ga < gb ? "The reranker moved the right document up." : ga === gb ? "No change for the gold document here." : "Here the reranker made it worse: rerankers help on average, not on every query.") : "A reranker can only reorder what retrieval found: if recall@K misses, raise K or fix the first stage.", tex: "", st: { view: "slope", scored, cands } });
    const E = evalAll(P.K);
    frames.push({ phase: "eval", major: true, title: `All ${LLM.QA.length} questions: MRR first stage ${fmt(E.first.mrr, 2)} → ColBERT ${fmt(E.colbert.mrr, 2)} → cross-encoder ${fmt(E.cross.mrr, 2)}`, text: `Recall@${P.K} caps everything at ${(E.first.recall * 100).toFixed(0)}%. Caveat: the toy cross-encoder\u2019s features were written with this small question set in view, so its score illustrates the mechanism rather than proving it; on public benchmarks, cross-encoder reranking typically adds several nDCG points. Typical production setting: retrieve 50-200 with hybrid search, rerank to the top 5-10, send those to the LLM.`, tex: "\\text{nDCG@}k=\\frac1{\\text{IDCG}}\\sum_{i\\le k}\\frac{2^{rel_i}-1}{\\log_2(i+1)}", st: { view: "slope", scored, cands, E } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "rr", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div data-r="main"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "reranking", html: ui.select("qi", "question", LLM.QA.map((q, i) => [i, q.q]), 7) + ui.range("K", "candidates K", 3, 12, 1, 6) + ui.select("rr", "reranker", Object.entries(RR).map(([k, v]) => [k, v.name]), "cross") }],
      phases: { first: { label: "first stage", color: 6 }, bi: { label: "bi-encoder", color: 0 }, colbert: { label: "late interaction", color: 4 }, cross: { label: "cross-encoder", color: 3 }, rerank: { label: "rerank", color: 2 }, eval: { label: "evaluate", color: 5 } },
      panels: [{ id: "sc", title: "MRR / nDCG@5 over all questions", html: `<div data-r="sc"></div>` }, { id: "cost", title: "cost per query (K candidates, L-token docs)", html: `<div data-r="cost"></div>` }],
      onFrame: render,
    });
    const P = () => ({ qi: +lab.val("qi"), K: lab.val("K"), rr: lab.val("rr") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); side(); }
    function side() {
      const E = evalAll(P().K);
      const rows = [["first stage", E.first, col(6)], ["bi-encoder", E.bi, col(0)], ["ColBERT", E.colbert, col(4)], ["cross (toy)", E.cross, col(3)]];
      lab.R("sc").innerHTML = `<div class="sub-cap">MRR</div>` + LLM.pbars(rows.map(([l, e, c]) => ({ l, v: e.mrr, text: fmt(e.mrr, 2), color: c })), { max: 1, w: 110 }) + `<div class="sub-cap" style="margin-top:6px">nDCG@5</div>` + LLM.pbars(rows.map(([l, e, c]) => ({ l, v: e.ndcg, text: fmt(e.ndcg, 2), color: c })), { max: 1, w: 110 });
      const K = P().K;
      lab.R("cost").innerHTML = `<div class="kv"><span>bi-encoder</span><b>1 query encode + K dots</b><span>ColBERT</span><b>1 query encode + K·|q|·L dots; index stores L vectors/doc</b><span>cross-encoder</span><b>${K} transformer passes over (q + doc)</b><span>LLM listwise</span><b>1 long prompt with all ${K} docs</b></div>`;
    }
    function card(d, k, gold, extra = "") { return `<div class="doc-card${gold ? " hit" : ""}"><div class="dc-head"><span>#${k}</span><b>${d.id}</b><span>${esc(d.title)}</span><span class="dc-score">${extra}</span></div></div>`; }
    function render(f) {
      const st = f.st, p = P(), qa = LLM.QA[p.qi], g = qa.gold;
      lab.R("cap").innerHTML = `query: <b>${esc(qa.q)}</b> · gold: <b>${g[0]}</b>`;
      const el = lab.R("main");
      if (st.view === "list") el.innerHTML = `<div class="rank-list" style="max-width:520px">${st.cands.map((d, i) => card(d, i + 1, g.includes(d.id), "hybrid")).join("")}</div>`;
      else if (st.view === "arch") {
        const arch = st.which === "bi" ? `<div class="g2"><div>${LLM.pipe([{ label: "query" }, { id: "e", label: "encoder" }, { label: "q vector" }], { active: "e" })}</div><div>${LLM.pipe([{ label: "doc" }, { id: "e", label: "encoder" }, { label: "d vector", sub: "precomputed" }], { active: "e" })}</div></div><div class="note" style="margin-top:8px">score = q · d (one dot product)</div>` : `${LLM.pipe([{ label: "[CLS] query [SEP] doc" }, { id: "t", label: "transformer", sub: "full cross-attention" }, { label: "relevance score" }], { active: "t" })}<div class="g4" style="margin-top:10px">${Object.entries(st.cx.parts).map(([k, v]) => `<div class="box"><h5>${k}</h5><div class="big-num">${fmt(v, 3)}</div></div>`).join("")}</div><div class="note">toy joint features for the gold document; a trained cross-encoder learns such interactions end to end</div>`;
        el.innerHTML = arch + `<div class="sub-cap" style="margin-top:12px">${st.which === "bi" ? "bi-encoder" : "cross-encoder (toy)"} scores for each candidate</div>` + LLM.pbars(st.cands.map((d) => ({ l: `${d.id} ${d.title}`, v: RR[st.which].score(qa.q, d), text: fmt(RR[st.which].score(qa.q, d), 3), on: g.includes(d.id) })), { pct: false, w: 220 });
      } else if (st.view === "maxsim") {
        const ms = st.ms, show = ms.dt.slice(0, 24);
        el.innerHTML = `<div class="sub-cap">query tokens × document tokens (first ${show.length}) · outlined = row max</div><div data-r="mx" class="hscroll"></div>`;
        const M = ms.M.map((r) => r.slice(0, show.length));
        Lab.matrix(lab.R("mx"), { cell: 24, labelW: 70, labelH: 54, showValues: false }).set(M, { rowL: ms.qt, colL: show.map((w) => w.slice(0, 6)), range: [-0.2, 1], hl: { cells: ms.best.map((j, i) => [i, j]).filter(([, j]) => j < show.length) } });
        lab.R("mx").querySelectorAll("text.mx-lab").forEach((t) => { if (+t.getAttribute("y") < 54) { const x = t.getAttribute("x"); t.setAttribute("transform", `rotate(-45 ${x} ${t.getAttribute("y")})`); t.setAttribute("text-anchor", "start"); } });
        el.insertAdjacentHTML("beforeend", `<div class="kv" style="margin-top:8px">${ms.qt.map((w, i) => `<span>${esc(w)} → ${esc(ms.dt[ms.best[i]])}</span><b>${fmt(ms.M[i][ms.best[i]], 2)}</b>`).join("")}<span>MaxSim total</span><b>${fmt(ms.score, 2)}</b></div>`);
      } else {
        const sc = st.scored, H = 30 * sc.length + 20;
        let s = `<svg class="lab-svg" viewBox="0 0 560 ${H}" style="width:100%;max-width:560px;background:transparent;border:0"><text x="120" y="12" class="lbl" text-anchor="middle">first stage</text><text x="440" y="12" class="lbl" text-anchor="middle">after ${esc(RR[p.rr].name.split(" (")[0])}</text>`;
        sc.forEach((x) => { const y1 = 20 + (x.first - 1) * 30 + 12, y2 = 20 + (x.after - 1) * 30 + 12, gold = g.includes(x.d.id); s += `<line x1="200" y1="${y1}" x2="360" y2="${y2}" stroke="${gold ? col(2) : "var(--text-faint)"}" stroke-width="${gold ? 2.5 : 1}"/>`; });
        st.cands.forEach((d, i) => { s += `<text x="195" y="${20 + i * 30 + 16}" text-anchor="end" class="${g.includes(d.id) ? "lbl-strong" : "lbl"}">#${i + 1} ${d.id} ${esc(d.title.slice(0, 18))}</text>`; });
        sc.forEach((x) => { s += `<text x="365" y="${20 + (x.after - 1) * 30 + 16}" class="${g.includes(x.d.id) ? "lbl-strong" : "lbl"}">#${x.after} ${x.d.id} ${esc(x.d.title.slice(0, 18))} (${fmt(x.s, 2)})</text>`; });
        el.innerHTML = s + "</svg>";
      }
      lab.readout(`<div class="kv"><span>candidates</span><b>${p.K}</b><span>reranker</span><b>${esc(RR[p.rr].name.split(" (")[0])}</b>${st.E ? `<span>MRR first → reranked</span><b>${fmt(st.E.first.mrr, 2)} → ${fmt(st.E[p.rr].mrr, 2)}</b>` : ""}</div>`);
    }
    lab.watch(["qi", "K", "rr"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("reranking", {
    traits: { stage: "application", year: "2019", level: 2, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Bi-encoder", tex: "s(q,d)=\\langle f(q),f(d)\\rangle" },
      { name: "ColBERT MaxSim", tex: "s(q,d)=\\sum_{i}\\max_j\\langle E_{q_i},E_{d_j}\\rangle" },
      { name: "Cross-encoder", tex: "s(q,d)=w^\\top h_{[\\text{CLS}]}\\big(\\text{Transformer}([q;d])\\big)" },
      { name: "nDCG@k", tex: "\\frac{1}{\\text{IDCG}_k}\\sum_{i=1}^k\\frac{2^{rel_i}-1}{\\log_2(i+1)}" },
    ],
    complexity: { train: "pairwise / listwise ranking losses on labelled (q, d+, d−)", predict: "cross: K\\times O((|q|+L)^2)\\ \\text{per query}", memory: "ColBERT: L\\ \\text{vectors per doc (compressed in PLAID / ColBERTv2)}", note: "Reranking 100 candidates with a small cross-encoder adds tens of milliseconds on a GPU; LLM-based listwise reranking is more accurate still but far costlier." },
    history: [
      { year: "2019", text: "<b>Nogueira & Cho</b>: BERT as a passage re-ranker (monoBERT) tops MS MARCO." },
      { year: "2020", text: "<b>Khattab & Zaharia</b>: ColBERT (late interaction); <b>monoT5</b>." },
      { year: "2021-22", text: "<b>ColBERTv2</b> (residual compression), <b>PLAID</b> engine." },
      { year: "2023", text: "LLM rerankers: <b>RankGPT</b> (listwise, permutation generation), <b>RankZephyr</b>; commercial rerank APIs (Cohere Rerank)." },
      { year: "2024-26", text: "Multilingual and instruction-following rerankers (BGE-reranker, Jina, Voyage, Qwen3-Reranker family); <b>ColPali</b> brings late interaction to page images." },
    ],
    libraries: [["sentence-transformers", "CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2').predict([(q, d) for d in docs])"], ["RAGatouille / PyLate", "ColBERT indexing and MaxSim retrieval"], ["FlagEmbedding", "FlagReranker('BAAI/bge-reranker-v2-m3').compute_score(pairs)"]],
    related: [{ id: "hybrid-search", why: "the first stage" }, { id: "rag-pipeline", why: "where reranking sits" }, { id: "advanced-rag", why: "ColPali: late interaction on images" }, { id: "rag-evals", why: "nDCG and MRR" }, { id: "llm-judge", why: "LLM-as-reranker ≈ LLM-as-judge" }],
  });

  MLApp.register({
    id: "reranking",
    name: "Reranking: Bi-, Cross- & Late Interaction",
    category: "Retrieval-Augmented Generation",
    tagline: "spend compute on the shortlist",
    description: "Take a hybrid-search shortlist and re-order it with a bi-encoder, a ColBERT-style MaxSim late-interaction scorer (with its token-by-token matrix) or a cross-encoder stand-in. A slope chart shows rank changes, and MRR / nDCG@5 are computed over all questions.",
    info: {
      type: "Retrieval method - second-stage scoring of a small candidate set with a more expressive model.",
      scenario: "Improving precision of RAG and search after a fast first-stage retriever.",
      inputs: "A query and K candidate passages from first-stage retrieval.",
      output: "The candidates re-ordered by relevance (often truncated to the top n).",
      intuition: {
        definition: "Fast retrieval compresses each document into a vector before it ever sees the query, so it can be fooled by surface similarity. A reranker looks at the query and each candidate together, word against word, and judges relevance much more carefully, which is affordable because there are only a few dozen candidates.",
        steps: ["Retrieve K candidates (hybrid search).", "Score each (query, candidate) pair with the reranker.", "Sort; keep the top n.", "Send them to the LLM."],
        applications: ["RAG context selection", "Web and e-commerce search", "Question answering", "Deduplicating near-identical results"],
      },
      math: [
        { title: "Bi-encoder", formula: "f(q)·f(d)", note: "Independent encodings; precomputable." },
        { title: "Late interaction", formula: "Σ_i max_j E_qi·E_dj", note: "Token vectors; precomputable." },
        { title: "Cross-encoder", formula: "Transformer([q; d]) → score", note: "Joint; not precomputable." },
      ],
      pipeline: [{ label: "query" }, { label: "retrieve top-K" }, { label: "rerank" }, { label: "top-n" }, { label: "LLM", accent: "green" }],
      assumptions: [{ name: "Recall@K is high", why: "Reranking can't add missing documents.", check: "Measure recall@K before tuning the reranker." }],
      hyperparameters: [{ name: "K (candidates)", range: "20 - 200", increasing: "Higher recall, more rerank cost.", strategy: "As large as latency allows." }, { name: "n (kept)", range: "3 - 20", increasing: "More context, more noise and tokens.", strategy: "Tune with end-to-end evals." }],
      metrics: ["nDCG@10, MRR@10", "Precision@n", "End-to-end answer quality", "Added latency"],
      typicalUses: ["Second stage in RAG"],
      diagnostics: ["No gain → check recall@K, domain mismatch of reranker.", "Latency too high → smaller model, fewer candidates, distillation."],
      advantages: ["Large precision gains for modest cost", "Drop-in for any retriever", "Off-the-shelf models available"],
      limitations: [{ name: "Latency per pair", note: "cross-encoders", fix: "batching, small models, ColBERT" }, { name: "Domain shift", note: "", fix: "fine-tune on in-domain pairs" }],
      pitfalls: [{ problem: "Reranking only the top 3", solution: "Rerankers need room to work: rerank 20-100." }, { problem: "Truncating long passages silently", solution: "Respect the reranker's max length; chunk sensibly." }],
      workedExample: {
        setup: "Query “E07 mean”. Doc A: “Error E07 means over-temperature…”. Doc B: “Error E12 indicates a battery fault…”.",
        steps: ["Bi-encoder: both look like ‘error code meaning’ → near-tie.", "MaxSim: query token ‘e07’ finds an exact match in A (≈1.0) but only a weak one in B.", "Cross-encoder sees ‘E07’ and ‘means’ together in A → A wins clearly."],
        result: "Token-level interaction separates near-duplicate candidates",
      },
      quickRef: [{ name: "Fast", formula: "bi-encoder" }, { name: "Balanced", formula: "ColBERT" }, { name: "Accurate", formula: "cross-encoder / LLM" }],
      code: `from sentence_transformers import CrossEncoder
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
cands = hybrid_search(query, k=50)
scores = ce.predict([(query, c.text) for c in cands])
top = [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])][:5]`,
      whyChain: [
        { q: "Why not use a cross-encoder for first-stage retrieval?", a: "It needs a forward pass for every (query, document) pair at query time: a million documents means a million passes per query. Bi-encoders precompute document vectors once." },
        { q: "Why does late interaction work well?", a: "It keeps token-level detail (so exact terms and fine distinctions survive) while still letting document representations be precomputed and indexed." },
      ],
    },
    mount,
  });
})();
