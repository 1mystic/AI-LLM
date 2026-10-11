(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = LLM.DOCS, IDS = DOCS.map((d) => d.id);
  const B = LLM.bm25(DOCS);
  // Questions = the shared eval set plus one the help centre cannot answer.
  const QS = LLM.QA.concat([{ q: "Does the NB-410T come in red?", ev: null, gold: [], a: "Not covered by the help centre." }]);
  // What a model "remembers" without retrieval: fluent, plausible, often wrong (illustrative).
  const CLOSED = ["E07 usually means the battery is low; charge it fully and restart.", "Yes, most shops accept returns within 14 days with a restocking fee.", "Typically 3-4 hours for e-bike batteries.", "Around 80-100 km depending on conditions.", "Motors are usually covered for 1 year.", "E-bikes in India generally need registration.", "Delivery is usually free in metro cities.", "Try charging the battery overnight.", "Your home insurance may cover it.", "Many brands offer trade-in discounts.", "Usually 10am to 6pm on weekdays.", "Every 6 months.", "Check with your insurer.", "Yes, it is available in several colours including red."];
  function retrieve(q, k, rerank) {
    const br = LLM.rankOf(B.score(q), { positive: true }).rank, dr = LLM.rankOf(LLM.denseScores(DOCS, q)).rank;
    let order = LLM.rankOf(LLM.rrf([br, dr], IDS)).order.map((x) => DOCS.find((d) => d.id === x.id));
    const pool = order.slice(0, 8);
    if (rerank && LLM.toyCross) order = pool.map((d) => ({ d, s: LLM.toyCross(q, d) })).sort((a, b) => b.s - a.s).map((x) => x.d);
    return order.slice(0, k);
  }
  // Extractive toy generator: choose the context sentence that best answers the question.
  function generate(q, ctx) {
    const qt = new Set(B.qTokens(q)), qv = LLM.embedText(q, { unk: 0.3, codes: true });
    const cand = [];
    ctx.forEach((d, rank) => LLM.sentences(d.text).forEach((s) => {
      const st = LLM.irTokens(s), lex = st.filter((w) => qt.has(w)).reduce((a, w) => a + B.idf(w), 0) / Math.max(1, [...qt].reduce((a, w) => a + B.idf(w), 0));
      const cx = LLM.toyCross ? LLM.toyCross(q, { title: d.title, text: s }) : 0;
      cand.push({ s, d, sc: 0.65 * cx + 0.2 * lex + 0.15 * Math.max(0, LLM.cos(qv, LLM.embedText(s, { unk: 0.3, codes: true }))) + (rank === 0 ? 0.03 : 0) });
    }));
    cand.sort((a, b) => b.sc - a.sc);
    const best = cand[0];
    if (!best || best.sc < THRESH) return { text: "I don't know: the help centre articles I was given don't cover this.", cite: null, sc: best ? best.sc : 0, abstain: true };
    // a second supporting sentence from the same passage, as an LLM would combine them
    const second = cand.find((c) => c !== best && c.d === best.d && c.sc > 0.8 * best.sc);
    const ordered = second ? LLM.sentences(best.d.text).filter((x) => x === best.s || x === second.s) : [best.s];
    return { text: ordered.join(" "), cite: best.d.id, sc: best.sc };
  }
  const THRESH = 0.4;
  LLM.toyRAG = { generate: (q, ctx) => generate(q, ctx), QS };
  const tok = (s) => Math.round((s.match(/\S+/g) || []).length * 1.35);
  const SYS = "You are Nimbus support. Answer ONLY from the context. Cite sources like [D3]. If the context does not contain the answer, say you don't know.";
  function runOne(qa, P) {
    const ctx = P.retrieval ? retrieve(qa.q, P.k, P.rerank) : [];
    const gen = P.retrieval ? generate(qa.q, ctx) : { text: CLOSED[QS.indexOf(qa)] || "…", cite: null, closed: true };
    const ctxHit = qa.ev ? ctx.some((d) => d.text.includes(qa.ev)) : null;
    const correct = qa.ev ? gen.text.includes(qa.ev) : !!gen.abstain;
    return { ctx, gen, ctxHit, correct };
  }
  function evalAll(P) { const rs = QS.map((qa) => runOne(qa, P)); return { acc: rs.filter((r) => r.correct).length / rs.length, hit: rs.filter((r) => r.ctxHit).length / LLM.QA.length, toks: rs.reduce((s, r) => s + tok(SYS) + r.ctx.reduce((a, d) => a + tok(d.title + " " + d.text) + 4, 0), 0) / rs.length }; }

  function buildFrames(P) {
    const qa = QS[P.qi], r = runOne(qa, P), frames = [];
    const ctxTok = r.ctx.reduce((a, d) => a + tok(d.title + " " + d.text) + 4, 0);
    frames.push({ phase: "query", major: true, title: `User asks: “${qa.q}”`, text: P.retrieval ? "Instead of answering from memory, the system first looks up relevant passages in the company's own documents." : "Retrieval is OFF: the model must answer from whatever it absorbed in pre-training, which knows nothing about this company's policies.", tex: "", st: { stage: 0, r } });
    if (P.retrieval) {
      frames.push({ phase: "retrieve", major: true, title: `Retrieve: hybrid search returns top-${P.k}${P.rerank ? " after reranking 8 candidates" : ""}`, text: `BM25 + embeddings fused with RRF${P.rerank ? ", then a reranker re-orders the top 8" : ""}. ${qa.ev ? (r.ctxHit ? "The passage holding the answer made it into the context." : "The passage holding the answer was NOT retrieved: the generator can't use what it never sees.") : "No passage can answer this; the best matches are only loosely related."}`, tex: "C=\\text{top-}k\\ \\text{Retrieve}(q,\\mathcal D)", st: { stage: 1, r } });
      frames.push({ phase: "augment", major: true, title: `Augment: build the prompt (${tok(SYS) + ctxTok + tok(qa.q)} tokens)`, text: "System instructions (answer only from context, cite, admit ignorance) + the retrieved passages tagged with ids + the question. Put the most relevant passage first or last: models attend less reliably to the middle of long contexts.", tex: "\\text{prompt}=[\\text{instructions}\\,\\|\\,C\\,\\|\\,q]", st: { stage: 2, r } });
    }
    frames.push({ phase: "generate", major: true, title: r.gen.abstain ? "Generate: the model declines to guess" : P.retrieval ? `Generate: grounded answer citing [${r.gen.cite}]` : "Generate: a fluent answer from parametric memory", text: P.retrieval ? (r.gen.abstain ? "The best supporting sentence is too weak, so following the instructions, the system says it doesn't know. Abstention is a feature." : "The answer is taken from (here: extracted from) a context passage, with a citation the user can check. A real LLM paraphrases and combines passages; this toy generator picks the best-supported sentence.") : "Sounds confident, cites nothing, and is probably wrong for this company: a hallucination. This is the core problem RAG solves.", tex: "p(y\\mid q,C)=\\prod_t p_\\theta(y_t\\mid \\text{prompt},y_{<t})", st: { stage: 3, r } });
    frames.push({ phase: "check", major: true, title: r.correct ? "✓ Correct and grounded" : qa.ev ? "✗ Wrong or unsupported" : "✗ Should have abstained", text: qa.ev ? `Reference: “${qa.a}”. Evidence ${r.ctxHit ? "was" : "was not"} in context; the answer ${r.correct ? "contains it" : "does not contain it"}. The panel shows the same check over all ${QS.length} questions.` : "This question has no answer in the corpus; the right behaviour is to say so.", tex: "", st: { stage: 4, r } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "ragp", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage"><div data-r="pipe"></div><div class="g2" style="margin-top:10px"><div data-r="left"></div><div data-r="right"></div></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "pipeline", html: ui.select("qi", "question", QS.map((q, i) => [i, q.q]), 7) + ui.check("retrieval", "retrieval on", true) + ui.range("k", "top-k passages", 1, 6, 1, 2) + ui.check("rerank", "rerank top 8", true) }],
      phases: { query: { label: "query", color: 6 }, retrieve: { label: "retrieve", color: 0 }, augment: { label: "augment", color: 4 }, generate: { label: "generate", color: 3 }, check: { label: "check", color: 2 } },
      panels: [{ id: "ev", title: "whole question set, this configuration", html: `<div data-r="ev"></div>` }, { id: "cmp", title: "what each switch buys", html: `<div data-r="cmp"></div>` }],
      onFrame: render,
    });
    const P = () => ({ qi: +lab.val("qi"), retrieval: lab.val("retrieval"), k: lab.val("k"), rerank: lab.val("rerank") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); panels(); }
    function panels() {
      const p = P(), e = evalAll(p);
      lab.R("ev").innerHTML = LLM.pbars([{ l: "correct", v: e.acc, color: col(2) }, { l: "evidence found", v: e.hit, color: col(0) }], { max: 1, w: 130 }) + `<div class="kv" style="margin-top:6px"><span>avg prompt tokens</span><b>${fmt(e.toks, 0)}</b></div>`;
      const cfgs = [["closed book", { ...p, retrieval: false }], ["k=1", { ...p, retrieval: true, k: 1, rerank: false }], ["k=3", { ...p, retrieval: true, k: 3, rerank: false }], ["k=3 + rerank", { ...p, retrieval: true, k: 3, rerank: true }]];
      lab.R("cmp").innerHTML = LLM.pbars(cfgs.map(([l, c]) => { const e2 = evalAll(c); return { l, v: e2.acc, text: `${(e2.acc * 100).toFixed(0)}% · ${fmt(e2.toks, 0)} tok` }; }), { max: 1, w: 90 });
    }
    function render(f) {
      const st = f.st, p = P(), qa = QS[p.qi], r = st.r;
      const ids = p.retrieval ? ["q", "r", "a", "g", "c"] : ["q", "g", "c"];
      const names = { q: "query", r: "retrieve", a: "augment", g: "generate", c: "check" };
      const at = p.retrieval ? ids[st.stage] : ["q", "g", "g", "g", "c"][st.stage] || "c";
      lab.R("pipe").innerHTML = LLM.pipe(ids.map((i) => ({ id: i, label: names[i] })), { active: at, done: ids.slice(0, ids.indexOf(at)) });
      const L = lab.R("left"), R = lab.R("right");
      if (st.stage === 0) { L.innerHTML = LLM.chat([{ role: "user", label: "user", text: qa.q }]); R.innerHTML = `<div class="box"><h5>knowledge source</h5><div style="font-size:12px">${p.retrieval ? `${DOCS.length} help-centre articles, indexed with BM25 + embeddings` : "only the model's weights (frozen at its training cut-off)"}</div></div>`; }
      if (p.retrieval && st.stage >= 1) {
        L.innerHTML = `<div class="sub-cap">retrieved context</div><div class="rank-list">${r.ctx.map((d, i) => `<div class="doc-card${qa.ev && d.text.includes(qa.ev) ? " hit" : ""}"><div class="dc-head"><span>#${i + 1}</span><b>${d.id}</b><span>${esc(d.title)}</span></div><div style="font-size:11px">${qa.ev ? esc(d.text).replace(esc(qa.ev), `<mark>${esc(qa.ev)}</mark>`) : esc(d.text)}</div></div>`).join("")}</div>`;
      }
      if (st.stage === 1) R.innerHTML = `<div class="box"><h5>retrieval</h5><div class="kv"><span>method</span><b>hybrid (BM25 + dense, RRF)</b><span>reranker</span><b>${p.rerank ? "toy cross-encoder" : "off"}</b><span>evidence in context</span><b>${qa.ev ? (r.ctxHit ? "yes" : "no") : "n/a"}</b></div></div>`;
      if (st.stage === 2) {
        const segs = [{ label: "instructions", value: tok(SYS), color: "var(--series-5)" }, ...r.ctx.map((d, i) => ({ label: d.id, value: tok(d.title + " " + d.text) + 4, color: `var(--series-${(i % 3) + 1})` })), { label: "question", value: tok(qa.q), color: "var(--series-4)" }];
        R.innerHTML = `<div class="sub-cap">prompt sent to the LLM</div><div class="json" style="white-space:pre-wrap;font-size:11px">${esc(SYS)}\n\n${r.ctx.map((d) => `<span class="j-key">[${d.id}]</span> ${esc(d.title)}: ${esc(d.text.slice(0, 70))}…`).join("\n")}\n\nQuestion: ${esc(qa.q)}</div>` + LLM.stack(segs, Math.max(400, segs.reduce((s, x) => s + x.value, 0) + 40));
      }
      if (st.stage >= 3) {
        const ans = r.gen.closed ? r.gen.text : r.gen.abstain ? r.gen.text : `${r.gen.text} [${r.gen.cite}]`;
        const chatHTML = LLM.chat([{ role: "user", label: "user", text: qa.q }, { role: "assistant", label: r.gen.closed ? "assistant (closed book)" : "assistant (RAG)", text: ans, meta: r.gen.closed ? "no sources" : r.gen.abstain ? "abstained" : `support ${fmt(r.gen.sc, 2)}` }]);
        if (!p.retrieval) L.innerHTML = chatHTML;
        R.innerHTML = p.retrieval ? chatHTML : `<div class="box bad"><h5>hallucination risk</h5><div style="font-size:12px">The model has never seen Nimbus's policies. It fills the gap with what is typical for similar companies, stated just as confidently as a fact.</div></div>`;
        if (st.stage === 4) R.insertAdjacentHTML("beforeend", `<div class="box ${r.correct ? "good" : "bad"}" style="margin-top:8px"><h5>check</h5><div style="font-size:12px">${qa.ev ? `reference: ${esc(qa.a)}` : "no answer exists in the corpus"}<br>${r.correct ? "✓ correct" : "✗ incorrect"}</div></div>`);
      }
      lab.readout(`<div class="kv"><span>retrieval</span><b>${p.retrieval ? "on" : "off"}</b><span>passages</span><b>${r.ctx.length}</b><span>context tokens</span><b>${r.ctx.reduce((a, d) => a + tok(d.title + " " + d.text) + 4, 0)}</b><span>result</span><b>${r.correct ? "correct" : "wrong"}</b></div>`);
    }
    lab.watch(["qi", "retrieval", "k", "rerank"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("rag-pipeline", {
    traits: { stage: "application", year: "2020", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "RAG (marginal form, Lewis et al.)", tex: "p(y\\mid q)\\approx\\sum_{d\\in\\text{top-}k}p_\\eta(d\\mid q)\\,p_\\theta(y\\mid q,d)" },
      { name: "In-context RAG (common practice)", tex: "y\\sim p_\\theta(\\cdot\\mid \\text{instructions},\\,d_1,\\dots,d_k,\\,q)" },
      { name: "Retriever score", tex: "p_\\eta(d\\mid q)\\propto\\exp\\big(f(q)^\\top g(d)\\big)" },
    ],
    complexity: { train: "none required (retriever and LLM off the shelf)", predict: "retrieval (ms) + prefill of k\\cdot L\\ \\text{context tokens} + decode", memory: "index + context window", note: "Prompt cost grows linearly with k × chunk size; the retrieved text is re-sent every turn unless cached." },
    history: [
      { year: "2017", text: "<b>DrQA</b> (Chen et al.): retrieve Wikipedia, then read with a neural reader." },
      { year: "2020", text: "<b>REALM</b> (Guu et al.) and <b>RAG</b> (Lewis et al.) couple a dense retriever with a generator; <b>FiD</b> (Izacard & Grave)." },
      { year: "2021-22", text: "<b>RETRO</b> (DeepMind): retrieval during pre-training; <b>Atlas</b>." },
      { year: "2023", text: "In-context RAG with chat LLMs becomes the default enterprise pattern (LangChain, LlamaIndex); “lost in the middle” (Liu et al.)." },
      { year: "2024-26", text: "Hybrid search + reranking standard; contextual retrieval, GraphRAG, agentic RAG; long-context models and cache-augmented generation as complements." },
    ],
    libraries: [["LlamaIndex", "VectorStoreIndex.from_documents(docs).as_query_engine(similarity_top_k=3)"], ["LangChain", "create_retrieval_chain(retriever, combine_docs_chain)"], ["Haystack", "Pipeline() with retriever → ranker → prompt builder → generator"]],
    related: [{ id: "chunking", why: "what is indexed" }, { id: "hybrid-search", why: "retrieval" }, { id: "reranking", why: "precision" }, { id: "rag-evals", why: "measuring it" }, { id: "advanced-rag", why: "beyond the basic pipeline" }, { id: "cag", why: "preload instead of retrieve" }, { id: "hallucination", why: "what RAG mitigates" }],
  });

  MLApp.register({
    id: "rag-pipeline",
    name: "RAG Pipeline End to End",
    category: "Retrieval-Augmented Generation",
    tagline: "retrieve → augment → generate → check",
    description: "Run a complete retrieval-augmented generation loop over a small help centre: hybrid retrieval, optional reranking, prompt assembly with citations and a token budget, a grounded (extractive) answer or an honest “I don't know”, and a closed-book comparison that hallucinates. Every switch is scored over the whole question set.",
    info: {
      type: "System pattern - ground an LLM's answer in documents retrieved at query time.",
      scenario: "Question answering over private, changing or long-tail knowledge: support, internal docs, legal, research.",
      inputs: "A question; an indexed document collection.",
      output: "An answer with citations (or an abstention).",
      intuition: {
        definition: "An LLM's built-in knowledge is frozen, generic and unverifiable. RAG hands it an open book: look up the most relevant passages first, paste them into the prompt, and instruct it to answer from them and cite them.",
        steps: ["Index documents (chunk, embed, BM25).", "Retrieve top-k for the question (hybrid).", "Optionally rerank.", "Assemble the prompt: instructions + passages + question.", "Generate with citations; abstain if unsupported.", "Evaluate retrieval and answers separately."],
        applications: ["Customer support assistants", "Enterprise search with answers", "Policy and compliance Q&A", "Research copilots"],
      },
      math: [
        { title: "Context cost", formula: "k × chunk tokens per query", note: "Plus instructions and history." },
        { title: "Ceiling", formula: "answer accuracy ≤ retrieval recall", note: "Missing evidence can't be used." },
      ],
      pipeline: [{ label: "query" }, { label: "retrieve" }, { label: "rerank" }, { label: "augment prompt" }, { label: "generate + cite", accent: "green" }],
      assumptions: [{ name: "The answer exists in the corpus", why: "Otherwise the right output is an abstention.", check: "Include unanswerable questions in your eval set." }],
      hyperparameters: [{ name: "k", range: "1 - 20", increasing: "Recall up; noise, cost and distraction up.", strategy: "Rerank then keep 3-8." }, { name: "chunk size", range: "200 - 1,000 tokens", increasing: "See Chunking.", strategy: "Tune with evals." }],
      metrics: ["Retrieval recall@k / MRR", "Faithfulness (groundedness)", "Answer correctness", "Abstention accuracy", "Latency and cost"],
      typicalUses: ["Most production LLM Q&A"],
      diagnostics: ["Right doc retrieved, wrong answer → prompt/generator problem.", "Wrong doc retrieved → retrieval problem: chunking, hybrid, reranker.", "Confident answers to unanswerable questions → stronger abstain instructions, threshold on support."],
      advantages: ["Fresh, private knowledge without retraining", "Citations make answers checkable", "Cheap to update (re-index)"],
      limitations: [{ name: "Retrieval errors propagate", note: "", fix: "hybrid + rerank, evals" }, { name: "Multi-hop and global questions", note: "", fix: "GraphRAG, agentic retrieval" }, { name: "Context cost and distraction", note: "", fix: "rerank, compress, cache" }],
      pitfalls: [{ problem: "Evaluating only the final answer", solution: "Score retrieval and generation separately to locate failures." }, { problem: "No abstain path", solution: "Instruct and test ‘I don't know’ behaviour." }],
      workedExample: {
        setup: "“Battery not detected by the bike, what should I do?”, top-2, reranking on.",
        steps: ["Hybrid ranks D3 (battery care) and D5 above the right article D8 (E12 communication fault).", "The reranker lifts D8 to #1 (‘not detected’ ≈ ‘communication fault’).", "Generator extracts “Remove the battery, clean the contacts… reinsert it” and cites [D8].", "Closed book instead suggests charging overnight: plausible but wrong."],
        result: "Grounded, cited, correct",
      },
      quickRef: [{ name: "Recipe", formula: "hybrid → rerank → top-5 → cite" }, { name: "Prompt", formula: "answer only from context" }, { name: "Eval", formula: "retrieval + faithfulness + correctness" }],
      code: `ctx = rerank(q, hybrid_search(q, k=50))[:5]
prompt = SYSTEM + "\\n\\n" + "\\n".join(f"[{d.id}] {d.text}" for d in ctx) + f"\\n\\nQuestion: {q}"
answer = llm(prompt)       # instruct: cite [ids]; say "I don't know" if unsupported`,
      whyChain: [
        { q: "Why not fine-tune the facts into the model instead?", a: "Facts change, need citations and must not leak across customers. Fine-tuning is slow to update, can't cite and still hallucinates; retrieval is instant, auditable and permissioned." },
        { q: "Why do RAG systems still hallucinate?", a: "Retrieval misses, conflicting passages, or the model blending context with prior beliefs. Grounding instructions, rerankers, citations and faithfulness evals reduce but don't eliminate it." },
      ],
    },
    mount,
  });
})();
