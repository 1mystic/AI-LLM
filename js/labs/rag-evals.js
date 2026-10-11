(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = LLM.DOCS, IDS = DOCS.map((d) => d.id);
  const FAB = ["Nimbus also offers free lifetime servicing on all models.", "This applies worldwide, not only in India.", "You will also receive a ₹5,000 voucher.", "The NB-410T is waterproof to IP68.", "Most customers resolve this within a day."];
  function retrieve(q, kind, k) {
    const B = LLM.bm25(DOCS);
    const br = LLM.rankOf(B.score(q), { positive: true }), dr = LLM.rankOf(LLM.denseScores(DOCS, q));
    const r = kind === "bm25" ? br : kind === "dense" ? dr : LLM.rankOf(LLM.rrf([br.rank, dr.rank], IDS));
    return r.order.filter((x) => kind !== "bm25" || x.s > 0).slice(0, k).map((x) => DOCS.find((d) => d.id === x.id));
  }
  // claim-level faithfulness: a claim is supported if most of its content words appear in one context sentence
  function supported(claim, ctx) {
    const ct = LLM.irTokens(claim); if (!ct.length) return true;
    return ctx.some((d) => LLM.sentences(d.text).some((s) => { const st = new Set(LLM.irTokens(s)); return ct.filter((w) => st.has(w)).length / ct.length >= 0.6; }));
  }
  function runOne(qa, i, P) {
    const ctx = retrieve(qa.q, P.ret, P.k);
    const g = LLM.toyRAG ? LLM.toyRAG.generate(qa.q, ctx) : { text: "", abstain: true };
    const R = LLM.rng(1000 + i * 7 + Math.round(P.hall * 100));
    let text = g.text;
    if (!g.abstain && R.next() < P.hall) text += " " + FAB[i % FAB.length];
    const claims = g.abstain ? [] : LLM.sentences(text);
    const sup = claims.map((c) => supported(c, ctx));
    const goldIdx = ctx.findIndex((d) => qa.gold.includes(d.id));
    const qv = LLM.embedText(qa.q, { unk: 0.3, codes: true });
    return {
      qa, ctx, text, abstain: !!g.abstain, claims, sup,
      recall: qa.gold.length ? (goldIdx >= 0 ? 1 : 0) : null,
      precision: qa.gold.length ? (goldIdx >= 0 ? 1 / ctx.length : 0) : null,
      rr: qa.gold.length ? (goldIdx >= 0 ? 1 / (goldIdx + 1) : 0) : null,
      ctxRel: ctx.length ? ctx.reduce((s, d) => s + Math.max(0, LLM.cos(qv, LLM.embedText(d.title + " " + d.text, { unk: 0.3, codes: true }))), 0) / ctx.length : 0,
      faith: claims.length ? sup.filter(Boolean).length / claims.length : 1,
      ansRel: g.abstain ? 0 : Math.max(0, LLM.cos(qv, LLM.embedText(text, { unk: 0.3, codes: true }))),
      correct: qa.ev ? text.includes(qa.ev) : !!g.abstain,
    };
  }
  function bootstrap(xs, B = 400, seed = 3) {
    const R = LLM.rng(seed), n = xs.length, means = [];
    for (let b = 0; b < B; b++) { let s = 0; for (let i = 0; i < n; i++) s += xs[Math.floor(R.next() * n)]; means.push(s / n); }
    means.sort((a, b) => a - b);
    return { mean: xs.reduce((a, b) => a + b, 0) / n, lo: means[Math.floor(0.025 * B)], hi: means[Math.floor(0.975 * B)] };
  }
  function runAll(P) {
    const QS = LLM.toyRAG ? LLM.toyRAG.QS : LLM.QA;
    const rows = QS.map((qa, i) => runOne(qa, i, P));
    const ans = rows.filter((r) => r.recall != null);
    const m = { recall: bootstrap(ans.map((r) => r.recall)), mrr: bootstrap(ans.map((r) => r.rr)), precision: bootstrap(ans.map((r) => r.precision)), faith: bootstrap(rows.map((r) => r.faith)), ansRel: bootstrap(rows.map((r) => r.ansRel)), ctxRel: bootstrap(rows.map((r) => r.ctxRel)), correct: bootstrap(rows.map((r) => (r.correct ? 1 : 0))) };
    const cm = { both: 0, retOnly: 0, genOnly: 0, none: 0 };
    ans.forEach((r) => { if (r.recall && r.correct) cm.both++; else if (r.recall) cm.retOnly++; else if (r.correct) cm.genOnly++; else cm.none++; });
    return { rows, m, cm, n: rows.length };
  }

  function buildFrames(P) {
    const A = runAll(P), F = [];
    const ex = A.rows[P.qi];
    F.push({ phase: "set", major: true, title: `A test set of ${A.n} questions with gold documents and reference answers`, text: "Good RAG evals start with a fixed set of realistic questions, each with the document(s) that should be retrieved and a reference answer, including questions the corpus cannot answer (the right output is an abstention). Real sets: hundreds of questions, sampled from logs, labelled by experts or synthesised and reviewed.", tex: "", st: { view: "set", A } });
    F.push({ phase: "run", major: true, title: `Run the system on “${ex.qa.q}”`, text: `Retriever: ${P.ret}, k = ${P.k}. Log everything per question: retrieved ids, the final prompt, the answer. Evaluating stages separately tells you where to fix.`, tex: "", st: { view: "one", r: ex } });
    F.push({ phase: "retrieval", major: true, title: `Retrieval metrics: recall@${P.k} ${ex.recall == null ? "n/a" : ex.recall}, reciprocal rank ${ex.rr == null ? "n/a" : fmt(ex.rr, 2)}`, text: "Context recall asks whether the needed evidence was retrieved at all; precision and MRR/nDCG ask how much noise came with it and how high the evidence ranked. These need gold labels but no LLM.", tex: "\\text{recall@}k=\\frac{|\\text{retrieved}_k\\cap\\text{gold}|}{|\\text{gold}|},\\ \\ \\text{RR}=\\frac1{\\text{rank of first gold}}", st: { view: "one", r: ex, focus: "ret" } });
    F.push({ phase: "gen", major: true, title: `Faithfulness: ${ex.claims.length ? `${ex.sup.filter(Boolean).length}/${ex.claims.length} claims supported by the context` : "abstained (nothing to check)"}`, text: "Split the answer into atomic claims and check each against the retrieved context (an NLI model or LLM judge in RAGAS/TruLens/DeepEval; here: word overlap with a context sentence). An unsupported claim is a hallucination even if it happens to be true.", tex: "\\text{faithfulness}=\\frac{|\\{c\\in\\text{claims}:\\ \\text{context}\\models c\\}|}{|\\text{claims}|}", st: { view: "one", r: ex, focus: "faith" } });
    F.push({ phase: "gen", title: `Answer relevance ${fmt(ex.ansRel, 2)} · correctness ${ex.correct ? "✓" : "✗"}`, text: "Answer relevance: does the answer address the question (often scored by embedding similarity between the question and questions regenerated from the answer)? Correctness: does it match the reference? Together with context relevance these form the “RAG triad”.", tex: "\\text{triad}=(\\text{context relevance},\\ \\text{groundedness},\\ \\text{answer relevance})", st: { view: "one", r: ex, focus: "ans" } });
    F.push({ phase: "agg", major: true, title: `Aggregate over ${A.n} questions, with 95% bootstrap intervals`, text: `Correctness ${(A.m.correct.mean * 100).toFixed(0)}% [${(A.m.correct.lo * 100).toFixed(0)}-${(A.m.correct.hi * 100).toFixed(0)}%]. With ${A.n} questions the intervals are wide: a 5-point difference between two configurations is noise. Grow the test set before trusting small wins.`, tex: "\\text{CI}_{95\\%}=[\\hat\\theta^*_{(2.5\\%)},\\ \\hat\\theta^*_{(97.5\\%)}]", st: { view: "agg", A } });
    F.push({ phase: "agg", major: true, title: `Attribute failures: ${A.cm.retOnly} generation failures, ${A.cm.none + A.cm.genOnly} retrieval failures`, text: "Cross retrieval success with answer success. Evidence retrieved but answer wrong → fix the prompt/generator. Evidence missing → fix chunking, retrieval or reranking. Right answer without evidence → the model knew it (or guessed): risky.", tex: "", st: { view: "cm", A } });
    return F;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "rev", fps: 0.45, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "system under test", html: ui.select("ret", "retriever", [["bm25", "BM25"], ["dense", "dense"], ["hybrid", "hybrid (RRF)"]], "hybrid") + ui.range("k", "top-k", 1, 5, 1, 2) + ui.range("hall", "generator hallucination rate", 0, 1, 0.05, 0.3) },
        { title: "inspect", html: ui.select("qi", "example question", (LLM.toyRAG ? LLM.toyRAG.QS : LLM.QA).map((q, i) => [i, q.q]), 7) },
      ],
      phases: { set: { label: "test set", color: 6 }, run: { label: "run", color: 0 }, retrieval: { label: "retrieval metrics", color: 4 }, gen: { label: "generation metrics", color: 3 }, agg: { label: "aggregate", color: 2 } },
      panels: [{ id: "dash", title: "dashboard (this configuration)", sub: "mean and 95% bootstrap CI", html: `<div data-r="dash"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ ret: lab.val("ret"), k: lab.val("k"), hall: lab.val("hall"), qi: +lab.val("qi") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); dash(); }
    function ciBar(l, b, c) { const W = 150; return `<div class="pb-row"><span class="pb-l">${l}</span><span class="pb-track" style="width:${W}px;position:relative"><span class="pb-fill" style="width:${b.mean * 100}%;background:${c}"></span><i style="position:absolute;left:${b.lo * 100}%;width:${Math.max(1, (b.hi - b.lo) * 100)}%;top:45%;height:2px;background:var(--text)"></i><i style="position:absolute;left:${b.lo * 100}%;top:20%;height:60%;width:1px;background:var(--text)"></i><i style="position:absolute;left:${b.hi * 100}%;top:20%;height:60%;width:1px;background:var(--text)"></i></span><span class="pb-v">${(b.mean * 100).toFixed(0)}% <span class="dimtxt">[${(b.lo * 100).toFixed(0)}-${(b.hi * 100).toFixed(0)}]</span></span></div>`; }
    function dash() {
      const A = runAll(P());
      lab.R("dash").innerHTML = `<div class="g2"><div><div class="sub-cap">retrieval</div><div class="pbars">${ciBar("recall@k", A.m.recall, col(0))}${ciBar("MRR", A.m.mrr, col(0))}${ciBar("precision", A.m.precision, col(0))}${ciBar("ctx relevance", A.m.ctxRel, col(0))}</div></div><div><div class="sub-cap">generation</div><div class="pbars">${ciBar("faithfulness", A.m.faith, col(3))}${ciBar("ans relevance", A.m.ansRel, col(3))}${ciBar("correctness", A.m.correct, col(2))}</div></div></div>`;
    }
    function render(f) {
      const st = f.st, el = lab.R("st"), p = P();
      if (st.view === "set") {
        el.innerHTML = `<table class="ref-table" style="width:100%;font-size:11.5px;border-collapse:collapse"><tr><th style="text-align:left">question</th><th>gold</th><th style="text-align:left">reference answer</th><th>recall</th><th>correct</th></tr>${st.A.rows.map((r) => `<tr><td>${esc(r.qa.q)}</td><td style="text-align:center">${r.qa.gold.join(",") || "–"}</td><td>${esc(r.qa.a)}</td><td style="text-align:center">${r.recall == null ? "–" : r.recall ? "✓" : "✗"}</td><td style="text-align:center">${r.correct ? "✓" : "✗"}</td></tr>`).join("")}</table>`;
      } else if (st.view === "one") {
        const r = st.r;
        el.innerHTML = `<div class="g2"><div><div class="sub-cap">retrieved (k = ${p.k})</div><div class="rank-list">${r.ctx.map((d, i) => `<div class="doc-card${r.qa.gold.includes(d.id) ? " hit" : ""}${st.focus === "ret" && r.qa.gold.includes(d.id) ? " on" : ""}"><div class="dc-head"><span>#${i + 1}</span><b>${d.id}</b><span>${esc(d.title)}</span><span class="dc-score">${r.qa.gold.includes(d.id) ? "gold" : ""}</span></div></div>`).join("") || `<div class="dimtxt">nothing retrieved</div>`}</div></div><div><div class="sub-cap">answer${st.focus === "faith" ? " → claims" : ""}</div>${st.focus === "faith" ? `<div class="rank-list">${r.claims.map((c, i) => `<div class="doc-card ${r.sup[i] ? "hit" : ""}" style="${r.sup[i] ? "" : "border-left:3px solid var(--series-2)"}"><div class="dc-head"><b>${r.sup[i] ? "✓ supported" : "✗ unsupported"}</b></div><div style="font-size:12px">${esc(c)}</div></div>`).join("") || `<div class="note">abstained</div>`}</div>` : LLM.chat([{ role: "user", label: "user", text: r.qa.q }, { role: "assistant", label: "assistant", text: r.text }])}<div class="note" style="margin-top:6px">reference: ${esc(r.qa.a)}</div></div></div>`;
      } else if (st.view === "agg") {
        el.innerHTML = `<div class="sub-cap">per-question scores (rows) · darker = higher</div><div data-r="mx" class="hscroll"></div>`;
        const cols = ["recall", "rr", "faith", "ansRel", "correct"];
        Lab.matrix(lab.R("mx"), { cell: 22, labelW: 230, labelH: 18, showValues: false }).set(st.A.rows.map((r) => cols.map((c) => (c === "correct" ? (r.correct ? 1 : 0) : r[c] == null ? NaN : r[c]))), { rowL: st.A.rows.map((r) => r.qa.q.slice(0, 34)), colL: ["rec", "RR", "faith", "rel", "ok"], range: [0, 1] });
      } else if (st.view === "cm") {
        const c = st.A.cm, cell = (n, l, cls) => `<div class="box ${cls}" style="text-align:center"><div class="big-num">${n}</div><div style="font-size:11px">${l}</div></div>`;
        el.innerHTML = `<div style="display:grid;grid-template-columns:120px 1fr 1fr;gap:8px;max-width:560px;align-items:center"><div></div><div class="sub-cap" style="text-align:center">answer correct</div><div class="sub-cap" style="text-align:center">answer wrong</div><div class="sub-cap">evidence retrieved</div>${cell(c.both, "working", "good")}${cell(c.retOnly, "fix generation / prompt", "bad")}<div class="sub-cap">evidence missing</div>${cell(c.genOnly, "lucky or memorised", "")}${cell(c.none, "fix retrieval", "bad")}</div><div class="note" style="margin-top:8px">${st.A.rows.filter((r) => r.recall == null).length} unanswerable question(s) excluded here; abstaining on them counts as correct in the dashboard.</div>`;
      }
      const A = st.A || runAll(p);
      lab.readout(`<div class="kv"><span>questions</span><b>${A.n}</b><span>correct</span><b>${(A.m.correct.mean * 100).toFixed(0)}%</b><span>faithfulness</span><b>${(A.m.faith.mean * 100).toFixed(0)}%</b><span>context recall</span><b>${(A.m.recall.mean * 100).toFixed(0)}%</b></div>`);
    }
    lab.watch(["ret", "k", "hall", "qi"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("rag-evals", {
    traits: { stage: "evaluation", year: "2023", level: 1, math: 2, prod: 3, trend: true },
    tex: [
      { name: "Context recall@k", tex: "\\frac{|\\text{top-}k\\cap\\text{gold}|}{|\\text{gold}|}" },
      { name: "MRR", tex: "\\frac1{|Q|}\\sum_q\\frac1{\\text{rank}_q}" },
      { name: "Faithfulness", tex: "\\frac{\\#\\text{claims entailed by context}}{\\#\\text{claims}}" },
      { name: "Bootstrap CI", tex: "\\hat\\theta^*_b=\\text{mean}(\\text{resample}_b),\\ \\ \\text{CI}=[q_{0.025},q_{0.975}]" },
    ],
    complexity: { train: "none", predict: "|Q|\\times(\\text{system run} + \\text{judge calls per claim})", memory: "logs of every run", note: "LLM-judged metrics (faithfulness, relevance) cost judge calls per question or per claim; retrieval metrics are free once gold labels exist." },
    history: [
      { year: "1950s-90s", text: "IR evaluation: Cranfield experiments, precision/recall, TREC (1992), MRR and <b>nDCG</b> (Järvelin & Kekäläinen, 2002)." },
      { year: "2023", text: "<b>RAGAS</b> (Es et al.): reference-free faithfulness, answer relevance, context precision/recall; <b>TruLens</b> “RAG triad”; <b>ARES</b>." },
      { year: "2024", text: "LLM-as-judge for RAG matures (DeepEval, Phoenix, LangSmith evaluations); synthetic test-set generation from documents." },
      { year: "2025-26", text: "Eval-driven development becomes standard: CI pipelines run RAG eval suites on every prompt/retriever change, with production traces sampled into the test set." },
    ],
    libraries: [["ragas", "evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])"], ["DeepEval", "FaithfulnessMetric(), ContextualRecallMetric(); assert_test(test_case, metrics)"], ["TruLens", "Feedback(provider.groundedness_measure_with_cot_reasons)"], ["Arize Phoenix", "run_evals(dataframe, evaluators=[HallucinationEvaluator(...)])"]],
    related: [{ id: "rag-pipeline", why: "the system being evaluated" }, { id: "llm-judge", why: "how faithfulness is judged" }, { id: "benchmarks", why: "confidence intervals and test-set design" }, { id: "hallucination", why: "what faithfulness catches" }, { id: "hybrid-search", why: "retrieval metrics in action" }],
  });

  MLApp.register({
    id: "rag-evals",
    name: "RAG Evaluation",
    category: "Retrieval-Augmented Generation",
    tagline: "recall, faithfulness, relevance, CIs",
    isNew: true,
    description: "Evaluate a real (toy) RAG system question by question: retrieval recall, precision and MRR against gold documents, claim-level faithfulness, answer relevance and correctness, aggregated with bootstrap confidence intervals and a failure-attribution matrix. Change the retriever, k, or inject hallucinations and watch which metrics move.",
    info: {
      type: "Evaluation methodology - measuring retrieval and generation quality of RAG systems separately and end to end.",
      scenario: "Before shipping a RAG system and on every change to prompts, chunking, retrievers or models.",
      inputs: "A test set (questions, gold documents, reference answers), system outputs and retrieved contexts.",
      output: "Per-question and aggregate metrics with uncertainty; a diagnosis of where failures come from.",
      intuition: {
        definition: "A RAG answer can fail in two places: the right passage wasn't found, or it was found and the model still answered badly (or made things up). Good evaluation measures both separately, with enough questions to tell real improvements from noise.",
        steps: ["Build a test set incl. unanswerable questions.", "Run the system; log retrieved contexts and answers.", "Retrieval: recall@k, precision, MRR/nDCG.", "Generation: faithfulness (claims supported?), answer relevance, correctness.", "Aggregate with confidence intervals; attribute failures."],
        applications: ["Choosing chunk size, retriever, k", "Regression tests in CI", "Model upgrades", "Monitoring production quality"],
      },
      math: [
        { title: "Recall@k", formula: "gold ∩ top-k / gold", note: "Ceiling for answer quality." },
        { title: "Faithfulness", formula: "supported claims / claims", note: "Detects hallucination relative to context." },
        { title: "CI width", formula: "≈ 2·1.96·√(p(1−p)/n)", note: "n = 100, p = 0.8 → ±8 points." },
      ],
      pipeline: [{ label: "test set" }, { label: "run system" }, { label: "retrieval metrics" }, { label: "generation metrics" }, { label: "aggregate + attribute", accent: "green" }],
      assumptions: [{ name: "Test set reflects real usage", why: "Synthetic or easy questions inflate scores.", check: "Sample from logs; include hard and unanswerable cases." }, { name: "Judge is reliable", why: "LLM judges have biases.", check: "Validate judges against human labels (see LLM-as-Judge)." }],
      hyperparameters: [{ name: "test set size", range: "50 - 1,000+", increasing: "Narrower CIs, more labelling cost.", strategy: "≥ 200 for decisions between close configurations." }],
      metrics: ["Context recall / precision", "MRR, nDCG@k", "Faithfulness / groundedness", "Answer relevance, correctness", "Abstention accuracy"],
      typicalUses: ["Model and retriever selection", "CI regression gates"],
      diagnostics: ["High recall, low faithfulness → generator ignores or embellishes context.", "Low recall → retrieval work first.", "Metrics disagree with users → test set is unrepresentative."],
      advantages: ["Localises failures", "Makes changes measurable", "Reference-free metrics scale cheaply"],
      limitations: [{ name: "Judge noise and bias", note: "", fix: "human calibration sets" }, { name: "Small sets mislead", note: "", fix: "bootstrap CIs, paired comparisons" }],
      pitfalls: [{ problem: "Only measuring end-to-end accuracy", solution: "Separate retrieval and generation metrics." }, { problem: "Declaring victory on a 3-point gain with 30 questions", solution: "Check overlapping CIs; use paired tests on the same questions." }],
      workedExample: {
        setup: "Answer: “Refunds are paid within 7 business days. You will also receive a ₹5,000 voucher.” Context: D2.",
        steps: ["Claims: (1) refunds within 7 business days; (2) a ₹5,000 voucher.", "Claim 1 is entailed by D2; claim 2 appears nowhere in the context.", "Faithfulness = 1/2 = 0.5 even if the answer's first part is correct."],
        result: "Faithfulness 0.5: a hallucinated add-on is caught",
      },
      quickRef: [{ name: "Retrieval", formula: "recall@k, MRR, nDCG" }, { name: "Generation", formula: "faithfulness, relevance, correctness" }, { name: "Trust", formula: "bootstrap CIs" }],
      code: `from ragas import evaluate, EvaluationDataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
ds = EvaluationDataset.from_list([{"user_input": q, "retrieved_contexts": ctx, "response": ans, "reference": ref}
                                  for q, ctx, ans, ref in runs])
print(evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall]))`,
      whyChain: [
        { q: "Why measure faithfulness separately from correctness?", a: "A correct answer the context doesn't support was a lucky guess or memorised, and will fail on the next question. Faithfulness checks the behaviour you rely on: answering from evidence." },
        { q: "Why are confidence intervals essential?", a: "Eval sets are small samples. With 50 questions, one configuration scoring 78% and another 82% is well within noise; acting on it is coin-flipping with extra steps." },
      ],
    },
    mount,
  });
})();
