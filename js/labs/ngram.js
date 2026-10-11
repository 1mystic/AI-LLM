(() => {
  const { ui, col, fmt, esc } = Lab;
  const TESTS = ["the cat sat on the rug", "the queen ruled the city", "the dog ate the apple", "tokyo is the capital of italy"];
  function model(n, k) {
    const sents = LLM.CORPUS.map((s) => ["<s>", ...s.split(" "), "</s>"]);
    const vocab = [...new Set(sents.flat().filter((t) => t !== "<s>"))];
    const C = new Map(), Cctx = new Map();
    for (const s of sents) {
      const pad = Array(Math.max(0, n - 2)).fill("<s>").concat(s);
      for (let i = n - 1; i < pad.length; i++) {
        const ctx = pad.slice(i - n + 1, i).join(" "), w = pad[i];
        if (pad[i] === "<s>") continue;
        const key = ctx + "|" + w;
        C.set(key, (C.get(key) || 0) + 1); Cctx.set(ctx, (Cctx.get(ctx) || 0) + 1);
      }
    }
    const prob = (ctxArr, w) => {
      const ctx = ctxArr.slice(ctxArr.length - (n - 1)).join(" ");
      const c = C.get(ctx + "|" + w) || 0, cc = Cctx.get(ctx) || 0;
      if (k === 0) return cc ? c / cc : 0;
      return (c + k) / (cc + k * vocab.length);
    };
    const dist = (ctxArr) => vocab.map((w) => ({ w, p: prob(ctxArr, w), c: C.get(ctxArr.slice(ctxArr.length - (n - 1)).join(" ") + "|" + w) || 0 }));
    return { vocab, prob, dist, C, Cctx, n, k };
  }
  function buildFrames(P) {
    const M = model(P.n, P.k);
    const R = LLM.rng(P.seed);
    const frames = [];
    const ctxStart = Array(Math.max(1, P.n - 1)).fill("<s>");
    frames.push({ phase: "count", major: true, title: `Count ${P.n}-grams in ${LLM.CORPUS.length} sentences`, text: `An n-gram model assumes the next word depends only on the previous ${P.n - 1} word${P.n - 1 === 1 ? "" : "s"} (a Markov assumption). Training is just counting: ${M.C.size} distinct ${P.n}-grams, vocabulary ${M.vocab.length}.`, tex: P.n === 1 ? "P(w_t)=\\frac{C(w_t)}{N}" : P.n === 2 ? "P(w_t\\mid w_{t-1})=\\frac{C(w_{t-1}w_t)}{C(w_{t-1})}" : "P(w_t\\mid w_{t-2}w_{t-1})=\\frac{C(w_{t-2}w_{t-1}w_t)}{C(w_{t-2}w_{t-1})}", st: { gen: [], ctx: ["the"].slice(0, P.n - 1), show: "dist" } });
    // generation
    let gen = [], ctx = ctxStart.slice();
    for (let step = 0; step < 14; step++) {
      const d = M.dist(ctx).filter((x) => x.p > 0);
      const Z = d.reduce((s, x) => s + Math.pow(x.p, 1 / P.temp), 0);
      let u = R.next() * Z, pick = d[d.length - 1];
      for (const x of d) { u -= Math.pow(x.p, 1 / P.temp); if (u <= 0) { pick = x; break; } }
      frames.push({ phase: "generate", major: step === 0, title: step === 0 ? "Generate: sample the next word from P(w | context)" : `Context “${esc(ctx.slice(-(P.n - 1)).join(" ")) || "∅"}” → sampled “${pick.w === "</s>" ? "⟨end⟩" : pick.w}”`, text: step === 0 ? `Start from the sentence-start symbol and repeatedly sample. With ${P.n === 1 ? "no context" : `${P.n - 1} word${P.n > 2 ? "s" : ""} of context`} the text is ${P.n === 1 ? "word salad" : P.n === 2 ? "locally plausible but wanders" : "fluent but mostly copied from the training sentences"}.` : `p(“${esc(pick.w)}”) = ${fmt(pick.p, 3)}. ${pick.c === 0 ? "This continuation never occurred in training; only smoothing gave it probability." : ""}`, tex: "w_t\\sim P(\\cdot\\mid w_{t-n+1:t-1})", st: { gen: gen.slice(), ctx: ctx.slice(), pick: pick.w, show: "gen" } });
      if (pick.w === "</s>") break;
      gen.push(pick.w); ctx.push(pick.w);
    }
    // perplexity
    const test = TESTS[P.test].split(" ").concat(["</s>"]);
    let c2 = ctxStart.slice(), lp = 0;
    const rows = [];
    test.forEach((w, i) => {
      const p = M.prob(c2, w);
      rows.push({ w, p, ctx: c2.slice(-(P.n - 1)).join(" ") });
      lp += p > 0 ? Math.log(p) : -Infinity;
      c2.push(w);
      const ppl = Math.exp(-lp / (i + 1));
      frames.push({ phase: "ppl", major: i === 0, title: `Score “${w === "</s>" ? "⟨end⟩" : w}”: p = ${p > 0 ? fmt(p, 4) : "0"}  →  running perplexity ${isFinite(ppl) ? fmt(ppl, 2) : "∞"}`, text: i === 0 ? "Evaluate on a held-out sentence: multiply the conditional probabilities (sum log-probabilities) and normalise per token. Perplexity = exp(average negative log-likelihood)." : p === 0 ? "A single unseen n-gram gives probability 0 and makes perplexity infinite. That is why every real n-gram model uses smoothing or back-off. Raise the add-k slider." : `Surprisal −log p = ${fmt(-Math.log(p), 2)} nats for this token.`, tex: "\\mathrm{PPL}=\\exp\\Big(-\\frac1N\\sum_{t=1}^N\\log P(w_t\\mid\\text{ctx}_t)\\Big)", st: { rows: rows.slice(), ppl, show: "ppl" }, m: { surprisal: p > 0 ? -Math.log(p) : 12, ppl: isFinite(ppl) ? ppl : null } });
    });
    return { frames, M };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "ngram", fps: 1.6, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div data-r="main"></div><div class="sub-cap" style="margin-top:12px" data-r="cap2"></div><div data-r="dist"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "model", html: ui.range("n", "n (context = n − 1 words)", 1, 3, 1, 2) + ui.range("k", "add-k smoothing", 0, 0.5, 0.005, 0.005) },
        { title: "sampling & test", html: ui.range("temp", "temperature", 0.3, 2, 0.1, 1) + ui.range("seed", "seed", 1, 30, 1, 5) + ui.select("test", "held-out sentence", TESTS.map((t, i) => [i, t]), 0) },
      ],
      phases: { count: { label: "count", color: 0 }, generate: { label: "generate", color: 2 }, ppl: { label: "perplexity", color: 1 } },
      panels: [{ id: "mx", title: "bigram counts", sub: "row = previous word, column = next word", html: `<div data-r="mx" class="hscroll"></div>` }],
      charts: [{ id: "s", title: "surprisal per token and running perplexity", series: [{ key: "surprisal", label: "−log p (nats)", color: col(1) }, { key: "ppl", label: "perplexity", color: col(4) }] }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ n: lab.val("n"), k: lab.val("k"), temp: lab.val("temp"), seed: lab.val("seed"), test: +lab.val("test") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); drawMx(); }
    function drawMx() {
      const top = ["<s>", "the", "cat", "dog", "sat", "on", "ate", "king", "queen", "is", "capital", "of"];
      const cols = ["the", "cat", "dog", "sat", "on", "mat", "rug", "ate", "ruled", "is", "capital", "of", "</s>"];
      const sents = LLM.CORPUS.map((s) => ["<s>", ...s.split(" "), "</s>"]);
      const C = new Map(); sents.forEach((s) => s.forEach((w, i) => { if (i) C.set(s[i - 1] + "|" + w, (C.get(s[i - 1] + "|" + w) || 0) + 1); }));
      Lab.matrix(lab.R("mx"), { cell: 24, labelW: 52, labelH: 22, fmtv: (v) => (v ? String(v) : ""), maxW: 380 }).set(top.map((a) => cols.map((b) => C.get(a + "|" + b) || 0)), { rowL: top, colL: cols.map((c) => c.slice(0, 4)) });
    }
    function render(f) {
      const st = f.st, M = R.M, p = P();
      if (st.show === "dist" || st.show === "gen") {
        lab.R("cap").textContent = st.show === "gen" ? "generated text" : "example context";
        lab.R("main").innerHTML = st.show === "gen" ? LLM.tokStrip(st.gen.map((t) => ({ t })).concat(st.pick ? [{ t: st.pick, cls: "on" }] : []), {}) : LLM.tokStrip((st.ctx.length ? st.ctx : ["∅"]).map((t) => ({ t })));
        const ctx = st.show === "gen" ? st.ctx : ["<s>", ...st.ctx];
        const d = M.dist(ctx).sort((a, b) => b.p - a.p).slice(0, 10);
        lab.R("cap2").textContent = `P(next | “${ctx.slice(-(p.n - 1)).join(" ") || "∅"}”), top 10 · count in brackets`;
        lab.R("dist").innerHTML = LLM.pbars(d.map((x) => ({ l: `${x.w} (${x.c})`, v: x.p, on: x.w === st.pick })), { w: 260 });
      } else {
        lab.R("cap").textContent = `held-out sentence · perplexity so far ${isFinite(st.ppl) ? fmt(st.ppl, 2) : "∞"}`;
        lab.R("main").innerHTML = `<table class="mini-table"><tr><th>context</th><th>word</th><th>p</th><th>−log p</th></tr>${st.rows.map((r, i) => `<tr${i === st.rows.length - 1 ? ' class="on"' : ""}${r.p === 0 ? ' class="bad"' : ""}><td class="mono">${esc(r.ctx || "∅")}</td><td class="mono"><b>${esc(r.w)}</b></td><td>${r.p > 0 ? fmt(r.p, 4) : "0"}</td><td>${r.p > 0 ? fmt(-Math.log(r.p), 2) : "∞"}</td></tr>`).join("")}</table>`;
        lab.R("cap2").textContent = "";
        lab.R("dist").innerHTML = "";
      }
      lab.readout(`<div class="kv"><span>n</span><b>${p.n}</b><span>vocabulary</span><b>${M.vocab.length}</b><span>distinct n-grams</span><b>${M.C.size}</b><span>possible n-grams |V|ⁿ</span><b>${LLM.fmtNum(Math.pow(M.vocab.length, p.n))}</b></div><div class="note">Sparsity is the core problem: almost all possible n-grams are never seen. Neural LMs fix it by sharing statistics through embeddings.</div>`);
    }
    lab.watch(["n", "k", "temp", "seed", "test"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("ngram", {
    traits: { stage: "model", year: "1948", level: 1, math: 2, prod: 1, trend: false },
    tex: [
      { name: "Chain rule of probability", tex: "P(w_1,\\dots,w_T)=\\prod_{t=1}^T P(w_t\\mid w_{<t})" },
      { name: "Markov (n-gram) assumption", tex: "P(w_t\\mid w_{<t})\\approx P(w_t\\mid w_{t-n+1:t-1})" },
      { name: "Add-k smoothing", tex: "P(w\\mid h)=\\frac{C(h,w)+k}{C(h)+k|V|}" },
      { name: "Perplexity", tex: "\\mathrm{PPL}=P(w_{1:N})^{-1/N}" },
    ],
    complexity: { train: "O(N)", predict: "O(1)\\text{ lookup}", memory: "O(\\#\\text{distinct n-grams})", note: "Counting is linear in corpus size, but the number of distinct n-grams explodes with n: Google's 2006 Web 1T corpus had ~1 billion 5-grams." },
    history: [
      { year: "1913", text: "<b>Markov</b> models letter sequences in Pushkin's <i>Eugene Onegin</i>." },
      { year: "1948", text: "<b>Shannon</b> generates text from letter and word n-gram statistics." },
      { year: "1980s", text: "<b>IBM</b> (Jelinek et al.) makes trigram LMs the backbone of speech recognition." },
      { year: "1995", text: "<b>Kneser & Ney</b> smoothing; <b>Chen & Goodman</b> (1998) compare smoothing methods." },
      { year: "2007", text: "<b>Brants et al.</b>: 'stupid back-off' over trillions of tokens for machine translation." },
      { year: "2024", text: "<b>Infini-gram</b> (Liu et al.) builds ∞-gram models over trillions of tokens with suffix arrays, useful for analysing LLM training data." },
    ],
    libraries: [["NLTK", "nltk.lm.KneserNeyInterpolated(3).fit(train, vocab)"], ["KenLM", "lmplz -o 5 < text > model.arpa", "fast production n-gram LMs"], ["infini-gram", "API for ∞-gram counts over large corpora"]],
    related: [{ id: "neural-lm", why: "replaces counts with learned parameters" }, { id: "softmax-ce", why: "perplexity and cross-entropy" }, { id: "decoding", why: "sampling strategies" }, { id: "bpe", why: "frequency counting again" }],
  });

  MLApp.register({
    id: "ngram",
    name: "N-gram LMs & Perplexity",
    category: "Language Modelling",
    tagline: "count, condition, sample, score",
    description: "The original language model: count which words follow which, turn counts into conditional probabilities, sample text from them, and score a held-out sentence with perplexity. See why unseen n-grams make perplexity infinite and how smoothing fixes it.",
    info: {
      type: "Statistical language model - estimates next-word probabilities from counts of fixed-length word sequences.",
      scenario: "Historically speech recognition, machine translation and spelling correction. Today: baselines, fast lexical scoring, data-contamination analysis, and the conceptual starting point for neural LMs.",
      inputs: "A tokenised corpus; n; a smoothing method.",
      output: "P(next word | previous n − 1 words) for any context.",
      intuition: {
        definition: "Language modelling means assigning probabilities to sequences. The chain rule breaks a sentence's probability into next-word predictions; an n-gram model approximates each prediction by looking only at the last n − 1 words and using relative frequencies from a corpus.",
        steps: ["Count every n-gram and every (n − 1)-gram context.", "Divide: P(w | h) = C(h, w) / C(h).", "Smooth so unseen n-grams get some probability.", "Generate by sampling word after word.", "Evaluate with perplexity on held-out text."],
        applications: ["Speech recognition decoders", "Keyboard next-word suggestion (historically)", "Detecting training-data contamination", "Baselines for LM evaluation"],
      },
      math: [
        { title: "Chain rule", formula: "P(w₁…w_T) = Π P(wₜ | w_{<t})", note: "Exact; every LM, including GPT, factorises this way." },
        { title: "Markov assumption", formula: "P(wₜ | w_{<t}) ≈ P(wₜ | w_{t−n+1:t−1})", note: "Finite memory: the defining limitation." },
        { title: "MLE", formula: "P(w | h) = C(h w) / C(h)", note: "Maximum-likelihood estimate from counts." },
        { title: "Add-k", formula: "(C + k) / (C(h) + k|V|)", note: "Simplest smoothing; Kneser-Ney is much better in practice." },
        { title: "Perplexity", formula: "exp(−(1/N) Σ log P)", note: "The weighted branching factor; lower is better." },
      ],
      pipeline: [{ label: "corpus" }, { label: "count n-grams" }, { label: "normalise" }, { label: "smooth" }, { label: "sample / score", accent: "green" }],
      decisionFunction: { text: "next ∼ C(h, ·) / C(h)", mechanism: "A lookup table of conditional distributions, one per observed context." },
      lossFunction: { text: "maximise Σ log P(wₜ | h_t)  ⇔  minimise perplexity", mechanism: "Counting gives the exact maximum-likelihood solution; no gradient descent needed." },
      assumptions: [{ name: "Finite history", why: "Long-range dependencies are invisible.", check: "'The keys to the cabinet <b>are</b>…' agreement fails if the subject is out of the window." }, { name: "Test data looks like training data", why: "Counts only cover what was seen.", check: "Measure out-of-vocabulary rate." }],
      regularization: [{ name: "Back-off (Katz)", formula: "use (n−1)-gram if n-gram unseen", note: "Falls back to shorter contexts." }, { name: "Interpolation", formula: "λ₃P₃ + λ₂P₂ + λ₁P₁", note: "Mix orders always." }, { name: "Kneser-Ney", formula: "continuation counts", note: "'Francisco' is frequent but follows only 'San'; KN discounts it as a novel continuation." }],
      hyperparameters: [{ name: "n", range: "1 - 5", increasing: "More context, far sparser counts.", strategy: "3–5 with lots of data and good smoothing." }, { name: "k (add-k)", range: "0 - 1", increasing: "Flatter distributions, less overfitting.", strategy: "Tune on held-out perplexity." }],
      metrics: ["Perplexity on held-out text", "Out-of-vocabulary rate", "Word error rate when used in ASR"],
      typicalUses: ["Baselines", "Fast lexical models"],
      diagnostics: ["Infinite perplexity → zero-probability event; add smoothing.", "Generated text copies training sentences → overfitting from high n on tiny data."],
      advantages: ["Trivial to train and interpret", "Exact, fast lookups", "Scales to trillions of tokens with simple counting"],
      limitations: [{ name: "Sparsity", note: "most n-grams never appear", fix: "smoothing; neural LMs share statistics via embeddings." }, { name: "No generalisation across similar words", note: "'cat sat' tells nothing about 'dog sat'", fix: "embeddings (neural LMs)." }, { name: "Short context", note: "n ≤ 5 in practice", fix: "RNNs, transformers." }],
      pitfalls: [{ problem: "Evaluating on training sentences", solution: "Perplexity on seen data is meaninglessly low." }, { problem: "Comparing perplexities with different vocabularies", solution: "Keep tokenisation identical, or use bits per character." }],
      workedExample: {
        setup: "Counts: C(the) = 20, C(the cat) = 4, C(the dog) = 3, |V| = 76, k = 0.",
        steps: ["P(cat | the) = 4/20 = 0.20.", "P(dog | the) = 3/20 = 0.15.", "P(banana | the) = 0/20 = 0: unseen.", "With k = 0.05: P(banana | the) = 0.05/(20 + 3.8) ≈ 0.0021."],
        result: "Smoothing turns impossible into unlikely",
      },
      quickRef: [{ name: "Bigram", formula: "C(ab)/C(a)" }, { name: "PPL", formula: "exp(mean NLL)" }, { name: "Add-k", formula: "(C+k)/(C(h)+k|V|)" }],
      code: `from collections import Counter, defaultdict
big = defaultdict(Counter)
for s in corpus:
    toks = ["<s>"] + s.split() + ["</s>"]
    for a, b in zip(toks, toks[1:]): big[a][b] += 1
p = lambda b, a: big[a][b] / sum(big[a].values())
print(p("cat", "the"))`,
      whyChain: [
        { q: "Why can't we just use a big n?", a: "The number of possible n-grams grows as |V|ⁿ; with n = 5 and |V| = 50k that is 3×10²³ cells. Almost all are unseen, so estimates become zero or noise." },
        { q: "What does perplexity 10 mean?", a: "On average the model is as uncertain as if it were choosing uniformly among 10 words at each step." },
        { q: "What did neural LMs change?", a: "They map words to embeddings so that similar words share statistical strength, and they condition on long (eventually unbounded) contexts with a fixed number of parameters." },
      ],
    },
    mount,
  });
})();
