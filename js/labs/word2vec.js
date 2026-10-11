(() => {
  const { ui, col, fmt, esc } = Lab;
  const CATS = [
    ["cat", "dog", "mouse", "fish", "bone", "animal", "rug", "mat"],
    ["king", "queen", "prince", "princess", "throne", "land", "ruled", "horse"],
    ["paris", "tokyo", "rome", "berlin", "delhi", "france", "japan", "italy", "germany", "india", "capital"],
    ["model", "tokens", "token", "attention", "transformer", "layers", "predicts", "reads"],
    ["rain", "sun", "sea", "city", "cold", "warm"],
    ["apple", "banana", "rice", "curry", "ate"],
  ];
  const catOf = (w) => CATS.findIndex((c) => c.includes(w));
  const sig = (z) => 1 / (1 + Math.exp(-z));

  function prepare(window_) {
    const sents = LLM.CORPUS.map((s) => s.split(" "));
    const counts = new Map();
    sents.flat().forEach((w) => counts.set(w, (counts.get(w) || 0) + 1));
    const vocab = [...counts.keys()];
    const idx = new Map(vocab.map((w, i) => [w, i]));
    const pairs = [];
    for (const s of sents) s.forEach((w, i) => { for (let j = Math.max(0, i - window_); j <= Math.min(s.length - 1, i + window_); j++) if (j !== i) pairs.push([idx.get(w), idx.get(s[j])]); });
    // unigram^0.75 noise distribution
    const pw = vocab.map((w) => Math.pow(counts.get(w), 0.75)); const Z = pw.reduce((a, b) => a + b, 0);
    const cdf = []; let acc = 0; for (const p of pw) { acc += p / Z; cdf.push(acc); }
    return { vocab, idx, pairs, cdf, counts };
  }
  function train(P) {
    const D = prepare(P.window);
    const R = LLM.rng(P.seed);
    const V = D.vocab.length, d = P.dim;
    const Win = Array.from({ length: V }, () => Array.from({ length: d }, () => (R.next() - 0.5) / d));
    const Wout = Array.from({ length: V }, () => new Array(d).fill(0));
    const sample = () => { const u = R.next(); let lo = 0, hi = D.cdf.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (D.cdf[m] < u) lo = m + 1; else hi = m; } return lo; };
    const snaps = [];
    const detail = [];
    const ck = new Set(Lab.checkpoints(P.epochs, 40));
    const snap = (e, loss) => snaps.push({ e, loss, W: Win.map((r) => r.slice()) });
    for (let e = 0; e <= P.epochs; e++) {
      let L = 0, n = 0;
      if (e > 0) {
        const order = D.pairs.map((_, i) => i).sort(() => R.next() - 0.5);
        for (const pi of order) {
          const [c, o] = D.pairs[pi];
          const negs = Array.from({ length: P.neg }, sample).filter((k) => k !== o);
          const vc = Win[c], grad = new Array(d).fill(0);
          const targets = [[o, 1], ...negs.map((k) => [k, 0])];
          const rec = detail.length < 3 && e === 1 ? { c, o, negs, before: targets.map(([k]) => sig(LLM.dot(vc, Wout[k]))) } : null;
          for (const [k, label] of targets) {
            const s = sig(LLM.dot(vc, Wout[k]));
            const g = (s - label) * P.lr;
            L += label ? -Math.log(Math.max(s, 1e-9)) : -Math.log(Math.max(1 - s, 1e-9));
            for (let i = 0; i < d; i++) { grad[i] += g * Wout[k][i]; Wout[k][i] -= g * vc[i]; }
          }
          for (let i = 0; i < d; i++) vc[i] -= grad[i];
          if (rec) { rec.after = targets.map(([k]) => sig(LLM.dot(vc, Wout[k]))); rec.W = Win.map((r) => r.slice()); detail.push(rec); }
          n++;
        }
      }
      if (ck.has(e)) snap(e, n ? L / n : null);
    }
    return { D, snaps, detail };
  }
  function buildFrames(T, P) {
    const { D, snaps, detail } = T;
    const frames = [];
    frames.push({ phase: "data", major: true, title: `Turn ${LLM.CORPUS.length} sentences into ${D.pairs.length} (centre, context) training pairs`, text: `Skip-gram slides a window of ±${P.window} words over the text. Each word predicts its neighbours. Vocabulary: ${D.vocab.length} words; every word starts with a random ${P.dim}-dimensional vector.`, tex: "\\max\\ \\sum_t\\sum_{-c\\le j\\le c,\\,j\\ne0}\\log p(w_{t+j}\\mid w_t)", st: { s: 0 }, m: { loss: null } });
    detail.forEach((r, i) => {
      const w = (k) => D.vocab[k];
      frames.push({ phase: "pair", major: i === 0, title: `Pair ${i + 1}: centre “${w(r.c)}”, true context “${w(r.o)}”, ${r.negs.length} negatives`, text: `Negative sampling replaces the full softmax over the vocabulary: push σ(v_centre · u_context) toward 1 for the real neighbour, and toward 0 for ${r.negs.length} random words drawn from unigram<sup>0.75</sup> (${r.negs.map((k) => `“${esc(w(k))}”`).join(", ")}).`, tex: "\\mathcal L=-\\log\\sigma(u_o^\\top v_c)-\\sum_{k=1}^{K}\\log\\sigma(-u_{k}^\\top v_c)", st: { s: 0, det: r }, m: { loss: null } });
    });
    snaps.forEach((s, i) => {
      if (s.e === 0) return;
      const nn = neighbours(s.W, D, P.probe);
      frames.push({ phase: "train", major: i === 1, title: `Epoch ${s.e}: loss ${fmt(s.loss, 3)} · nearest to “${P.probe}”: ${nn.slice(0, 3).map((n) => n.w).join(", ")}`, text: s.e < 5 ? "Early on the vectors are still near random. Words only move when they appear in a pair." : "Words that share contexts (cat/dog both 'sat on the', king/queen both 'ruled the land') are pulled toward the same context vectors, so they end up near each other, which the colours (never shown to the model) confirm.", tex: "v_c\\leftarrow v_c-\\eta\\Big[(\\sigma(u_o^\\top v_c)-1)u_o+\\sum_k\\sigma(u_k^\\top v_c)u_k\\Big]", st: { s: i }, m: { loss: s.loss } });
    });
    return frames;
  }
  function neighbours(W, D, probe) {
    const i = D.idx.get(probe); if (i == null) return [];
    return D.vocab.map((w, j) => ({ w, s: LLM.cos(W[i], W[j]) })).filter((x) => x.w !== probe).sort((a, b) => b.s - a.s);
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "w2v", fps: 3,
      plane: { w: 640, h: 400, ticks: false },
      legend: ui.legend([[col(0), "animals"], [col(1), "royalty"], [col(2), "places"], [col(3), "ML words"], [col(4), "weather/city"], [col(5), "food"], ["var(--text-faint)", "other"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "skip-gram", html: ui.range("dim", "embedding dimension", 2, 24, 1, 12) + ui.range("window", "context window ±", 1, 4, 1, 2) + ui.range("neg", "negative samples K", 1, 10, 1, 5) },
        { title: "training", html: ui.range("lr", "learning rate", 0.01, 0.3, 0.01, 0.08) + ui.range("epochs", "epochs", 10, 200, 10, 80) + ui.range("seed", "seed", 1, 20, 1, 3) + ui.select("probe", "probe word", ["cat", "king", "paris", "model", "rain", "apple"], "king") },
      ],
      phases: { data: { label: "data", color: 0 }, pair: { label: "one update", color: 3 }, train: { label: "training", color: 2 } },
      panels: [{ id: "nn", title: "nearest neighbours of the probe word", sub: "cosine similarity, updated every epoch", html: `<div data-r="nn"></div>` }, { id: "det", title: "the update for one pair", html: `<div data-r="det"></div>` }],
      charts: [{ id: "loss", title: "negative-sampling loss", series: [{ key: "loss", label: "loss / pair", color: col(1) }] }],
      onFrame: render,
    });
    const pl = lab.plane;
    let T = null, proj = null;
    const P = () => ({ dim: lab.val("dim"), window: lab.val("window"), neg: lab.val("neg"), lr: lab.val("lr"), epochs: lab.val("epochs"), seed: lab.val("seed"), probe: lab.val("probe") });
    function rebuild(at = "start") {
      T = train(P());
      const last = T.snaps[T.snaps.length - 1].W;
      proj = LLM.pca2(last);
      lab.load(buildFrames(T, P()), { at, play: at === "start" });
    }
    function render(f) {
      const s = T.snaps[f.st.s];
      const W = f.st.det ? f.st.det.W : s.W;
      const pts = W.map((r, i) => { const p = proj.project(r); return { w: T.D.vocab[i], x: p[0], y: p[1], c: catOf(T.D.vocab[i]) }; });
      if (!proj.dom) {
        const fin = T.snaps[T.snaps.length - 1].W.map((r) => proj.project(r));
        const xs = fin.map((q) => q[0]).sort((a, b) => a - b), ys = fin.map((q) => q[1]).sort((a, b) => a - b);
        const q = (a, t) => a[Math.floor(t * (a.length - 1))];
        const px = (q(xs, 0.98) - q(xs, 0.02)) * 0.12, py = (q(ys, 0.98) - q(ys, 0.02)) * 0.12;
        proj.dom = [[q(xs, 0.02) - px, q(xs, 0.98) + px * 2.5], [q(ys, 0.02) - py, q(ys, 0.98) + py]];
      }
      pl.setDomain(proj.dom[0], proj.dom[1]);
      for (const k of ["links", "mid", "pts", "top"]) pl.layers[k].selectAll("*").remove();
      const det = f.st.det;
      const hlSet = det ? new Set([det.c, det.o, ...det.negs]) : null;
      if (det) {
        const pc = pts[det.c];
        [[det.o, "var(--series-3)"], ...det.negs.map((k) => [k, "var(--series-2)"])].forEach(([k, c]) => pl.layers.links.append("line").attr("x1", pl.x(pc.x)).attr("y1", pl.y(pc.y)).attr("x2", pl.x(pts[k].x)).attr("y2", pl.y(pts[k].y)).attr("stroke", c).attr("stroke-dasharray", "4 3").attr("stroke-width", 1.4));
      }
      const probe = P().probe;
      pts.forEach((p, i) => {
        const big = p.w === probe || (hlSet && hlSet.has(i));
        pl.layers.mid.append("circle").attr("cx", pl.x(p.x)).attr("cy", pl.y(p.y)).attr("r", big ? 6 : 4).attr("fill", p.c >= 0 ? col(p.c) : "var(--text-faint)").attr("opacity", hlSet && !hlSet.has(i) ? 0.35 : 0.95).attr("stroke", p.w === probe ? "var(--text)" : "var(--bg)").attr("stroke-width", p.w === probe ? 2 : 1);
        if (p.c >= 0 || big) pl.layers.mid.append("text").attr("x", pl.x(p.x) + 6).attr("y", pl.y(p.y) + 3).attr("class", big ? "lbl-strong" : "lbl").style("font-size", "9.5px").attr("opacity", hlSet && !hlSet.has(i) ? 0.35 : 1).text(p.w);
      });
      const nn = neighbours(W, T.D, probe).slice(0, 8);
      lab.R("nn").innerHTML = LLM.pbars(nn.map((n, i) => ({ l: n.w, v: Math.max(0, n.s), text: fmt(n.s, 2), color: catOf(n.w) >= 0 ? col(catOf(n.w)) : null })), { max: 1, pct: false });
      lab.R("det").innerHTML = det ? `<table class="mini-table"><tr><th>word</th><th>label</th><th>σ(u·v) before</th><th>after</th></tr>${[det.o, ...det.negs].map((k, j) => `<tr><td class="mono">${esc(T.D.vocab[k])}</td><td>${j === 0 ? "1 (real)" : "0 (noise)"}</td><td>${fmt(det.before[j], 3)}</td><td>${fmt(det.after[j], 3)}</td></tr>`).join("")}</table>` : `<span class="dimtxt">Step to the first frames to see a single update in detail.</span>`;
      lab.readout(`<div class="kv"><span>vocabulary</span><b>${T.D.vocab.length}</b><span>training pairs</span><b>${T.D.pairs.length}</b><span>parameters (2·|V|·d)</span><b>${2 * T.D.vocab.length * P().dim}</b><span>epoch</span><b>${det ? 1 : s.e}</b></div><div class="note">The 2-D view uses PCA fitted on the final vectors so you can watch words move into place.</div>`);
    }
    lab.watch(["dim", "window", "neg", "lr", "epochs", "seed", "probe"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("word2vec", {
    traits: { stage: "model", year: "2013", level: 2, math: 2, prod: 1, trend: false },
    tex: [
      { name: "Skip-gram objective", tex: "\\frac1T\\sum_{t}\\sum_{-c\\le j\\le c}\\log p(w_{t+j}\\mid w_t)" },
      { name: "Full softmax (expensive)", tex: "p(o\\mid c)=\\frac{\\exp(u_o^\\top v_c)}{\\sum_{w\\in V}\\exp(u_w^\\top v_c)}" },
      { name: "Negative sampling", tex: "\\log\\sigma(u_o^\\top v_c)+\\sum_{k=1}^K\\mathbb E_{w_k\\sim P_n}\\log\\sigma(-u_{w_k}^\\top v_c)" },
      { name: "Noise distribution", tex: "P_n(w)\\propto f(w)^{3/4}" },
      { name: "Implicit factorisation (Levy & Goldberg)", tex: "u_o^\\top v_c\\approx\\mathrm{PMI}(o,c)-\\log K" },
    ],
    complexity: { train: "O(N\\,c\\,K\\,d)", predict: "O(1)\\text{ lookup}", memory: "O(|V|\\,d)", note: "N tokens, window c, K negatives, dimension d. Negative sampling cuts the per-pair cost from O(|V|d) to O(Kd), which is what made training on billions of words practical in 2013." },
    history: [
      { year: "2003", text: "<b>Bengio et al.</b>: neural probabilistic language model learns word vectors as a by-product." },
      { year: "2008", text: "<b>Collobert & Weston</b>: unified NLP architecture with pre-trained embeddings." },
      { year: "2013", text: "<b>Mikolov et al.</b> (Google): CBOW and skip-gram; negative sampling and phrase vectors in the follow-up paper." },
      { year: "2014", text: "<b>Levy & Goldberg</b> show SGNS implicitly factorises a shifted PMI matrix; <b>GloVe</b> factorises co-occurrence counts directly." },
      { year: "2016", text: "<b>fastText</b> (Bojanowski et al.) adds character n-grams for rare and unseen words." },
    ],
    libraries: [["gensim", "Word2Vec(sentences, vector_size=100, window=5, sg=1, negative=5)"], ["fastText", "fasttext.train_unsupervised('data.txt', model='skipgram')"], ["PyTorch", "two nn.Embedding tables + BCEWithLogits on dot products"]],
    related: [{ id: "embeddings", why: "what the vectors are for" }, { id: "ngram", why: "the counting alternative" }, { id: "clip", why: "contrastive learning, same idea" }, { id: "neural-lm", why: "embeddings learned inside an LM" }],
  });

  MLApp.register({
    id: "word2vec",
    name: "word2vec (Skip-gram)",
    category: "Embeddings",
    tagline: "predict neighbours, learn vectors",
    description: "Train real word embeddings in your browser with skip-gram and negative sampling on a tiny corpus. Inspect a single update (true neighbour pulled in, random words pushed away), then watch animals, royalty, capitals and ML words drift into their own clusters epoch by epoch.",
    info: {
      type: "Self-supervised representation learning - a shallow two-layer network trained to predict context words; the hidden layer is the embedding.",
      scenario: "Historically the standard way to pre-train word vectors (2013–2018). Its ideas live on: contrastive objectives with negatives power CLIP, sentence-embedding models and retrieval.",
      inputs: "A large text corpus, a window size, a dimension d and a number of negative samples K.",
      output: "Two tables: input (centre) vectors v and output (context) vectors u; v is usually kept as the embedding.",
      intuition: {
        definition: "Ask each word to predict the words around it. To do that cheaply, turn it into binary classification: is this (word, neighbour) pair real or a random fake? Words that occur in similar contexts receive similar gradient pushes and therefore end up with similar vectors.",
        steps: ["Slide a window over text to make (centre, context) pairs.", "Score a pair by the dot product of their vectors.", "Raise σ(score) for real pairs; lower it for K sampled negatives.", "Update both vectors by SGD.", "After many passes, neighbourhoods in vector space mirror shared contexts."],
        applications: ["Pre-trained word features for NLP models (pre-2018)", "Item2vec and graph embeddings (DeepWalk, node2vec)", "Recommendation (product co-purchase vectors)", "Teaching the distributional hypothesis"],
      },
      math: [
        { title: "Score", formula: "s(c, o) = u_oᵀ v_c", note: "Two separate tables avoid a word trivially matching itself." },
        { title: "Binary loss", formula: "−log σ(u_oᵀv_c) − Σ_k log σ(−u_kᵀv_c)", note: "Logistic regression: real pair vs K noise pairs." },
        { title: "Gradient on v_c", formula: "(σ(u_oᵀv_c) − 1)u_o + Σ_k σ(u_kᵀv_c)u_k", note: "Pull toward the real context vector, push away from sampled ones." },
        { title: "Noise distribution", formula: "P_n ∝ freq^0.75", note: "Flattens the unigram distribution so rare words get sampled more often." },
        { title: "Subsampling frequent words", formula: "discard w with prob 1 − √(t/f(w))", note: "Removes most 'the', 'a', speeding training and improving rare-word vectors." },
      ],
      pipeline: [{ label: "corpus" }, { label: "window pairs" }, { label: "+ K negatives" }, { label: "σ(u·v)" }, { label: "SGD" }, { label: "vectors", accent: "green" }],
      decisionFunction: { text: "p(real | c, o) = σ(u_oᵀ v_c)", mechanism: "A dot product followed by a sigmoid; after training, high dot products mean 'these words keep company'." },
      lossFunction: { text: "L = −log σ(u_oᵀv_c) − Σ_{k=1}^{K} log σ(−u_{w_k}ᵀv_c)", mechanism: "Noise-contrastive: the model only needs to tell real neighbours from noise, not normalise over the whole vocabulary." },
      assumptions: [{ name: "Distributional hypothesis", why: "Vectors only see co-occurrence.", check: "Antonyms often end up close (they share contexts)." }, { name: "Enough data per word", why: "Rare words get few updates.", check: "Set min_count; use fastText subwords for rare words." }],
      regularization: [{ name: "CBOW", formula: "predict centre from averaged context", note: "Faster, slightly worse on rare words." }, { name: "GloVe", formula: "weighted least squares on log co-occurrence", note: "Global counts instead of windows." }, { name: "fastText", formula: "v_w = Σ char n-gram vectors", note: "Handles morphology and unseen words." }],
      hyperparameters: [{ name: "dimension d", range: "50 - 300", increasing: "More nuance, needs more data.", strategy: "100–300 for large corpora." }, { name: "window c", range: "2 - 10", increasing: "Small = syntactic similarity; large = topical similarity.", strategy: "5 is a common default." }, { name: "negatives K", range: "2 - 20", increasing: "Better estimates, slower.", strategy: "5–20 for small data, 2–5 for large." }, { name: "learning rate", range: "0.025 → 0", increasing: "Faster, noisier.", strategy: "Linear decay." }],
      metrics: ["Analogy accuracy (Google analogy set)", "Word-similarity correlation", "Training loss"],
      typicalUses: ["Feature initialisation", "Similarity lookup"],
      diagnostics: ["Too small a corpus gives noisy neighbours (expected here with 33 sentences).", "Neighbours dominated by frequent words → enable subsampling."],
      advantages: ["Extremely cheap to train", "Interpretable neighbourhoods and analogies", "Simple objective that generalises (contrastive learning)"],
      limitations: [{ name: "One vector per word", note: "no context, polysemy merged", fix: "contextual models (BERT, LLMs)." }, { name: "Needs lots of text", note: "quality grows with corpus size", fix: "pre-trained vectors." }],
      pitfalls: [{ problem: "Comparing u and v vectors", solution: "Keep one table (v) or average them; they live in different roles." }, { problem: "Not excluding the query words in analogies", solution: "Otherwise 'king' is the nearest answer to king − man + woman." }],
      workedExample: {
        setup: "Centre v_c = (0.5, 0), real context u_o = (1, 0), one negative u_k = (0, 1), η = 0.1.",
        steps: ["σ(u_o·v_c) = σ(0.5) = 0.622; σ(u_k·v_c) = σ(0) = 0.5.", "Gradient on v_c: (0.622 − 1)(1, 0) + 0.5(0, 1) = (−0.378, 0.5).", "Update: v_c ← (0.5, 0) − 0.1(−0.378, 0.5) = (0.538, −0.05).", "v_c moves toward the real context and away from the negative."],
        result: "v_c = (0.538, −0.05)",
      },
      quickRef: [{ name: "Score", formula: "uᵀv" }, { name: "Loss", formula: "−log σ(pos) − Σ log σ(−neg)" }, { name: "Noise", formula: "f^0.75" }],
      code: `from gensim.models import Word2Vec
sents = [s.split() for s in corpus]
m = Word2Vec(sents, vector_size=100, window=5, sg=1, negative=5, min_count=1, epochs=50)
print(m.wv.most_similar("king"))
print(m.wv.most_similar(positive=["king", "woman"], negative=["man"]))`,
      whyChain: [
        { q: "Why negative sampling instead of softmax?", a: "The softmax denominator sums over the whole vocabulary for every pair. Sampling K negatives approximates the gradient at O(K) cost, a speed-up of thousands." },
        { q: "Why two vector tables?", a: "A word rarely appears in its own context window, so with one table the model would want v·v small, which conflicts with ‖v‖ growing. Separate roles avoid the conflict." },
        { q: "What does SGNS optimise implicitly?", a: "Levy & Goldberg showed the optimum satisfies u_oᵀv_c = PMI(o, c) − log K: word2vec is a factorisation of a shifted pointwise mutual information matrix." },
      ],
    },
    mount,
  });
})();
