(() => {
  const { ui, col, fmt, esc } = Lab;
  const SETS = {
    people: { name: "royalty & people", words: ["king", "queen", "prince", "princess", "man", "woman", "boy", "girl", "father", "mother"], cat: (w) => (/king|queen|prince/.test(w) ? 0 : 1) },
    capitals: { name: "capitals & countries", words: ["paris", "france", "tokyo", "japan", "rome", "italy", "berlin", "germany", "delhi", "india"], cat: (w) => (["paris", "tokyo", "rome", "berlin", "delhi"].includes(w) ? 2 : 3) },
    mixed: { name: "mixed topics", words: ["cat", "dog", "lion", "apple", "banana", "pizza", "car", "bus", "bike", "computer", "gpu", "model", "king", "queen", "paris", "rain"], cat: (w) => (["cat", "dog", "lion"].includes(w) ? 0 : ["apple", "banana", "pizza"].includes(w) ? 1 : ["car", "bus", "bike"].includes(w) ? 2 : ["computer", "gpu", "model"].includes(w) ? 3 : ["king", "queen"].includes(w) ? 4 : 5) },
  };
  const ANALOGIES = [
    ["king", "man", "woman", "queen", "people"], ["prince", "boy", "girl", "princess", "people"], ["father", "man", "woman", "mother", "people"],
    ["paris", "france", "japan", "tokyo", "capitals"], ["rome", "italy", "germany", "berlin", "capitals"], ["delhi", "india", "france", "paris", "capitals"],
  ];
  const sim = (a, b, metric) => metric === "cos" ? LLM.cos(a, b) : metric === "dot" ? LLM.dot(a, b) : -Math.sqrt(LLM.dot(LLM.sub(a, b), LLM.sub(a, b)));

  function buildFrames(P) {
    const set = SETS[P.set];
    const ws = set.words;
    const V = ws.map((w) => LLM.wordVec(w));
    const pca = LLM.pca2(V);
    const pts = pca.points.map((p, i) => ({ w: ws[i], x: p[0], y: p[1], c: set.cat(ws[i]) }));
    const q = ws.includes(P.query) ? P.query : ws[0];
    const qv = LLM.wordVec(q);
    const nn = ws.filter((w) => w !== q).map((w) => ({ w, s: sim(qv, LLM.wordVec(w), P.metric) })).sort((a, b) => b.s - a.s);
    const A = ANALOGIES[P.analogy];
    const frames = [];
    const base = { pts, q, nn, pca };
    frames.push({ phase: "onehot", major: true, title: `One-hot: each of ${ws.length} words is its own axis`, text: "The naive representation gives word i a vector with a 1 in position i and 0 elsewhere. Every pair of words is orthogonal, so “king” is exactly as similar to “queen” as to “banana”: no notion of meaning, and the vector is as long as the vocabulary.", tex: "e_i=(0,\\dots,0,\\underbrace{1}_{i},0,\\dots,0)\\in\\{0,1\\}^{|V|},\\quad e_i\\cdot e_j=0", st: { ...base, show: "onehot" } });
    frames.push({ phase: "lookup", major: true, title: "Dense embeddings: a learned table, one row per token", text: `Multiplying a one-hot vector by a matrix E just selects a row, so an embedding layer is a lookup table. Here each word gets a ${V[0].length}-dimensional vector. Real LLMs use d = 2,048–16,384 and learn E by backprop.`, tex: "x=e_i^{\\top}E=E[i,:]\\in\\mathbb R^{d}", st: { ...base, show: "matrix" } });
    frames.push({ phase: "space", title: "Project to 2-D to look at the geometry", text: "PCA keeps the two directions of greatest variance. Words that are used in similar ways land near each other: the clusters you see were never labelled, they fall out of the vectors.", tex: "\\text{2-D view}=\\text{top-2 principal components of }E", st: { ...base, show: "space" } });
    frames.push({ phase: "sim", major: true, title: `Similarity: nearest neighbours of “${q}”`, text: `${P.metric === "cos" ? "Cosine similarity compares directions and ignores length." : P.metric === "dot" ? "Dot product mixes direction and length (it is what attention and retrieval actually compute)." : "Euclidean distance (shown negated so higher = closer)."} Closest to “${esc(q)}”: ${nn.slice(0, 3).map((n) => `“${esc(n.w)}” (${fmt(n.s, 2)})`).join(", ")}.`, tex: P.metric === "cos" ? "\\cos(u,v)=\\frac{u\\cdot v}{\\lVert u\\rVert\\,\\lVert v\\rVert}" : P.metric === "dot" ? "u\\cdot v=\\sum_k u_kv_k" : "-\\lVert u-v\\rVert_2", st: { ...base, show: "sim" } });
    // analogy
    const aw = SETS[A[4]].words;
    const va = LLM.wordVec(A[0]), vb = LLM.wordVec(A[1]), vc = LLM.wordVec(A[2]);
    const target = LLM.add(LLM.sub(va, vb), vc);
    const cands = aw.filter((w) => ![A[0], A[1], A[2]].includes(w)).map((w) => ({ w, s: LLM.cos(target, LLM.wordVec(w)) })).sort((a, b) => b.s - a.s);
    const pca2 = LLM.pca2(aw.map((w) => LLM.wordVec(w)));
    const apts = aw.map((w, i) => ({ w, x: pca2.points[i][0], y: pca2.points[i][1], c: SETS[A[4]].cat(w) }));
    const tp = pca2.project(target);
    const ab = { ...base, pts: apts, an: { A, tp, cands, pa: pca2.project(va), pb: pca2.project(vb), pc: pca2.project(vc) } };
    frames.push({ phase: "analogy", major: true, title: `Analogy: ${A[0]} − ${A[1]} + ${A[2]} = ?`, text: `Directions in embedding space can encode relations. The offset from “${A[1]}” to “${A[0]}” is roughly the same as from “${A[2]}” to “${A[3]}”.`, tex: `v_{\\text{${A[0]}}}-v_{\\text{${A[1]}}}+v_{\\text{${A[2]}}}`, st: { ...ab, show: "analogy", stage: 1 } });
    frames.push({ phase: "analogy", title: `Move along the “${A[1]} → ${A[0]}” direction starting from “${A[2]}”`, text: "Vector arithmetic: subtract the shared attribute, add the new one. The dashed arrows are parallel offsets.", tex: `v=v_{\\text{${A[2]}}}+(v_{\\text{${A[0]}}}-v_{\\text{${A[1]}}})`, st: { ...ab, show: "analogy", stage: 2 } });
    frames.push({ phase: "analogy", title: `Nearest word to the result: “${cands[0].w}” (cos ${fmt(cands[0].s, 3)})`, text: cands[0].w === A[3] ? `Correct: the closest remaining word is “${esc(A[3])}”. Real word2vec gets ~60–70% of such analogy questions right; the input words themselves are excluded from the search.` : `The expected answer “${esc(A[3])}” is not first here, a reminder that analogies in real embeddings are noisy too.`, tex: "\\hat w=\\arg\\max_{w\\notin\\{a,b,c\\}}\\cos(v,v_w)", st: { ...ab, show: "analogy", stage: 3 } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "emb", fps: 0.8,
      plane: { w: 640, h: 400, xd: [-2, 2], yd: [-2, 2], ticks: false },
      legend: ui.legend([["var(--series-1)", "word vectors (2-D PCA view)"], ["var(--series-3)", "query / answer"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "vocabulary", html: ui.select("set", "word set", Object.entries(SETS).map(([k, v]) => [k, v.name]), "people") + ui.select("query", "query word", SETS.people.words, "king") + ui.select("metric", "similarity", [["cos", "cosine"], ["dot", "dot product"], ["euc", "−euclidean distance"]], "cos") },
        { title: "analogy", html: ui.select("analogy", "a − b + c", ANALOGIES.map((a, i) => [i, `${a[0]} − ${a[1]} + ${a[2]}`]), 0) },
      ],
      phases: { onehot: { label: "one-hot", color: 1 }, lookup: { label: "lookup table", color: 0 }, space: { label: "geometry", color: 4 }, sim: { label: "similarity", color: 2 }, analogy: { label: "analogy", color: 3 } },
      panels: [{ id: "mx", title: "pairwise similarity", sub: "cosine between every pair of words", html: `<div data-r="mx" class="hscroll"></div>` }, { id: "nn", title: "nearest neighbours", html: `<div data-r="nn"></div>` }],
      onFrame: render,
    });
    const pl = lab.plane;
    const P = () => ({ set: lab.val("set"), query: lab.val("query"), metric: lab.val("metric"), analogy: +lab.val("analogy") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function setQueryOptions() {
      const sel = lab.ctl("query"); const ws = SETS[lab.val("set")].words;
      sel.innerHTML = ws.map((w) => `<option value="${w}">${w}</option>`).join(""); sel.value = ws[0];
    }
    function render(f) {
      const st = f.st;
      for (const k of ["bg", "under", "mid", "links", "pts", "top"]) pl.layers[k].selectAll("*").remove();
      const pts = st.pts;
      const ex = d3.extent(pts.flatMap((p) => [p.x, p.y]).concat(st.an ? [st.an.tp[0], st.an.tp[1]] : []));
      const m = Math.max(Math.abs(ex[0]), Math.abs(ex[1])) * 1.25 || 1;
      pl.setDomain([-m * 1.45, m * 1.45], [-m, m]);
      if (st.show === "onehot" || st.show === "matrix") {
        const ws = pts.map((p) => p.w);
        const M = st.show === "onehot" ? ws.map((_, i) => ws.map((__, j) => (i === j ? 1 : 0))) : ws.map((w) => LLM.wordVec(w).slice(0, 14));
        const fo = pl.layers.top.append("foreignObject").attr("x", 40).attr("y", 20).attr("width", 580).attr("height", 370);
        const div = fo.append("xhtml:div").style("overflow", "hidden");
        Lab.matrix(div.node(), { cell: st.show === "onehot" ? 28 : 30, labelW: 70, labelH: 20, showValues: true, fmtv: (v) => (st.show === "onehot" ? String(v) : v.toFixed(1)) }).set(M, { rowL: ws, colL: st.show === "onehot" ? ws.map((w) => w.slice(0, 3)) : LLM.AXES.slice(0, 14).map((a) => a.slice(0, 4)) });
        if (st.show === "matrix") pl.layers.top.append("text").attr("x", 330).attr("y", 396).attr("text-anchor", "middle").attr("class", "lbl").text("first 14 of 40 dimensions; columns here happen to be readable axes, in a trained model they are not");
      } else {
        const qx = st.show === "sim" ? pts.find((p) => p.w === st.q) : null;
        if (qx) for (const n of st.nn.slice(0, 3)) { const p = pts.find((t) => t.w === n.w); pl.layers.links.append("line").attr("x1", pl.x(qx.x)).attr("y1", pl.y(qx.y)).attr("x2", pl.x(p.x)).attr("y2", pl.y(p.y)).attr("stroke", "var(--series-3)").attr("stroke-width", 1.5).attr("stroke-dasharray", "4 3"); }
        const ansW = st.an && st.stage === 3 ? st.an.cands[0].w : null;
        for (const p of pts) {
          const hl = (qx && p.w === st.q) || p.w === ansW || (st.an && st.an.A.slice(0, 3).includes(p.w));
          pl.layers.pts.append("circle").attr("cx", pl.x(p.x)).attr("cy", pl.y(p.y)).attr("r", hl ? 6.5 : 5).attr("fill", hl && (p.w === ansW || (qx && p.w === st.q)) ? "var(--series-3)" : col(p.c)).attr("stroke", "var(--bg)").attr("stroke-width", 1.4);
          pl.layers.pts.append("text").attr("x", pl.x(p.x) + 8).attr("y", pl.y(p.y) + 4).attr("class", hl ? "lbl-strong" : "lbl").text(p.w);
        }
        if (st.an) {
          const { pa, pb, pc, tp } = st.an;
          const arrow = (a, b, color, dash) => pl.layers.top.append("line").attr("x1", pl.x(a[0])).attr("y1", pl.y(a[1])).attr("x2", pl.x(b[0])).attr("y2", pl.y(b[1])).attr("stroke", color).attr("stroke-width", 2).attr("stroke-dasharray", dash).attr("marker-end", "url(#emb-arr)");
          const defs = pl.svg.select("defs"); if (defs.select("#emb-arr").empty()) defs.append("marker").attr("id", "emb-arr").attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto").append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", "var(--text)");
          arrow(pb, pa, "var(--series-4)", null);
          if (st.stage >= 2) { arrow(pc, tp, "var(--series-4)", "5 4"); pl.layers.top.append("circle").attr("cx", pl.x(tp[0])).attr("cy", pl.y(tp[1])).attr("r", 8).attr("fill", "none").attr("stroke", "var(--text)").attr("stroke-width", 1.5); pl.layers.top.append("text").attr("x", pl.x(tp[0]) - 10).attr("y", pl.y(tp[1]) - 10).attr("text-anchor", "end").attr("class", "lbl-strong").text("result"); }
        }
      }
      // panels
      const ws = (st.an ? SETS[st.an.A[4]].words : SETS[lab.val("set")].words);
      const M = ws.map((a) => ws.map((b) => LLM.cos(LLM.wordVec(a), LLM.wordVec(b))));
      Lab.matrix(lab.R("mx"), { cell: ws.length > 12 ? 20 : 26, labelW: 62, showValues: ws.length <= 12, fmtv: (v) => v.toFixed(1), maxW: 380 }).set(M, { rowL: ws, colL: ws.map((w) => w.slice(0, 3)), range: [-0.2, 1] });
      const list = st.an ? st.an.cands.slice(0, 6).map((c, i) => ({ l: c.w, v: Math.max(0, c.s), text: fmt(c.s, 3), on: i === 0 && st.stage === 3 })) : st.nn.slice(0, 7).map((n, i) => ({ l: n.w, v: P().metric === "cos" ? Math.max(0, n.s) : n.s - st.nn[st.nn.length - 1].s, text: fmt(n.s, 3), on: i === 0 }));
      lab.R("nn").innerHTML = `<div class="sub-cap">${st.an ? `closest to ${st.an.A[0]} − ${st.an.A[1]} + ${st.an.A[2]}` : `closest to “${st.q}”`}</div>` + LLM.pbars(list, { pct: false });
      lab.readout(`<div class="kv"><span>words</span><b>${pts.length}</b><span>dimensions</span><b>${LLM.wordVec("a").length}</b><span>one-hot size</span><b>${pts.length}</b><span>embedding params (|V|·d)</span><b>${pts.length * LLM.wordVec("a").length}</b></div><div class="note">The vectors here are built from hand-picked semantic axes plus noise, so they behave like trained embeddings but stay inspectable. Train real ones in the word2vec lab.</div>`);
    }
    lab.watch(["set"], () => { setQueryOptions(); rebuild(); });
    lab.watch(["query", "metric", "analogy"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("embeddings", {
    traits: { stage: "model", year: "2003", level: 1, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Embedding lookup", tex: "x_t=E[\\text{id}_t]\\in\\mathbb R^d,\\quad E\\in\\mathbb R^{|V|\\times d}" },
      { name: "Cosine similarity", tex: "\\cos(u,v)=\\frac{u^\\top v}{\\lVert u\\rVert\\lVert v\\rVert}" },
      { name: "Analogy (3CosAdd)", tex: "\\arg\\max_{w}\\cos\\big(v_w,\\ v_a-v_b+v_c\\big)" },
      { name: "Weight tying", tex: "\\text{logits}=h_T\\,E^{\\top}" },
    ],
    complexity: { train: "O(d)\\text{ per token (sparse update)}", predict: "O(1)\\text{ lookup}", memory: "O(|V|\\,d)", note: "Only the rows of tokens present in a batch receive gradient. Similarity search over N stored vectors is O(Nd) exactly, or sub-linear with ANN indexes (see Vector Search)." },
    history: [
      { year: "1954", text: "<b>Harris</b>: the distributional hypothesis; <b>Firth</b> (1957): “You shall know a word by the company it keeps.”" },
      { year: "1990", text: "<b>Deerwester et al.</b>: latent semantic analysis via SVD of term-document matrices." },
      { year: "2003", text: "<b>Bengio et al.</b>: neural language model with learned word feature vectors." },
      { year: "2013", text: "<b>Mikolov et al.</b>: word2vec and the king − man + woman ≈ queen result." },
      { year: "2014", text: "<b>Pennington, Socher & Manning</b>: GloVe." },
      { year: "2018", text: "Contextual embeddings: <b>ELMo</b>, then <b>BERT</b> give each occurrence its own vector." },
      { year: "2022+", text: "Sentence/document embedding models (e.g. E5, BGE, OpenAI text-embedding-3, Matryoshka embeddings) power semantic search and RAG." },
    ],
    libraries: [["PyTorch", "nn.Embedding(vocab_size, d_model)"], ["sentence-transformers", "SentenceTransformer('BAAI/bge-small-en-v1.5').encode(texts, normalize_embeddings=True)"], ["gensim", "KeyedVectors.most_similar(positive=['king','woman'], negative=['man'])"]],
    related: [{ id: "word2vec", why: "train embeddings yourself" }, { id: "positional-encoding", why: "adding position to the vectors" }, { id: "hybrid-search", why: "embeddings for retrieval" }, { id: "clip", why: "images and text in one space" }],
  });

  MLApp.register({
    id: "embeddings",
    name: "Embeddings & Analogies",
    category: "Embeddings",
    tagline: "one-hot → dense vectors → similarity",
    description: "Why one-hot vectors carry no meaning, how an embedding table turns token ids into dense vectors, what cosine similarity and nearest neighbours look like in that space, and how king − man + woman lands next to queen.",
    info: {
      type: "Representation - maps discrete tokens to points in a continuous vector space where geometry reflects meaning and usage.",
      scenario: "The first layer of every LLM (token embeddings), the last layer (unembedding, often tied), and stand-alone embedding models for semantic search, clustering, recommendation and RAG.",
      inputs: "Token ids (or whole texts for sentence-embedding models).",
      output: "A d-dimensional vector per token or per text.",
      intuition: {
        definition: "Instead of treating each word as an unrelated symbol, give every token a learned vector. Training pushes tokens that appear in similar contexts toward similar vectors, so distance and direction start to encode meaning: synonyms cluster, and consistent relationships (gender, capital-of) become roughly parallel offsets.",
        steps: ["Assign each vocabulary entry a row of a matrix E.", "Look up the row for each input token.", "Let training (next-token prediction, contrastive loss…) adjust the rows.", "Compare vectors with cosine similarity or dot products.", "Use directions and neighbourhoods for search, clustering or analogy."],
        applications: ["Input layer of transformers", "Semantic search and RAG retrieval", "Recommendation (item embeddings)", "Clustering and deduplication", "Classifier features"],
      },
      math: [
        { title: "Lookup = one-hot × matrix", formula: "x = onehot(i)ᵀ E = E[i]", note: "Implemented as indexing, not a matmul." },
        { title: "Cosine similarity", formula: "cos θ = u·v / (‖u‖‖v‖)", note: "Most embedding APIs return unit-norm vectors, so cosine = dot product." },
        { title: "Distributional hypothesis", formula: "similar contexts ⇒ similar vectors", note: "The training signal behind word2vec, GloVe and LMs alike." },
        { title: "Analogy", formula: "v_queen ≈ v_king − v_man + v_woman", note: "Holds approximately; exclude the input words when searching." },
        { title: "Tied embeddings", formula: "W_U = Eᵀ", note: "Saves |V|·d parameters; common in small models (GPT-2, Gemma)." },
      ],
      pipeline: [{ label: "token id" }, { label: "E[id]" }, { label: "+ position" }, { label: "transformer" }, { label: "h · Eᵀ → logits", accent: "green" }],
      decisionFunction: { text: "neighbours(q) = top-k_w cos(v_q, v_w)", mechanism: "Similarity search in embedding space is the core operation of semantic retrieval; attention is a soft version of the same idea." },
      assumptions: [{ name: "Meaning is reflected in co-occurrence", why: "Embeddings learn usage, not truth.", check: "Watch for antonyms close together (hot/cold share contexts)." }, { name: "Same model for query and documents", why: "Different models' spaces are not comparable.", check: "Re-embed everything when you switch embedding models." }],
      regularization: [{ name: "Static (word2vec, GloVe)", formula: "one vector per word type", note: "Cannot separate 'bank' (river) from 'bank' (money)." }, { name: "Contextual (BERT, LLM hidden states)", formula: "vector per occurrence", note: "Meaning depends on the sentence." }, { name: "Matryoshka", formula: "prefixes of the vector are valid embeddings", note: "Truncate 3072 → 256 dims with modest quality loss." }, { name: "Binary / int8 quantised", formula: "sign(v)", note: "32× smaller indexes with rescoring." }],
      hyperparameters: [{ name: "dimension d", range: "64 - 16,384", increasing: "More capacity, more memory.", strategy: "LLMs: d_model; retrieval: 384–3072." }, { name: "similarity metric", range: "cos / dot / L2", increasing: "-", strategy: "Use what the model was trained with." }, { name: "normalisation", range: "on / off", increasing: "-", strategy: "Normalise for cosine search." }],
      metrics: ["Word-similarity benchmarks (SimLex, WordSim)", "Analogy accuracy", "Retrieval benchmarks (MTEB, BEIR)", "Downstream task accuracy"],
      typicalUses: ["Semantic search", "Clustering", "Feature extraction"],
      diagnostics: ["Anisotropy: raw LM embeddings often occupy a narrow cone (all cosines high); centring or whitening helps.", "Check nearest neighbours of a few known words as a sanity test.", "Hubness: a few vectors are neighbours of everything in high dimensions."],
      advantages: ["Compact, dense, learnable", "Geometry captures similarity and relations", "Transfer across tasks"],
      limitations: [{ name: "Bias", note: "embeddings absorb stereotypes in training text", fix: "debiasing, careful evaluation." }, { name: "Static vectors ignore context", note: "polysemy", fix: "contextual embeddings." }, { name: "Opaque dimensions", note: "axes are not interpretable in trained models", fix: "probing, sparse autoencoders." }],
      pitfalls: [{ problem: "Mixing embedding models in one index", solution: "Vectors from different models live in unrelated spaces." }, { problem: "Using dot product on unnormalised vectors expecting cosine", solution: "Long vectors win regardless of direction; normalise." }],
      workedExample: {
        setup: "u = (1, 2, 0), v = (2, 1, 1).",
        steps: ["Dot product: 1·2 + 2·1 + 0·1 = 4.", "Norms: ‖u‖ = √5 ≈ 2.236, ‖v‖ = √6 ≈ 2.449.", "Cosine: 4 / (2.236 · 2.449) ≈ 0.730.", "Angle ≈ 43°: fairly similar directions."],
        result: "cos(u, v) ≈ 0.73",
      },
      quickRef: [{ name: "Lookup", formula: "E[id]" }, { name: "Cosine", formula: "u·v/‖u‖‖v‖" }, { name: "Analogy", formula: "a − b + c" }, { name: "Params", formula: "|V| × d" }],
      code: `emb = torch.nn.Embedding(50257, 768)
x = emb(torch.tensor([464, 3797, 3332]))   # (3, 768)

from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-en-v1.5")
q, d = m.encode(["refund policy", "how do I get my money back?"], normalize_embeddings=True)
print(q @ d)   # cosine similarity`,
      whyChain: [
        { q: "Why are one-hot vectors useless for similarity?", a: "They are mutually orthogonal: every pair has dot product 0 and the same distance √2, so the representation carries no information about which words are related." },
        { q: "Why does king − man + woman ≈ queen work at all?", a: "Training makes the contexts of king/queen differ in roughly the same way as man/woman (pronouns, titles). Linear models of co-occurrence turn consistent context differences into consistent vector offsets." },
        { q: "Are LLM input embeddings the same as embedding-model vectors?", a: "No. Input embeddings represent single tokens before any context. Sentence-embedding models pool contextual hidden states and are trained contrastively so whole texts with similar meaning are close." },
      ],
    },
    mount,
  });
})();
