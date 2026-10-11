(() => {
  const { ui, col, fmt, esc } = Lab;
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  function makePoints(n, seed) {
    const R = LLM.rng(seed), cs = Array.from({ length: 7 }, () => [R.next() * 2.8 - 1.4, R.next() * 1.7 - 0.85]);
    return Array.from({ length: n }, (_, i) => { if (R.next() < 0.2) return [R.next() * 3 - 1.5, R.next() * 1.8 - 0.9]; const c = cs[i % cs.length]; return [c[0] + R.randn() * 0.17, c[1] + R.randn() * 0.13]; });
  }
  // ---------------------------------------------------------------- HNSW
  function buildHNSW(X, M, efC, seed) {
    const R = LLM.rng(seed), mL = 1 / Math.log(M);
    const level = X.map(() => Math.floor(-Math.log(Math.max(1e-9, R.next())) * mL));
    const G = X.map((_, i) => Array.from({ length: level[i] + 1 }, () => []));
    let entry = 0, top = level[0];
    const searchLayer = (q, eps, ef, L, log) => {
      const vis = new Set(eps); let cand = eps.map((e) => [d2(q, X[e]), e]), res = cand.slice();
      while (cand.length) {
        cand.sort((a, b) => a[0] - b[0]); const [dc, c] = cand.shift();
        res.sort((a, b) => a[0] - b[0]); if (dc > res[res.length - 1][0] && res.length >= ef) break;
        for (const nb of G[c][L] || []) {
          if (vis.has(nb)) continue; vis.add(nb);
          const dn = d2(q, X[nb]); if (log) log.push({ from: c, to: nb, L });
          if (res.length < ef || dn < res[res.length - 1][0]) { cand.push([dn, nb]); res.push([dn, nb]); res.sort((a, b) => a[0] - b[0]); if (res.length > ef) res.pop(); }
        }
      }
      return { res: res.sort((a, b) => a[0] - b[0]), visited: vis };
    };
    for (let i = 1; i < X.length; i++) {
      let ep = [entry];
      for (let L = top; L > level[i]; L--) ep = [searchLayer(X[i], ep, 1, L).res[0][1]];
      for (let L = Math.min(top, level[i]); L >= 0; L--) {
        const { res } = searchLayer(X[i], ep, efC, L);
        const mmax = L === 0 ? 2 * M : M;
        const nbrs = res.slice(0, M).map((r) => r[1]);
        G[i][L] = nbrs.slice();
        for (const nb of nbrs) { G[nb][L].push(i); if (G[nb][L].length > mmax) G[nb][L] = G[nb][L].sort((a, b) => d2(X[nb], X[a]) - d2(X[nb], X[b])).slice(0, mmax); }
        ep = res.map((r) => r[1]);
      }
      if (level[i] > top) { top = level[i]; entry = i; }
    }
    function search(q, ef, k) {
      const trace = []; let ep = [entry]; let comps = 1;
      for (let L = top; L >= 1; L--) {
        const log = []; const r = searchLayer(q, ep, 1, L, log); comps += r.visited.size - 1;
        trace.push({ L, log, best: r.res[0][1], visited: [...r.visited] }); ep = [r.res[0][1]];
      }
      const log = []; const r = searchLayer(q, ep, Math.max(ef, k), 0, log); comps += r.visited.size - 1;
      trace.push({ L: 0, log, best: r.res[0][1], visited: [...r.visited] });
      return { ids: r.res.slice(0, k).map((x) => x[1]), trace, comps };
    }
    return { G, level, top, entry, search };
  }
  // ---------------------------------------------------------------- IVF
  function buildIVF(X, nlist, seed) {
    const R = LLM.rng(seed);
    let C = Array.from({ length: nlist }, () => X[Math.floor(R.next() * X.length)].slice());
    let asg = [];
    for (let it = 0; it < 12; it++) {
      asg = X.map((x) => { let b = 0, bd = Infinity; C.forEach((c, j) => { const d = d2(x, c); if (d < bd) { bd = d; b = j; } }); return b; });
      C = C.map((c, j) => { const m = X.filter((_, i) => asg[i] === j); return m.length ? [m.reduce((s, p) => s + p[0], 0) / m.length, m.reduce((s, p) => s + p[1], 0) / m.length] : c; });
    }
    function search(q, nprobe, k) {
      const order = C.map((c, j) => [d2(q, c), j]).sort((a, b) => a[0] - b[0]).slice(0, nprobe).map((x) => x[1]);
      const cand = X.map((x, i) => i).filter((i) => order.includes(asg[i]));
      const ids = cand.map((i) => [d2(q, X[i]), i]).sort((a, b) => a[0] - b[0]).slice(0, k).map((x) => x[1]);
      return { ids, probe: order, cand, comps: nlist + cand.length };
    }
    return { C, asg, search };
  }
  const exact = (X, q, k) => X.map((x, i) => [d2(q, x), i]).sort((a, b) => a[0] - b[0]).slice(0, k).map((x) => x[1]);
  const recall = (a, b) => a.filter((i) => b.includes(i)).length / b.length;

  function buildFrames(P, S) {
    const frames = [], k = P.k, ex = exact(S.X, S.q, k);
    frames.push({ phase: "flat", major: true, title: `${S.X.length} vectors and a query. Exact (flat) search: ${S.X.length} distance computations`, text: "Brute force compares the query with every vector. It is exact and, with SIMD/GPU, fine up to around a million vectors; beyond that, latency and cost push us to approximate nearest-neighbour (ANN) indexes that look at a tiny fraction of the data.", tex: "\\text{top-}k=\\arg\\min_{i}^{(k)}\\lVert q-x_i\\rVert^2\\quad O(Nd)", st: { show: "flat", ex } });
    if (P.index === "hnsw") {
      const H = S.H, r = H.search(S.q, P.ef, k), rec = recall(r.ids, ex);
      frames.push({ phase: "build", major: true, title: `HNSW graph: ${H.top + 1} layers, M = ${P.M}`, text: `Every vector is a node linked to about M near neighbours. Each node also gets a random maximum layer (exponentially rarer higher up): the top layers are sparse “express lanes” with long links, layer 0 holds everyone. Layer sizes: ${Array.from({ length: H.top + 1 }, (_, L) => H.level.filter((l) => l >= L).length).join(" → ")}.`, tex: "\\ell_{\\max}(i)=\\lfloor-\\ln U\\cdot m_L\\rfloor,\\ m_L=1/\\ln M", st: { show: "graph", L: H.top } });
      r.trace.forEach((t, j) => frames.push({ phase: "search", major: j === 0, title: t.L > 0 ? `Layer ${t.L}: greedy hop toward the query (${t.visited.length} nodes touched)` : `Layer 0: beam search with ef = ${P.ef} (${t.visited.length} nodes touched)`, text: t.L > 0 ? "Start from the entry point; repeatedly move to whichever neighbour is closer to the query; stop at a local minimum and drop one layer, starting from there." : `Keep the ${Math.max(P.ef, k)} best candidates found so far and keep expanding the closest unexpanded one. Larger ef explores more and finds the true neighbours more often.`, tex: t.L > 0 ? "c\\leftarrow\\arg\\min_{n\\in N_\\ell(c)\\cup\\{c\\}}\\lVert q-x_n\\rVert" : "|W|\\le ef", st: { show: "trace", upto: j, L: t.L, r } }));
      frames.push({ phase: "result", major: true, title: `Result: recall@${k} = ${(rec * 100).toFixed(0)}% with ${r.comps} distance computations (${((r.comps / S.X.length) * 100).toFixed(0)}% of flat)`, text: "HNSW trades a little recall for big speedups, tunable at query time through ef. It is the default index in most vector databases. The cost is memory for the graph (≈ 2M links per vector) and slower inserts.", tex: `\\text{recall@}k=\\frac{|\\text{ANN}\\cap\\text{exact}|}{k}`, st: { show: "result", r, ex } });
    } else {
      const I = S.I, r = I.search(S.q, P.nprobe, k), rec = recall(r.ids, ex);
      frames.push({ phase: "build", major: true, title: `IVF: k-means into ${P.nlist} cells`, text: "Cluster the vectors (the coarse quantiser). Each vector goes into the inverted list of its nearest centroid.", tex: "c(x)=\\arg\\min_j\\lVert x-\\mu_j\\rVert", st: { show: "ivf" } });
      frames.push({ phase: "search", major: true, title: `Probe the ${P.nprobe} nearest cell${P.nprobe > 1 ? "s" : ""}`, text: "Compare the query with every centroid, then scan only the vectors in the closest nprobe cells. True neighbours just across a cell boundary are missed unless nprobe is large enough.", tex: "\\text{cost}\\approx n_{\\text{list}}+\\frac{n_{\\text{probe}}}{n_{\\text{list}}}N", st: { show: "ivf", r, scan: true } });
      frames.push({ phase: "result", major: true, title: `Result: recall@${k} = ${(rec * 100).toFixed(0)}% with ${r.comps} distance computations (${((r.comps / S.X.length) * 100).toFixed(0)}% of flat)`, text: "IVF is compact and pairs naturally with product quantisation (IVF-PQ) for billion-scale, memory-tight search; HNSW usually wins on recall per millisecond in RAM.", tex: "", st: { show: "result", r, ex } });
    }
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "vs", fps: 0.8,
      plane: { w: 640, h: 400, xd: [-1.6, 1.6], yd: [-1, 1], ticks: false },
      legend: ui.legend([["var(--series-1)", "vectors"], ["var(--series-4)", "query"], ["var(--series-3)", "found"], ["var(--series-2)", "missed (exact top-k)"]]),
      tools: ui.btn("newq", "new query", true),
      side: [
        { title: "data", html: ui.range("n", "vectors N", 100, 800, 50, 400) + ui.range("k", "k (neighbours)", 1, 20, 1, 10) },
        { title: "index", html: ui.select("index", "index type", [["hnsw", "HNSW (graph)"], ["ivf", "IVF (clusters)"]], "hnsw") + ui.range("M", "HNSW M (links)", 2, 16, 1, 6) + ui.range("ef", "HNSW ef (search beam)", 1, 64, 1, 12) + ui.range("nlist", "IVF lists", 4, 40, 1, 16) + ui.range("nprobe", "IVF nprobe", 1, 10, 1, 2) },
      ],
      phases: { flat: { label: "exact", color: 6 }, build: { label: "index", color: 0 }, search: { label: "search", color: 4 }, result: { label: "result", color: 3 } },
      panels: [{ id: "sweep", title: "recall vs work (30 random queries)", sub: "average recall@k and distance computations", html: `<div data-r="sweep"></div>`, wide: true }],
      onFrame: render,
    });
    const pl = lab.plane;
    let S = null, qseed = 3;
    const P = () => ({ n: lab.val("n"), k: lab.val("k"), index: lab.val("index"), M: lab.val("M"), ef: lab.val("ef"), nlist: lab.val("nlist"), nprobe: lab.val("nprobe") });
    function rebuild(at = "start", rebuildIndex = true) {
      const p = P();
      if (rebuildIndex || !S) { const X = makePoints(p.n, 21); S = { X, H: buildHNSW(X, p.M, 32, 5), I: buildIVF(X, p.nlist, 8) }; }
      const R = LLM.rng(qseed); S.q = [R.next() * 2.6 - 1.3, R.next() * 1.6 - 0.8];
      lab.load(buildFrames(p, S), { at, play: at === "start" }); sweep();
    }
    function sweep() {
      const p = P(), R = LLM.rng(99), qs = Array.from({ length: 30 }, () => [R.next() * 2.8 - 1.4, R.next() * 1.7 - 0.85]);
      const rows = p.index === "hnsw" ? [1, 2, 4, 8, 16, 32, 64].map((ef) => { let rc = 0, cm = 0; for (const q of qs) { const r = S.H.search(q, ef, p.k); rc += recall(r.ids, exact(S.X, q, p.k)); cm += r.comps; } return { l: `ef = ${ef}`, rec: rc / qs.length, comps: cm / qs.length, on: ef === p.ef }; }) : [1, 2, 3, 4, 6, 8, 10].map((np) => { let rc = 0, cm = 0; for (const q of qs) { const r = S.I.search(q, np, p.k); rc += recall(r.ids, exact(S.X, q, p.k)); cm += r.comps; } return { l: `nprobe = ${np}`, rec: rc / qs.length, comps: cm / qs.length, on: np === p.nprobe }; });
      lab.R("sweep").innerHTML = `<div class="g2"><div><div class="sub-cap">recall@${p.k}</div>${LLM.pbars(rows.map((r) => ({ l: r.l, v: r.rec, color: col(2), on: r.on })), { max: 1, w: 150 })}</div><div><div class="sub-cap">distance computations (flat = ${p.n})</div>${LLM.pbars(rows.map((r) => ({ l: r.l, v: r.comps, text: fmt(r.comps, 0), color: col(1), on: r.on })), { max: p.n, pct: false, w: 150 })}</div></div>`;
    }
    const dot = (p, fill, r = 2.6, op = 0.8, layer = "pts") => pl.layers[layer].append("circle").attr("cx", pl.x(p[0])).attr("cy", pl.y(p[1])).attr("r", r).attr("fill", fill).attr("opacity", op);
    const line = (a, b, stroke, w = 0.7, op = 0.5, layer = "links") => pl.layers[layer].append("line").attr("x1", pl.x(a[0])).attr("y1", pl.y(a[1])).attr("x2", pl.x(b[0])).attr("y2", pl.y(b[1])).attr("stroke", stroke).attr("stroke-width", w).attr("stroke-opacity", op);
    function render(f) {
      const st = f.st, p = P(), X = S.X;
      for (const k of ["bg", "under", "mid", "links", "pts", "top"]) pl.layers[k].selectAll("*").remove();
      const H = S.H;
      if (st.show === "graph") {
        for (let L = 0; L <= H.top; L++) X.forEach((x, i) => { if (H.level[i] >= L) for (const nb of H.G[i][L] || []) if (nb > i) line(x, X[nb], L === 0 ? "var(--text-faint)" : col(L % 6), L === 0 ? 0.5 : 1.4, L === 0 ? 0.25 : 0.85); });
        X.forEach((x, i) => dot(x, H.level[i] > 0 ? col(H.level[i] % 6) : "var(--series-1)", 2.2 + H.level[i] * 1.6, 0.85));
      } else if (st.show === "ivf") {
        const I = S.I;
        X.forEach((x, i) => dot(x, col(I.asg[i] % 6), 2.4, st.scan && !st.r.probe.includes(I.asg[i]) ? 0.15 : 0.85));
        I.C.forEach((c, j) => { pl.layers.top.append("rect").attr("x", pl.x(c[0]) - 4).attr("y", pl.y(c[1]) - 4).attr("width", 8).attr("height", 8).attr("fill", "var(--text)").attr("opacity", st.scan && !st.r.probe.includes(j) ? 0.3 : 1); });
        if (st.scan) st.r.probe.forEach((j) => line(S.q, I.C[j], "var(--series-4)", 1.5, 0.9, "top"));
      } else {
        X.forEach((x) => dot(x, "var(--series-1)", 2.3, st.show === "flat" ? 0.75 : 0.35));
      }
      if (st.show === "flat") st.ex.forEach((i) => { dot(X[i], "var(--series-3)", 4, 1, "top"); line(S.q, X[i], "var(--series-3)", 1, 0.6, "links"); });
      if (st.show === "trace") {
        const tr = st.r.trace;
        for (let j = 0; j <= st.upto; j++) {
          const t = tr[j], cur = j === st.upto;
          if (cur) X.forEach((x, i) => { if (H.level[i] >= t.L) for (const nb of H.G[i][t.L] || []) if (nb > i) line(x, X[nb], "var(--text-faint)", 0.5, t.L ? 0.5 : 0.18, "under"); });
          t.log.forEach((e) => line(X[e.from], X[e.to], cur ? col(t.L % 6 || 4) : "var(--text-faint)", cur ? 1.3 : 0.8, cur ? 0.9 : 0.4));
          if (cur) t.visited.forEach((v) => dot(X[v], col(t.L % 6 || 4), 3.2, 0.9, "top"));
          dot(X[t.best], "var(--text)", 4.5, 1, "top");
        }
      }
      if (st.show === "result") {
        const found = new Set(st.r.ids);
        st.ex.forEach((i) => { if (!found.has(i)) { dot(X[i], "none", 6, 1, "top").attr("stroke", "var(--series-2)").attr("stroke-width", 2); } });
        st.r.ids.forEach((i) => dot(X[i], "var(--series-3)", 4, 1, "top"));
      }
      pl.layers.top.append("path").attr("d", d3.symbol(d3.symbolStar, 120)()).attr("transform", `translate(${pl.x(S.q[0])},${pl.y(S.q[1])})`).attr("fill", "var(--series-4)").attr("stroke", "var(--bg)");
      const comps = st.r ? st.r.comps : st.show === "flat" ? X.length : 0;
      lab.readout(`<div class="kv"><span>vectors</span><b>${X.length}</b><span>index</span><b>${p.index.toUpperCase()}</b>${st.r ? `<span>distance computations</span><b>${comps}</b><span>recall@${p.k}</span><b>${st.show === "result" ? (recall(st.r.ids, st.ex) * 100).toFixed(0) + "%" : "…"}</b>` : ""}${p.index === "hnsw" ? `<span>graph links</span><b>${H.G.reduce((s, g) => s + g.reduce((a, l) => a + l.length, 0), 0)}</b>` : ""}</div>`);
    }
    lab.watch(["n", "M", "nlist"], () => rebuild("end", true));
    lab.watch(["k", "index", "ef", "nprobe"], () => rebuild("end", false));
    lab.q('[data-b="newq"]').onclick = () => { qseed++; rebuild("start", false); };
    rebuild();
    return lab.destroy;
  }

  LLM.extras("vector-search", {
    traits: { stage: "application", year: "2016", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "k-NN", tex: "\\mathcal N_k(q)=\\arg\\min_{S,|S|=k}\\sum_{i\\in S}\\lVert q-x_i\\rVert" },
      { name: "HNSW level", tex: "\\ell=\\lfloor-\\ln(U)\\,m_L\\rfloor,\\ m_L=1/\\ln M" },
      { name: "IVF cost", tex: "n_{\\text{list}}+\\tfrac{n_{\\text{probe}}}{n_{\\text{list}}}N\\ \\text{distances}" },
      { name: "Product quantisation", tex: "x\\approx[\\,c^{(1)}_{j_1},\\dots,c^{(m)}_{j_m}],\\ \\text{code}=m\\log_2 256\\ \\text{bits}" },
    ],
    complexity: { train: "HNSW build O(N\\log N);\\ IVF k-means O(N\\,n_{list}\\,\\text{iters})", predict: "HNSW ≈ O(\\log N);\\ IVF O(n_{list}+N\\,n_{probe}/n_{list})", memory: "N d\\ \\text{floats} + \\text{graph }(\\approx 2MN\\text{ ids})", note: "Quantisation (SQ8, PQ, binary) shrinks vectors 4-32×, usually with full-precision re-scoring of the top candidates." },
    history: [
      { year: "1975", text: "<b>Bentley</b>: k-d trees (great in 2-D, degrade in high dimensions)." },
      { year: "1998", text: "<b>Indyk & Motwani</b>: locality-sensitive hashing." },
      { year: "2011", text: "<b>Jégou et al.</b>: product quantisation (IVF-PQ)." },
      { year: "2016", text: "<b>Malkov & Yashunin</b>: HNSW (published 2018 in TPAMI)." },
      { year: "2017-19", text: "<b>FAISS</b> (Meta), <b>Annoy</b>, <b>ScaNN</b> (Google, 2020); <b>DiskANN</b> (Microsoft, 2019) for SSD-resident billion-scale indexes." },
      { year: "2021-26", text: "Vector databases (Pinecone, Weaviate, Qdrant, Milvus, pgvector, Elasticsearch/OpenSearch kNN) make ANN a commodity; binary and Matryoshka embeddings cut memory." },
    ],
    libraries: [["FAISS", "faiss.IndexHNSWFlat(d, 32); index.hnsw.efSearch = 64"], ["FAISS", "faiss.IndexIVFPQ(quantizer, d, nlist, m, 8); index.nprobe = 8"], ["hnswlib", "p = hnswlib.Index('cosine', d); p.init_index(N, M=16, ef_construction=200)"], ["pgvector", "CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops);"]],
    related: [{ id: "hybrid-search", why: "dense retrieval uses this index" }, { id: "embeddings", why: "what is being indexed" }, { id: "quantization", why: "same ideas for model weights" }, { id: "rag-pipeline", why: "retrieval stage" }, { id: "rag-evals", why: "recall@k" }],
  });

  MLApp.register({
    id: "vector-search",
    name: "Vector Search: HNSW & IVF",
    category: "Retrieval-Augmented Generation",
    tagline: "approximate nearest neighbours, visualised",
    description: "Build a real HNSW graph and an IVF index over hundreds of 2-D vectors, then watch a query hop down HNSW's layers or probe IVF cells. Sweep ef or nprobe to see the recall-versus-work trade-off against exact search.",
    info: {
      type: "Data structure / algorithm - approximate nearest-neighbour (ANN) indexes for embedding vectors.",
      scenario: "Semantic search and RAG over thousands to billions of embeddings, recommendation, deduplication.",
      inputs: "N vectors of dimension d; a query vector; k.",
      output: "The (approximately) k nearest vectors.",
      intuition: {
        definition: "Finding the closest of a billion vectors by checking each is too slow. HNSW builds a ‘small world’ network of neighbours with express lanes on top: zoom across the map on the sparse layers, then walk locally on the dense one. IVF groups vectors into neighbourhoods and only searches the few neighbourhoods nearest the query.",
        steps: ["HNSW: insert points one by one, linking each to ~M nearest neighbours on each of its layers.", "Search: greedy hops from the top-layer entry point, down to layer 0.", "Beam search on layer 0 with ef candidates.", "IVF: k-means centroids; scan only the nprobe closest lists."],
        applications: ["RAG retrieval", "Image / product similarity", "Recommendation candidates", "Near-duplicate detection"],
      },
      math: [
        { title: "HNSW query", formula: "≈ O(log N) hops", note: "Empirically; worst case is worse." },
        { title: "IVF query", formula: "n_list + N·n_probe/n_list", note: "Balance with n_list ≈ √N." },
        { title: "Recall@k", formula: "|ANN ∩ exact| / k", note: "The standard quality measure." },
      ],
      pipeline: [{ label: "embed" }, { label: "build index" }, { label: "query embed" }, { label: "ANN search" }, { label: "top-k (+ rescoring)", accent: "green" }],
      assumptions: [{ name: "Distance reflects relevance", why: "ANN finds nearest vectors, not best answers.", check: "Measure end-to-end retrieval quality, not just recall vs flat." }],
      hyperparameters: [{ name: "M", range: "8 - 64", increasing: "Better recall, more memory, slower build.", strategy: "16-32." }, { name: "efSearch", range: "16 - 512", increasing: "Higher recall, higher latency.", strategy: "Set for target recall (e.g. 0.95)." }, { name: "nlist / nprobe", range: "√N / 1-10%", increasing: "nprobe ↑: recall and latency up.", strategy: "Tune on held-out queries." }],
      metrics: ["Recall@k vs exact", "Queries per second / p99 latency", "Memory per vector", "Build time"],
      typicalUses: ["Vector databases", "Embedding search"],
      diagnostics: ["Recall too low → raise ef / nprobe or M.", "Memory too high → PQ / SQ8 / binary quantisation with rescoring.", "Filtered search slow → use filter-aware indexes (ACORN-style) or pre-partitioning."],
      advantages: ["Orders-of-magnitude speedups", "Tunable recall at query time", "Mature libraries and databases"],
      limitations: [{ name: "Approximate", note: "", fix: "rescoring, higher ef" }, { name: "HNSW memory and slow deletes", note: "", fix: "IVF-PQ, DiskANN, periodic rebuilds" }, { name: "Metadata filters hurt recall", note: "", fix: "filtered HNSW, hybrid pre/post-filtering" }],
      pitfalls: [{ problem: "Mixing cosine and L2 without normalising", solution: "Normalise vectors; then L2 and cosine rank identically." }, { problem: "Benchmarking only on random queries", solution: "Use real query logs; distribution shift changes recall." }],
      workedExample: {
        setup: "N = 1,000,000 vectors, IVF with n_list = 1,000, n_probe = 10.",
        steps: ["Centroid comparisons: 1,000.", "Vectors scanned: 10/1000 × 1M ≈ 10,000.", "Total ≈ 11,000 distances vs 1,000,000 for flat: ~90× less work."],
        result: "≈ 1% of the work, recall typically 0.9+",
      },
      quickRef: [{ name: "HNSW", formula: "M, efConstruction, efSearch" }, { name: "IVF", formula: "nlist, nprobe" }, { name: "Compress", formula: "PQ / SQ8 / binary + rescore" }],
      code: `import faiss, numpy as np
d = X.shape[1]; faiss.normalize_L2(X)
index = faiss.IndexHNSWFlat(d, 32)          # M = 32
index.hnsw.efConstruction = 200
index.add(X)
index.hnsw.efSearch = 64
D, I = index.search(q[None, :], 10)          # top-10 ids`,
      whyChain: [
        { q: "Why do tree structures (k-d trees) fail for embeddings?", a: "In hundreds of dimensions, distances concentrate and almost every cell must be checked: the curse of dimensionality. Graphs and quantisation degrade far more gracefully." },
        { q: "Why does HNSW need multiple layers?", a: "A single neighbour graph forces many short hops across the space. Sparse upper layers with long links get near the target in a few hops, like taking a highway before local streets." },
      ],
    },
    mount,
  });
})();
