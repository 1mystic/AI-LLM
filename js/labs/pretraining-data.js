(() => {
  const { ui, col, fmt, esc } = Lab;
  const DOCS = [
    { id: "A", text: "the cat sat on the warm mat near the kitchen door and watched the rain fall outside", q: 0.7 },
    { id: "B", text: "the cat sat on the warm mat near the kitchen door and watched the rain falling outside", q: 0.7 },
    { id: "C", text: "BUY CHEAP WATCHES NOW!!! best price best price click here click here limited offer", q: 0.05 },
    { id: "D", text: "photosynthesis converts light energy into chemical energy stored in glucose inside plant chloroplasts", q: 0.95 },
    { id: "E", text: "photosynthesis converts light energy into chemical energy that is stored in glucose in the chloroplasts of plants", q: 0.92 },
    { id: "F", text: "home | about | contact | privacy policy | terms of use | cookie settings | sitemap", q: 0.02 },
    { id: "G", text: "to compute a gradient we apply the chain rule backwards through every layer of the network", q: 0.9 },
    { id: "H", text: "the cat sat on the warm mat near the kitchen door and watched the rain fall outside", q: 0.7 },
  ];
  const FUNNEL = [
    ["raw crawl (HTML)", 100, "Common Crawl: billions of pages per snapshot"],
    ["URL / domain filter", 92, "block-lists: adult, malware, spam domains"],
    ["text extraction", 85, "strip boilerplate (trafilatura); keep main content"],
    ["language ID", 46, "fastText classifier; keep target languages"],
    ["heuristic quality filters", 30, "Gopher/C4 rules: length, symbol ratios, repeated lines, stop-words"],
    ["model-based quality", 18, "classifier trained on 'good' text (e.g. FineWeb-Edu educational score)"],
    ["deduplication (MinHash)", 9, "near-duplicate documents removed across the crawl"],
    ["PII / toxicity filters", 8.5, "mask emails and IDs; drop toxic content"],
  ];
  const shingles = (t, k) => { const w = t.toLowerCase().split(/\s+/); const s = new Set(); for (let i = 0; i + k <= w.length; i++) s.add(w.slice(i, i + k).join(" ")); return s; };
  const jacc = (a, b) => { let i = 0; for (const x of a) if (b.has(x)) i++; return i / (a.size + b.size - i); };
  function minhash(set, nh) {
    const sig = [];
    for (let h = 0; h < nh; h++) { let m = Infinity; for (const s of set) { const v = LLM.hash(h + "|" + s); if (v < m) m = v; } sig.push(m); }
    return sig;
  }
  function buildFrames(P) {
    const frames = [];
    frames.push({ phase: "funnel", major: true, title: "From raw crawl to training tokens: most of the web is thrown away", text: "Pre-training data pipelines start from web crawls and filter aggressively. The proportions below are illustrative of public pipelines (RefinedWeb, FineWeb); only a small fraction of raw HTML survives as training text.", tex: "\\text{tokens kept}\\ll\\text{tokens crawled}", st: { v: "funnel", upto: FUNNEL.length - 1 } });
    frames.push({ phase: "quality", major: true, title: "Quality filtering: heuristics, then a learned classifier", text: `Rules remove obvious junk (navigation menus, spam, repeated lines). A small classifier then scores the rest; FineWeb-Edu kept pages an LLM-annotated classifier rated as educational (1.3T of FineWeb's 15T tokens). Threshold here: ${P.qthr}.`, tex: "\\text{keep}(d)=\\mathbb 1[\\text{rules}(d)]\\cdot\\mathbb 1[\\text{clf}(d)\\ge\\tau]", st: { v: "docs", stage: "quality" } });
    const S = DOCS.map((d) => shingles(d.text, P.k));
    frames.push({ phase: "dedup", major: true, title: `Near-duplicate detection: break each document into ${P.k}-word shingles`, text: "Exact hashing misses near-copies (one word changed). Represent each document as its set of overlapping k-word shingles; similar documents share most shingles. Jaccard similarity = |A ∩ B| / |A ∪ B|.", tex: "J(A,B)=\\frac{|A\\cap B|}{|A\\cup B|}", st: { v: "shingles", S } });
    const sig = S.map((s) => minhash(s, P.nh));
    frames.push({ phase: "dedup", title: `MinHash: ${P.nh} hash functions → a short signature per document`, text: "For each hash function keep the minimum hash over a document's shingles. The probability two documents share a minimum equals their Jaccard similarity, so the fraction of matching signature slots estimates J without comparing full sets.", tex: "\\Pr\\big[\\min h(A)=\\min h(B)\\big]=J(A,B)", st: { v: "sig", S, sig } });
    frames.push({ phase: "dedup", title: `Estimated vs true similarity; flag pairs above ${P.thr}`, text: "LSH banding (not shown) buckets signatures so only likely duplicates are compared, making this feasible across billions of documents. Duplicates waste compute and increase memorisation of repeated text.", tex: "\\hat J=\\frac1H\\sum_{h=1}^H\\mathbb 1[\\text{sig}_h(A)=\\text{sig}_h(B)]", st: { v: "sim", S, sig } });
    frames.push({ phase: "mix", major: true, title: "Mixing: decide how much of each source to train on", text: "The final dataset is a weighted mix of domains (web, code, maths, books, papers, multilingual, synthetic). Up-weighting code and maths improves reasoning; mixtures are tuned with small proxy models and often change over training (annealing on the highest-quality data at the end).", tex: "p(\\text{doc})=\\sum_s w_s\\,p_s(\\text{doc}),\\quad\\sum_s w_s=1", st: { v: "mix" } });
    frames.push({ phase: "pack", title: "Tokenise and pack into fixed-length training sequences", text: `Documents are tokenised, joined with end-of-text tokens and packed into ${P.seq}-token rows so no compute is wasted on padding (attention can be masked at document boundaries).`, tex: "[d_1\\,\\langle eot\\rangle\\,d_2\\,\\langle eot\\rangle\\,d_3\\dots]\\to\\text{rows of }T", st: { v: "pack" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "data", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "filters", html: ui.range("qthr", "quality threshold τ", 0, 1, 0.05, 0.5) },
        { title: "deduplication", html: ui.range("k", "shingle size k (words)", 2, 6, 1, 3) + ui.range("nh", "MinHash functions", 16, 256, 16, 128) + ui.range("thr", "duplicate threshold", 0.5, 0.95, 0.05, 0.7) },
        { title: "mixture & packing", html: ui.range("code", "code weight", 0, 0.4, 0.02, 0.15) + ui.range("math", "maths weight", 0, 0.3, 0.02, 0.06) + ui.range("syn", "synthetic weight", 0, 0.3, 0.02, 0.05) + ui.select("seq", "sequence length", [[2048, "2,048"], [4096, "4,096"], [8192, "8,192"]], 4096) },
      ],
      phases: { funnel: { label: "pipeline", color: 0 }, quality: { label: "quality", color: 3 }, dedup: { label: "dedup", color: 1 }, mix: { label: "mixture", color: 4 }, pack: { label: "packing", color: 2 } },
      panels: [{ id: "dt", title: "public pre-training datasets", wide: true, html: `<table class="mini-table"><tr><th>dataset</th><th>year</th><th>size</th><th>notes</th></tr><tr><td>C4</td><td>2019</td><td>~156B tokens</td><td>T5's cleaned Common Crawl</td></tr><tr><td>The Pile</td><td>2020</td><td>~300B tokens</td><td>22 curated sources</td></tr><tr><td>RefinedWeb</td><td>2023</td><td>~5T tokens (600B released)</td><td>Falcon; web-only with strict filtering + dedup</td></tr><tr><td>Dolma</td><td>2024</td><td>~3T tokens</td><td>AI2 / OLMo, fully open pipeline</td></tr><tr><td>FineWeb / FineWeb-Edu</td><td>2024</td><td>15T / 1.3T tokens</td><td>Hugging Face; educational-quality classifier</td></tr><tr><td>DCLM</td><td>2024</td><td>~4T tokens (baseline)</td><td>benchmark for data curation methods</td></tr></table><div class="note">Frontier labs train on 15–40T+ tokens with undisclosed mixtures, increasingly including synthetic and RL-generated data.</div>` }],
      onFrame: render,
    });
    const P = () => ({ qthr: lab.val("qthr"), k: lab.val("k"), nh: lab.val("nh"), thr: lab.val("thr"), seq: +lab.val("seq") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, p = P(), el = lab.R("st");
      if (st.v === "funnel") {
        el.innerHTML = `<div class="sub-cap">share of raw documents remaining (illustrative)</div>` + FUNNEL.map((r, i) => `<div style="display:grid;grid-template-columns:190px 1fr 60px;gap:10px;align-items:center;margin:4px 0"><div style="font-size:12px"><b>${r[0]}</b><div class="dimtxt" style="font-size:10.5px">${r[2]}</div></div><div style="background:var(--bg-inset);border-radius:4px;height:16px;overflow:hidden"><div style="width:${r[1]}%;height:100%;background:${col(i)};opacity:.8"></div></div><div class="mono" style="font-size:12px">${r[1]}%</div></div>`).join("");
      } else if (st.v === "docs") {
        el.innerHTML = `<div class="sub-cap">documents with quality-classifier scores · threshold ${p.qthr}</div><div class="rank-list">${DOCS.map((d) => `<div class="doc-card ${d.q >= p.qthr ? "hit" : "miss"}"><div class="dc-head"><b>doc ${d.id}</b><span class="dc-score">quality ${d.q.toFixed(2)} · ${d.q >= p.qthr ? "keep" : "drop"}</span></div>${esc(d.text)}</div>`).join("")}</div>`;
      } else if (st.v === "shingles") {
        el.innerHTML = `<div class="sub-cap">${p.k}-word shingles (first 6 per doc)</div><div class="rank-list">${DOCS.map((d, i) => `<div class="doc-card"><div class="dc-head"><b>doc ${d.id}</b><span class="dc-score">${st.S[i].size} shingles</span></div><div class="chip-row">${[...st.S[i]].slice(0, 6).map((s) => `<span class="pill">${esc(s)}</span>`).join("")}</div></div>`).join("")}</div>`;
      } else if (st.v === "sig") {
        el.innerHTML = `<div class="sub-cap">first 12 of ${p.nh} MinHash values per document (mod 1000); matching slots light up for A vs B</div><table class="mini-table"><tr><th>doc</th>${Array.from({ length: 12 }, (_, i) => `<th>h${i + 1}</th>`).join("")}</tr>${DOCS.map((d, i) => `<tr><td><b>${d.id}</b></td>${st.sig[i].slice(0, 12).map((v, h) => `<td style="${i <= 1 && st.sig[0][h] === st.sig[1][h] ? "background:color-mix(in srgb, var(--series-3) 30%, transparent)" : ""}">${v % 1000}</td>`).join("")}</tr>`).join("")}</table>`;
      } else if (st.v === "sim") {
        const n = DOCS.length;
        const est = DOCS.map((_, i) => DOCS.map((__, j) => st.sig[i].filter((v, h) => v === st.sig[j][h]).length / p.nh));
        const tru = DOCS.map((_, i) => DOCS.map((__, j) => jacc(st.S[i], st.S[j])));
        el.innerHTML = `<div class="g2"><div><div class="sub-cap">true Jaccard</div><div data-r="t"></div></div><div><div class="sub-cap">MinHash estimate (${p.nh} hashes)</div><div data-r="e"></div></div></div><div class="sub-cap" style="margin-top:8px">flagged as duplicates (≥ ${p.thr})</div><div data-r="dups"></div>`;
        const ids = DOCS.map((d) => d.id);
        Lab.matrix(el.querySelector('[data-r="t"]'), { cell: 28, labelW: 20, labelH: 16, fmtv: (v) => v.toFixed(2).slice(1) }).set(tru, { rowL: ids, colL: ids, range: [0, 1] });
        Lab.matrix(el.querySelector('[data-r="e"]'), { cell: 28, labelW: 20, labelH: 16, fmtv: (v) => v.toFixed(2).slice(1) }).set(est, { rowL: ids, colL: ids, range: [0, 1] });
        const pairs = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (est[i][j] >= p.thr) pairs.push(`${ids[i]}–${ids[j]} (est ${est[i][j].toFixed(2)}, true ${tru[i][j].toFixed(2)})`);
        el.querySelector('[data-r="dups"]').innerHTML = pairs.length ? `<div class="chip-row">${pairs.map((s) => `<span class="pill bad">${s}</span>`).join("")}</div>` : `<span class="dimtxt">none at this threshold</span>`;
      } else if (st.v === "mix") {
        const rest = Math.max(0, 1 - p.code - p.math - p.syn);
        const mix = [["web text", rest * 0.82, 0], ["code", p.code, 3], ["maths", p.math, 4], ["books & papers", rest * 0.1, 5], ["multilingual web", rest * 0.08, 2], ["synthetic", p.syn, 6]];
        el.innerHTML = `<div class="sub-cap">training mixture (illustrative; set by the sliders)</div>` + LLM.stack(mix.map(([l, v, c]) => ({ label: l, value: Math.round(v * 1000) / 10, color: col(c) })), 100, { unit: "%" }) + `<div class="note" style="margin-top:10px">Public examples: Llama 3 reports roughly 50% general knowledge, 25% maths/reasoning, 17% code, 8% multilingual. OLMo and DCLM publish full recipes.</div>`;
      } else {
        const docs = [["d₁", 1400], ["d₂", 3100], ["d₃", 600], ["d₄", 5200], ["d₅", 900], ["d₆", 2600]];
        const T = p.seq; let rows = [[]], used = 0;
        for (const [n, len] of docs) { let left = len; while (left > 0) { const room = T - used; const take = Math.min(room, left); rows[rows.length - 1].push([n, take]); used += take; left -= take; if (used >= T) { rows.push([]); used = 0; } } }
        rows = rows.filter((r) => r.length);
        el.innerHTML = `<div class="sub-cap">${docs.length} documents packed into ${rows.length} rows of ${T} tokens (⟨eot⟩ separators)</div>` + rows.map((r) => `<div style="display:flex;height:22px;margin:4px 0;border:1px solid var(--border);border-radius:4px;overflow:hidden">${r.map(([n, t]) => `<div title="${n}: ${t} tokens" style="width:${(t / T) * 100}%;background:${col(docs.findIndex((d) => d[0] === n))};opacity:.75;border-right:2px solid var(--bg);font-size:10px;font-family:var(--mono);padding-left:4px;overflow:hidden">${n}</div>`).join("")}</div>`).join("");
      }
      lab.readout(`<div class="kv"><span>docs kept by quality</span><b>${DOCS.filter((d) => d.q >= p.qthr).length} / ${DOCS.length}</b><span>shingle size</span><b>${p.k}</b><span>MinHash hashes</span><b>${p.nh}</b><span>std error of Ĵ ≈ √(J(1−J)/H)</span><b>≤ ${fmt(0.5 / Math.sqrt(p.nh), 3)}</b></div>`);
    }
    lab.watch(["qthr", "k", "nh", "thr", "code", "math", "syn", "seq"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("pretraining-data", {
    traits: { stage: "training", year: "2019", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Jaccard similarity", tex: "J(A,B)=\\frac{|A\\cap B|}{|A\\cup B|}" },
      { name: "MinHash property", tex: "\\Pr[h_{\\min}(A)=h_{\\min}(B)]=J(A,B)" },
      { name: "LSH band collision", tex: "P(\\text{candidate})=1-(1-J^{r})^{b}" },
      { name: "Mixture", tex: "\\mathcal D=\\sum_s w_s\\mathcal D_s" },
    ],
    complexity: { train: "O(N\\cdot H)\\text{ signatures}", predict: "-", memory: "O(N\\cdot H)", note: "MinHash + LSH turns all-pairs comparison (O(N²)) into near-linear bucketing, which is essential at billions of documents." },
    history: [
      { year: "1997", text: "<b>Broder</b>: MinHash for near-duplicate web pages (AltaVista)." },
      { year: "2019", text: "<b>Raffel et al.</b>: C4, heuristic-cleaned Common Crawl for T5." },
      { year: "2020", text: "<b>Gao et al.</b>: The Pile; GPT-3 uses quality classifiers and fuzzy dedup." },
      { year: "2021", text: "<b>Rae et al.</b> (Gopher): MassiveText and widely copied quality heuristics; <b>Lee et al.</b>: deduplication reduces memorisation." },
      { year: "2023", text: "<b>Penedo et al.</b>: RefinedWeb shows filtered web alone can match curated corpora." },
      { year: "2024", text: "<b>FineWeb</b>/<b>FineWeb-Edu</b>, <b>Dolma</b>, <b>DCLM</b>: open pipelines and model-based quality filtering." },
    ],
    libraries: [["datatrove", "Hugging Face pipeline used for FineWeb"], ["datasketch", "MinHash, MinHashLSH(threshold=0.7, num_perm=128)"], ["NeMo Curator", "GPU-accelerated filtering and fuzzy dedup"]],
    related: [{ id: "tokenization", why: "the next stage" }, { id: "scaling-laws", why: "how many tokens you need" }, { id: "benchmarks", why: "contamination checks" }, { id: "distillation", why: "synthetic data from teachers" }],
  });

  MLApp.register({
    id: "pretraining-data",
    name: "Pre-training Data Pipeline",
    category: "Modern Architecture & Training",
    tagline: "crawl → filter → dedup → mix → pack",
    description: "Follow web text from raw crawl to training rows: the filtering funnel, heuristic and classifier quality filters, MinHash near-duplicate detection you can tune (shingle size, number of hashes, threshold), domain mixing, and sequence packing.",
    info: {
      type: "Data engineering - the pipeline that produces the trillions of tokens a base model is pre-trained on.",
      scenario: "Building or auditing any pre-training corpus; also continued pre-training and domain adaptation.",
      inputs: "Raw web crawls and curated sources (code, books, papers, maths, multilingual, synthetic).",
      output: "A deduplicated, filtered, weighted, tokenised stream of fixed-length training sequences.",
      intuition: {
        definition: "Model quality depends as much on data as on architecture. Most of the web is boilerplate, spam, duplicates or the wrong language. Pipelines strip it down to the useful core, remove near-copies so the model doesn't memorise them, then blend sources in proportions chosen to maximise downstream ability.",
        steps: ["Extract text from HTML, identify language.", "Apply heuristic filters, then a quality classifier.", "Deduplicate (exact and fuzzy/MinHash).", "Filter PII and toxicity.", "Mix sources by weight, tokenise, pack into sequences."],
        applications: ["Pre-training corpora (FineWeb, Dolma, DCLM)", "Domain-specific continued pre-training", "Decontaminating benchmarks", "Synthetic data generation pipelines"],
      },
      math: [
        { title: "Shingling", formula: "S(d) = {k consecutive words}", note: "k = 5 is common for documents." },
        { title: "MinHash", formula: "sig_h(d) = min_{s∈S(d)} h(s)", note: "H hash functions give an H-length signature." },
        { title: "Estimate", formula: "Ĵ = matches / H", note: "Standard error ≈ √(J(1−J)/H)." },
        { title: "LSH", formula: "b bands × r rows", note: "Candidate probability 1 − (1 − J^r)^b, an S-curve around the threshold." },
      ],
      pipeline: [{ label: "crawl" }, { label: "extract" }, { label: "lang ID" }, { label: "quality" }, { label: "dedup" }, { label: "mix + pack", accent: "green" }],
      decisionFunction: { text: "keep(d) = rules(d) ∧ clf(d) ≥ τ ∧ not near-duplicate", mechanism: "A cascade of cheap-to-expensive filters." },
      assumptions: [{ name: "Classifier 'quality' matches what you want", why: "Filters encode the values of whoever chose the seed data.", check: "Audit samples near the threshold; watch for dialect and topic bias." }],
      regularization: [{ name: "Exact dedup", formula: "hash of normalised text / substrings", note: "Suffix-array dedup removes repeated spans." }, { name: "Semantic dedup", formula: "embedding clustering", note: "Removes paraphrases (SemDeDup)." }, { name: "Annealing", formula: "up-weight best data at end of training", note: "Common in recent recipes." }],
      hyperparameters: [{ name: "quality threshold", range: "-", increasing: "Cleaner but smaller dataset.", strategy: "Tune with small proxy models." }, { name: "dedup threshold", range: "0.7 - 0.85 Jaccard", increasing: "Fewer removals.", strategy: "≈ 0.8 typical." }, { name: "mixture weights", range: "-", increasing: "-", strategy: "Proxy-model search (e.g. DoReMi, RegMix)." }],
      metrics: ["Downstream evals of small models trained on each variant", "Duplicate rate", "Tokens retained per stage"],
      typicalUses: ["Pre-training data curation"],
      diagnostics: ["Model regurgitates boilerplate → dedup and boilerplate filters too weak.", "Benchmark scores suspiciously high → check test-set contamination (n-gram overlap)."],
      advantages: ["Large quality gains per token", "Less memorisation and fewer privacy risks", "Reproducible with open tools"],
      limitations: [{ name: "Filter bias", note: "may remove minority dialects or topics", fix: "audit and balance." }, { name: "Data wall", note: "finite high-quality text", fix: "synthetic data, multi-epoch, other modalities." }],
      pitfalls: [{ problem: "Deduplicating within shards only", solution: "Duplicates span snapshots; dedup globally or across snapshots carefully." }, { problem: "Leaking benchmark data", solution: "Decontaminate against evaluation sets." }],
      workedExample: {
        setup: "Docs A and B differ by one word (fall vs falling); k = 3.",
        steps: ["Each 17-word doc has 15 three-word shingles.", "Only the 2 shingles touching the changed word differ, so 13 are shared.", "J = 13 / (15 + 15 − 13) = 13/17 ≈ 0.76.", "With 128 hashes the estimate is typically within ±0.04; at threshold 0.7 the pair is flagged and one copy dropped."],
        result: "J ≈ 0.76 → duplicate at τ = 0.7",
      },
      quickRef: [{ name: "Jaccard", formula: "|A∩B|/|A∪B|" }, { name: "MinHash", formula: "P[match] = J" }, { name: "Pack", formula: "docs ⟨eot⟩ → rows of T" }],
      code: `from datasketch import MinHash, MinHashLSH
def mh(text, k=5, num_perm=128):
    m = MinHash(num_perm=num_perm)
    w = text.split()
    for i in range(len(w) - k + 1): m.update(" ".join(w[i:i+k]).encode())
    return m
lsh = MinHashLSH(threshold=0.8, num_perm=128)
for i, doc in enumerate(docs):
    sig = mh(doc)
    if not lsh.query(sig): lsh.insert(str(i), sig)   # keep first copy only`,
      whyChain: [
        { q: "Why does deduplication improve models?", a: "Repeated text gets many gradient updates, encouraging memorisation and wasting compute; removing duplicates improves perplexity per token and reduces verbatim regurgitation." },
        { q: "Why use a classifier for quality?", a: "Rules catch obvious junk; a classifier trained on examples of desirable text (e.g. textbooks, Wikipedia-like pages) captures subtler quality signals cheaply at web scale." },
      ],
    },
    mount,
  });
})();
