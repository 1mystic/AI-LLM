(() => {
  const { ui, col, fmt, esc } = Lab;
  const N = 24;
  const PATTERNS = {
    full: { name: "full causal", cost: (n) => n * n / 2, f: (i, j) => j <= i },
    window: { name: "sliding window", cost: (n, w) => n * Math.min(w, n), f: (i, j, w) => j <= i && i - j < w },
    sink: { name: "sinks + window (StreamingLLM)", cost: (n, w) => n * (Math.min(w, n) + 4), f: (i, j, w) => j <= i && (i - j < w || j < 2) },
    dilated: { name: "dilated / strided", cost: (n, w) => n * (w + n / w), f: (i, j, w) => j <= i && (i - j < w / 2 || (i - j) % w === 0) },
    longformer: { name: "local + global tokens", cost: (n, w) => n * (w + 4), f: (i, j, w) => j <= i && (i - j < w / 2 || j % 8 === 0 || i % 8 === 0) },
    block: { name: "block-sparse", cost: (n, w) => n * w * 1.5, f: (i, j, w) => j <= i && (Math.floor(i / w) === Math.floor(j / w) || (Math.floor(j / w) + Math.floor(i / w)) % 3 === 0) },
    dsa: { name: "learned top-k (DSA)", cost: (n, w) => n * 2 * w + n * n * 0.02, f: (i, j, w, sel) => j <= i && sel[i].has(j) },
  };
  function dsaSelect(w, seed) {
    // A cheap 'indexer' scores every earlier token; keep the top-k.
    const R = LLM.rng(seed);
    const imp = Array.from({ length: N }, (_, j) => (j === 0 ? 3 : 0) + (j % 7 === 3 ? 2 : 0) + R.next());
    return Array.from({ length: N }, (_, i) => { const c = Array.from({ length: i + 1 }, (_, j) => ({ j, s: imp[j] + (i - j < 3 ? 2.5 : 0) })).sort((a, b) => b.s - a.s).slice(0, w); return new Set(c.map((x) => x.j)); });
  }
  function buildFrames(P) {
    const frames = [];
    const order = ["full", "window", "sink", "dilated", "longformer", "block", "dsa"];
    const notes = {
      full: ["Full causal attention: every token attends to every earlier token", "N(N+1)/2 scores per head per layer. Double the context and cost quadruples. Long context needs either a smarter kernel (FlashAttention: same math, less memory traffic) or a sparser pattern (this lab).", "O(N^2)"],
      window: [`Sliding-window attention (window ${P.w})`, "Each token sees only the last w tokens. Cost and KV cache become O(N·w). Information still travels further through depth: after L layers the receptive field is L·w (Longformer, Mistral 7B, Gemma's local layers, gpt-oss's alternating banded layers).", "O(N\\,w)"],
      sink: ["Attention sinks + window", "StreamingLLM (Xiao et al., 2023): models dump attention on the first tokens; keep those few 'sink' tokens plus a recent window and you can stream indefinitely with a fixed cache.", "O(N\\,(w+s))"],
      dilated: ["Dilated / strided attention", "Sparse Transformer (Child et al., 2019): a local band plus every w-th token, so two hops connect any pair. Cost ≈ O(N√N) with w = √N.", "O(N\\sqrt N)"],
      longformer: ["Local + global tokens", "Longformer / BigBird: a local window, plus a few global tokens that attend everywhere and are attended by everyone (like [CLS] or summary tokens).", "O(N\\,(w+g))"],
      block: ["Block-sparse attention", "Split the sequence into blocks and compute attention only for selected block pairs, which maps neatly onto GPU tiles.", "O(N\\,b)"],
      dsa: [`Learned sparse attention: keep the top-${P.w} keys per query`, "DeepSeek Sparse Attention (V3.2, 2025): a lightweight 'lightning indexer' scores all previous tokens cheaply, and full attention runs only on the top-k selected per query. Selection is content-dependent, unlike fixed patterns. DeepSeek V4 (2026) goes further with compressed sparse + heavily compressed attention.", "O(N\\,k)+\\text{cheap }O(N^2)\\text{ indexer}"],
    };
    order.forEach((k, i) => frames.push({ phase: k === "full" ? "dense" : "sparse", major: i === 0 || k === "dsa", title: notes[k][0], text: notes[k][1], tex: `\\text{cost}\\propto ${notes[k][2]}`, st: { v: "mask", k } }));
    frames.push({ phase: "linear", major: true, title: "Linear attention: replace softmax with a feature map and reorder the product", text: "If similarity is φ(q)·φ(k) instead of exp(q·k), then (φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV). The d×d matrix φ(K)ᵀV can be built incrementally, so the model becomes an RNN with a fixed-size state: O(N) time, O(1) memory per step.", tex: "S_t=S_{t-1}+\\phi(k_t)v_t^\\top,\\quad o_t=\\frac{\\phi(q_t)^\\top S_t}{\\phi(q_t)^\\top z_t}", st: { v: "linear", t: 0 } });
    for (let t = 1; t <= 4; t++) frames.push({ phase: "linear", title: `Recurrent view, step ${t}: fold token ${t}'s key-value outer product into the state`, text: t < 3 ? "The state is a fixed d×d matrix no matter how long the sequence gets: perfect for streaming, but everything must be compressed into it." : "Plain linear attention forgets nothing and blurs everything. Modern variants add gates and the delta rule (Mamba-2, Gated DeltaNet) so the state can decay and overwrite.", tex: t < 3 ? "S_t=S_{t-1}+k_tv_t^\\top" : "S_t=\\alpha_t\\,S_{t-1}\\big(I-\\beta_tk_tk_t^\\top\\big)+\\beta_tv_tk_t^\\top\\quad\\text{(Gated DeltaNet)}", st: { v: "linear", t } });
    frames.push({ phase: "hybrid", major: true, title: "Hybrids: mostly linear layers, a few full-attention layers", text: "Linear layers are cheap but recall exact details poorly; full attention recalls but costs O(N²). 2025–26 models interleave them: Qwen3-Next and Qwen3.5 use 3 Gated DeltaNet layers per gated-attention layer; others mix Mamba with attention (Jamba, Nemotron-H) or sliding-window with global layers (Gemma, gpt-oss).", tex: "[\\,3\\times\\text{GatedDeltaNet}\\to 1\\times\\text{Attention}\\,]\\times 15\\ \\ (\\text{Qwen3.5})", st: { v: "hybrid" } });
    frames.push({ phase: "cost", major: true, title: "Cost vs context length", text: `At ${LLM.fmtNum(P.n)} tokens: full ${LLM.fmtNum(PATTERNS.full.cost(P.n))} score computations per head, window ${LLM.fmtNum(PATTERNS.window.cost(P.n, P.realW))}, linear ${LLM.fmtNum(P.n * 128)} (state updates of size d). Choose by what the task needs: exact long-range recall favours some full attention.`, tex: "N^2\\ \\text{vs}\\ Nw\\ \\text{vs}\\ Nd", st: { v: "cost" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "effattn", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage"><div class="g2" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr)"><div data-r="left"></div><div data-r="right"></div></div></div>`,
      legend: ui.legend([["var(--series-1)", "computed score"], ["var(--bg-inset)", "skipped"], ["var(--series-4)", "global / sink / selected"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "pattern", html: ui.range("w", "window / block / top-k (in this 24-token view)", 2, 12, 1, 6) + ui.range("seed", "indexer seed (DSA)", 1, 20, 1, 3) },
        { title: "cost model", html: ui.select("n", "context length", [[8192, "8k"], [32768, "32k"], [131072, "128k"], [1048576, "1M"]], 131072) + ui.select("realW", "real window size", [[1024, "1,024"], [4096, "4,096"], [8192, "8,192"]], 4096) },
      ],
      phases: { dense: { label: "dense", color: 1 }, sparse: { label: "sparse patterns", color: 0 }, linear: { label: "linear / recurrent", color: 2 }, hybrid: { label: "hybrid stacks", color: 4 }, cost: { label: "cost", color: 3 } },
      panels: [{ id: "cost", title: "score computations per head vs context (log-log)", html: `<div data-r="cost"></div>` }, { id: "tbl", title: "where they are used", html: `<table class="mini-table"><tr><th>method</th><th>examples</th></tr><tr><td>sliding window</td><td>Mistral 7B, Gemma 2/3 local layers, gpt-oss banded layers</td></tr><tr><td>sinks</td><td>StreamingLLM; gpt-oss learned sink logits</td></tr><tr><td>global + local</td><td>Longformer, BigBird</td></tr><tr><td>learned sparse</td><td>DeepSeek-V3.2 DSA; DeepSeek V4 CSA/HCA</td></tr><tr><td>linear / SSM</td><td>Mamba, RWKV, RetNet, Gated DeltaNet</td></tr><tr><td>hybrid</td><td>Qwen3-Next, Qwen3.5, Jamba, Nemotron-H, MiniMax-01</td></tr></table>` }],
      onFrame: render,
    });
    let sel = null;
    const P = () => ({ w: lab.val("w"), seed: lab.val("seed"), n: +lab.val("n"), realW: +lab.val("realW") });
    function rebuild(at = "start") { sel = dsaSelect(lab.val("w"), lab.val("seed")); lab.load(buildFrames(P()), { at, play: at === "start" }); drawCost(); }
    function drawCost() {
      const el = lab.R("cost"); el.innerHTML = "";
      const p = P(), xs = d3.range(10, 20.01, 0.5);
      const plt = Lab.xy(el, { w: 360, h: 170, xd: [10, 20], yd: [1e5, 1e12], logY: true, xLabel: "log₂ N", yLabel: "scores" });
      plt.line("full", xs.map((e) => [e, PATTERNS.full.cost(2 ** e)]), { color: col(1) });
      plt.line("win", xs.map((e) => [e, PATTERNS.window.cost(2 ** e, p.realW)]), { color: col(0) });
      plt.line("dsa", xs.map((e) => [e, 2 ** e * 2048]), { color: col(3) });
      plt.line("lin", xs.map((e) => [e, 2 ** e * 128]), { color: col(2) });
      plt.vline(Math.log2(p.n));
      el.insertAdjacentHTML("beforeend", `<div class="lab-card-note"><span class="legend-item"><span class="swatch" style="background:${col(1)}"></span>full N²/2</span> <span class="legend-item"><span class="swatch" style="background:${col(0)}"></span>window N·w</span> <span class="legend-item"><span class="swatch" style="background:${col(3)}"></span>top-k 2048 (+ indexer)</span> <span class="legend-item"><span class="swatch" style="background:${col(2)}"></span>linear N·d</span></div>`);
    }
    function maskSVG(k, p) {
      const pat = PATTERNS[k], c = 11, pad = 22;
      let s = `<svg viewBox="0 0 ${N * c + pad + 4} ${N * c + pad + 4}" style="width:100%;max-width:330px;height:auto">`;
      let n = 0;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const on = pat.f(i, j, p.w, sel);
        const special = on && ((k === "sink" && j < 2) || (k === "longformer" && (j % 8 === 0 || i % 8 === 0)) || (k === "dsa" && i - j >= 3));
        if (on) n++;
        s += `<rect x="${pad + j * c}" y="${pad + i * c}" width="${c - 1.5}" height="${c - 1.5}" rx="1.5" fill="${!on ? (j > i ? "transparent" : "var(--bg-inset)") : special ? "color-mix(in srgb, var(--series-4) 80%, transparent)" : "color-mix(in srgb, var(--series-1) 70%, transparent)"}"/>`;
      }
      s += `<text x="${pad}" y="14" class="lbl" style="font-size:9px;fill:var(--text-faint)">key → (row = query)</text></svg>`;
      return { svg: s, n };
    }
    function render(f) {
      const p = P(), st = f.st;
      const L = lab.R("left"), Rt = lab.R("right");
      if (st.v === "mask") {
        const m = maskSVG(st.k, p), full = (N * (N + 1)) / 2;
        L.innerHTML = `<div class="sub-cap">${PATTERNS[st.k].name} · ${m.n} of ${full} causal scores (${((m.n / full) * 100).toFixed(0)}%)</div>${m.svg}`;
        const mini = ["full", "window", "sink", "dilated", "longformer", "block", "dsa"].map((k) => { const mm = maskSVG(k, p); return `<div class="box${k === st.k ? " on" : ""}" style="padding:4px"><h5 style="margin-bottom:2px;font-size:9px">${PATTERNS[k].name}</h5>${mm.svg.replace('max-width:330px', 'max-width:120px')}</div>`; });
        Rt.innerHTML = `<div class="sub-cap">all patterns</div><div class="g3" style="gap:6px">${mini.join("")}</div>`;
      } else if (st.v === "linear") {
        const d = 4, toks = ["the", "cat", "sat", "on"];
        let S = Array.from({ length: d }, () => Array(d).fill(0));
        const ks = toks.map((t) => LLM.wordVec(t + "k", d).map((v) => Math.max(0, v) + 0.1)), vs = toks.map((t) => LLM.wordVec(t + "v", d));
        for (let t = 0; t < st.t; t++) S = S.map((r, a) => r.map((x, b) => x + ks[t][a] * vs[t][b]));
        L.innerHTML = `<div class="sub-cap">tokens folded into the state so far</div>${LLM.tokStrip(toks.map((t, i) => ({ t, cls: i < st.t ? "ok" : "dim" })))}<div class="sub-cap" style="margin-top:12px">state S (d × d), fixed size</div><div data-r="S"></div>`;
        Lab.matrix(L.querySelector('[data-r="S"]'), { cell: 34, labelW: 20, labelH: 14, fmtv: (v) => v.toFixed(1) }).set(S, { rowL: ["", "", "", ""], colL: [] });
        Rt.innerHTML = `<div class="sub-cap">two ways to compute the same thing</div><div class="box"><h5>softmax attention</h5><div class="mono" style="font-size:12px">(Q Kᵀ) V → N×N matrix first</div><div class="dimtxt" style="font-size:11px">O(N²d) time, KV cache grows with N</div></div><div class="box good" style="margin-top:8px"><h5>linear attention</h5><div class="mono" style="font-size:12px">Q (Kᵀ V) → d×d matrix first</div><div class="dimtxt" style="font-size:11px">O(Nd²) time, constant-size state</div></div>`;
      } else if (st.v === "hybrid") {
        const rows = Array.from({ length: 16 }, (_, i) => (i % 4 === 3 ? "attn" : "lin"));
        L.innerHTML = `<div class="sub-cap">Qwen3.5-style layer stack (first 16 of 60)</div><div style="display:flex;flex-direction:column-reverse;gap:3px">${rows.map((r, i) => `<div class="pipe-node${r === "attn" ? " on" : " done"}" style="padding:3px 8px;flex-direction:row;justify-content:space-between;opacity:1"><b style="font-size:11px">${i + 1} · ${r === "attn" ? "gated attention (full, GQA)" : "Gated DeltaNet (linear)"}</b><span>${r === "attn" ? "KV cache" : "fixed state"} → MoE</span></div>`).join("")}</div>`;
        Rt.innerHTML = `<div class="box"><h5>why mix?</h5><ul class="info-list" style="font-size:12px"><li>linear layers: O(N) compute, constant memory, good at summarising</li><li>attention layers: exact retrieval of any earlier token (needle-in-a-haystack, copying)</li><li>3:1 ratio keeps ~75% of layers cache-free, so 262k-token contexts fit</li></ul></div><div class="box" style="margin-top:8px"><h5>other recipes</h5><ul class="info-list" style="font-size:12px"><li>Jamba / Nemotron-H: Mamba + attention</li><li>Gemma 3: 5 local (sliding) : 1 global</li><li>gpt-oss: alternating dense and banded-window layers</li><li>DeepSeek V4: compressed sparse + heavily compressed attention</li></ul></div>`;
      } else {
        L.innerHTML = `<div class="sub-cap">at ${LLM.fmtNum(p.n)} tokens, per head per layer</div>` + LLM.pbars([{ l: "full", v: PATTERNS.full.cost(p.n) }, { l: `window ${p.realW}`, v: PATTERNS.window.cost(p.n, p.realW) }, { l: "top-k 2048", v: p.n * 2048 }, { l: "linear (d=128)", v: p.n * 128 }].map((x) => ({ ...x, text: LLM.fmtNum(x.v) })), { w: 180 });
        Rt.innerHTML = `<div class="note">Fixed patterns are cheapest but can miss the one distant token that matters. Content-based selection (DSA) and hybrid stacks keep some exact long-range access.</div>`;
      }
      lab.readout(`<div class="kv"><span>context N</span><b>${LLM.fmtNum(p.n)}</b><span>full causal scores</span><b>${LLM.fmtNum(PATTERNS.full.cost(p.n))}</b><span>window ${p.realW}</span><b>${LLM.fmtNum(PATTERNS.window.cost(p.n, p.realW))}</b><span>saving</span><b>${fmt(PATTERNS.full.cost(p.n) / PATTERNS.window.cost(p.n, p.realW), 0)}×</b></div>`);
    }
    lab.watch(["w", "seed"], () => rebuild("end"));
    lab.watch(["n", "realW"], () => { drawCost(); lab.player.redraw(); });
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("efficient-attention", {
    traits: { stage: "model", year: "2019", level: 3, math: 3, prod: 2, trend: true },
    tex: [
      { name: "Sliding window", tex: "a_{ij}=0\\ \\text{unless}\\ 0\\le i-j<w" },
      { name: "Linear attention", tex: "o_i=\\frac{\\phi(q_i)^\\top\\sum_{j\\le i}\\phi(k_j)v_j^\\top}{\\phi(q_i)^\\top\\sum_{j\\le i}\\phi(k_j)}" },
      { name: "Gated delta rule", tex: "S_t=\\alpha_t S_{t-1}(I-\\beta_t k_tk_t^\\top)+\\beta_t v_tk_t^\\top" },
      { name: "Top-k sparse", tex: "o_i=\\sum_{j\\in\\mathcal T_k(i)}\\operatorname{softmax}_j(q_i^\\top k_j)v_j" },
    ],
    complexity: { train: "O(Nw)\\ /\\ O(N)\\ \\text{vs}\\ O(N^2)", predict: "O(w)\\ /\\ O(d^2)\\text{ per token}", memory: "O(w)\\text{ or }O(d^2)\\text{ state}", note: "Sparse and linear methods cut the quadratic term; whether they keep quality depends on the task's need for exact long-range recall." },
    history: [
      { year: "2019", text: "<b>Child et al.</b>: Sparse Transformer (strided/fixed patterns)." },
      { year: "2020", text: "<b>Beltagy et al.</b>: Longformer; <b>Zaheer et al.</b>: BigBird; <b>Katharopoulos et al.</b>: 'Transformers are RNNs' (linear attention)." },
      { year: "2023", text: "<b>Gu & Dao</b>: Mamba (selective state spaces); <b>Mistral 7B</b> uses sliding-window attention; StreamingLLM sinks." },
      { year: "2024", text: "<b>Yang et al.</b>: Gated DeltaNet; Mamba-2; Jamba hybrid." },
      { year: "2025", text: "<b>Qwen3-Next</b> (3:1 Gated DeltaNet : gated attention); <b>DeepSeek-V3.2-Exp</b> introduces DeepSeek Sparse Attention." },
      { year: "2026", text: "<b>Qwen3.5</b> keeps the hybrid layout at 397B-A17B; <b>DeepSeek V4</b> uses compressed sparse + heavily compressed attention for 1M-token contexts." },
    ],
    libraries: [["flash-linear-attention", "fla.layers.GatedDeltaNet", "Triton kernels for linear-attention variants"], ["mamba-ssm", "Mamba2(d_model=...)"], ["PyTorch FlexAttention", "flex_attention(q, k, v, block_mask=create_block_mask(sliding_window_mask, ...))"]],
    related: [{ id: "flash-attention", why: "exact attention, made fast" }, { id: "positional-encoding", why: "context extension" }, { id: "kv-cache", why: "what sparse patterns save" }, { id: "case-studies", why: "Qwen3.5 and DeepSeek V4" }],
  });

  MLApp.register({
    id: "efficient-attention",
    name: "Sliding, Sparse, Linear & Hybrid Attention",
    category: "Attention & Long Context",
    tagline: "beating the O(N²) wall",
    isNew: true,
    description: "Compare attention masks side by side (full, sliding window, sinks, dilated, global+local, block-sparse and DeepSeek-style learned top-k), watch linear attention fold tokens into a fixed-size state, and see why 2026 models like Qwen3.5 stack three Gated DeltaNet layers for every full-attention layer.",
    info: {
      type: "Architecture family - attention variants whose cost grows slower than quadratically with sequence length.",
      scenario: "Long-context models (128k–1M tokens), streaming generation, and cheaper training/inference at long sequence lengths.",
      inputs: "Queries, keys and values for a long sequence.",
      output: "An approximation (or restriction) of full causal attention, or a recurrent state that replaces it.",
      intuition: {
        definition: "Full attention lets every token look at every earlier token, which costs N². Most of those scores are near zero. Sparse methods skip them by pattern (windows, strides, global tokens) or by content (a cheap indexer picks the top-k). Linear methods change the maths so attention becomes a recurrence with a constant-size memory. Hybrids keep a few full-attention layers for exact recall.",
        steps: ["Measure what full attention costs at your context length.", "Restrict which scores are computed (sparse) or…", "…replace softmax with a kernel and reorder the product (linear).", "Add gating/delta rules so recurrent state can forget and overwrite.", "Interleave with some full-attention layers (hybrid)."],
        applications: ["Qwen3-Next / Qwen3.5 hybrid layers", "DeepSeek-V3.2 sparse attention, V4 compressed attention", "Gemma and gpt-oss local layers", "Streaming chat with fixed memory"],
      },
      math: [
        { title: "Sliding window", formula: "cost O(N·w), receptive field L·w after L layers", note: "Information hops across windows through depth." },
        { title: "Sinks", formula: "keep first s tokens + last w", note: "Stable streaming without recomputation." },
        { title: "Linear attention", formula: "Q(KᵀV) instead of (QKᵀ)V", note: "Associativity turns O(N²d) into O(Nd²)." },
        { title: "Gated DeltaNet", formula: "S ← αS(I − βkkᵀ) + βvkᵀ", note: "Decay (α) plus targeted overwrite (delta rule)." },
        { title: "Learned top-k", formula: "indexer score → keep k keys", note: "Indexer is O(N²) but tiny (few heads, low precision)." },
      ],
      pipeline: [{ label: "full attention" }, { label: "sparse mask" }, { label: "linear / SSM" }, { label: "hybrid stack", accent: "green" }],
      decisionFunction: { text: "o_i = Σ_{j ∈ allowed(i)} softmax(q_i·k_j) v_j   or   o_i = φ(q_i)ᵀ S_i", mechanism: "Either compute fewer pairwise scores, or summarise the past into a matrix state." },
      assumptions: [{ name: "Locality or compressibility", why: "Windows assume nearby tokens matter most; linear state assumes the past compresses.", check: "Needle-in-a-haystack and multi-hop recall tests." }],
      regularization: [{ name: "Ring / context parallelism", formula: "split sequence across GPUs", note: "Keeps exact attention but distributes it." }, { name: "Compressed attention", formula: "attend to pooled/compressed KV blocks", note: "DeepSeek V4's CSA/HCA." }, { name: "Attention sinks (learned)", formula: "extra logit per head", note: "gpt-oss adds a learned sink term to the softmax." }],
      hyperparameters: [{ name: "window w", range: "512 - 8192", increasing: "More local context, more cost.", strategy: "4k is common for local layers." }, { name: "linear : attention ratio", range: "1:1 - 7:1", increasing: "Cheaper, weaker recall.", strategy: "3:1 (Qwen3-Next/3.5)." }, { name: "top-k", range: "512 - 4096", increasing: "Closer to full attention.", strategy: "DeepSeek-V3.2 selects 2048 tokens." }],
      metrics: ["Throughput vs context length", "Long-context benchmarks (RULER, needle tests, LongBench)", "Perplexity vs full attention"],
      typicalUses: ["Long documents, codebases, agents with long traces"],
      diagnostics: ["Good perplexity but failing needle tests → too little exact attention; add global layers.", "Streaming output degrades after the window fills → keep sink tokens."],
      advantages: ["Sub-quadratic compute and memory", "Constant-memory streaming (linear/windowed)", "Enables 1M-token contexts at practical cost"],
      limitations: [{ name: "Recall gaps", note: "fixed patterns and linear states miss details", fix: "hybrid layers, learned selection." }, { name: "Kernel complexity", note: "sparse patterns need custom kernels to be fast", fix: "FlexAttention, block-sparse kernels." }],
      pitfalls: [{ problem: "Comparing on short contexts only", solution: "Benefits (and failures) appear at long lengths; test there." }],
      workedExample: {
        setup: "N = 131,072 tokens, window 4,096.",
        steps: ["Full causal: N²/2 ≈ 8.6 billion scores per head per layer.", "Window: N·w ≈ 537 million (16× fewer).", "Linear with d = 128: N·d ≈ 16.8 million state updates.", "But only full attention can retrieve an arbitrary token 100k positions back in one hop."],
        result: "16× (window) to 500× (linear) fewer operations",
      },
      quickRef: [{ name: "Full", formula: "O(N²)" }, { name: "Window", formula: "O(Nw)" }, { name: "Linear", formula: "O(Nd²)" }, { name: "Qwen3.5", formula: "3 DeltaNet : 1 attention" }],
      code: `from torch.nn.attention.flex_attention import flex_attention, create_block_mask
W = 4096
def sliding(b, h, q, k): return (q >= k) & (q - k < W)
mask = create_block_mask(sliding, B=None, H=None, Q_LEN=T, KV_LEN=T)
out = flex_attention(q, k, v, block_mask=mask)`,
      whyChain: [
        { q: "If linear attention is O(N), why not use it everywhere?", a: "Its state is a fixed d×d matrix: it must compress the entire past, so precise retrieval (copying an exact phone number from 50k tokens ago) suffers. A few full-attention layers restore that ability." },
        { q: "How can a window of 4k see further than 4k?", a: "Each layer moves information up to w positions; stacking L layers composes these hops, so the effective receptive field is about L·w." },
      ],
    },
    mount,
  });
})();
