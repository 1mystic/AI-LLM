(() => {
  const { ui, col, fmt, esc } = Lab;
  const PROMPT = ["the", "cat", "sat", "on", "the"];
  const GEN = ["mat", "and", "slept", "in", "the", "sun", "."];
  const GPUS = { a100: { name: "A100 80GB", mem: 80e9, bw: 2.0e12 }, h100: { name: "H100 80GB", mem: 80e9, bw: 3.35e12 }, h200: { name: "H200 141GB", mem: 141e9, bw: 4.8e12 }, b200: { name: "B200 192GB", mem: 192e9, bw: 8e12 } };
  const MODELS = { m8: { name: "8B, GQA (Llama-3-8B-like)", params: 8e9, kv: 2 * 32 * 8 * 128 }, m70: { name: "70B, GQA (Llama-3-70B-like)", params: 70e9, kv: 2 * 80 * 8 * 128 }, mla: { name: "671B MoE, MLA (DeepSeek-V3-like, 37B active)", params: 671e9, active: 37e9, kv: 61 * 576 } };
  function buildFrames(P) {
    const frames = [];
    const nP = PROMPT.length;
    let flopsCache = 0, flopsNo = 0;
    const toks = PROMPT.slice();
    frames.push({ phase: "prefill", major: true, title: `Prefill: process all ${nP} prompt tokens in one parallel pass`, text: "The prompt is known up front, so every position's K and V are computed at once (a big, compute-bound matrix multiply). They are written into the KV cache. Time to first token (TTFT) is dominated by this step.", tex: "K_{1:n}=X_{1:n}W_K,\\quad V_{1:n}=X_{1:n}W_V", st: { toks: toks.slice(), cached: nP, newRow: null, recompute: false }, m: { cache: nP, nocache: nP } });
    flopsCache += nP; flopsNo += nP;
    GEN.forEach((g, i) => {
      const T = toks.length;
      frames.push({ phase: "decode", major: i === 0, title: P.cache ? `Decode step ${i + 1}: compute K, V only for the newest token` : `Decode step ${i + 1} (no cache): recompute K, V for all ${T} tokens`, text: P.cache ? `Only the new token “${toks[T - 1]}” needs a query, key and value. Its q is compared against all ${T} cached keys, then the cache grows by one row. Per-step work is O(T) instead of O(T²).` : `Without a cache the model reruns the entire prefix (${T} tokens) to produce one new token. Total work over a generation grows quadratically.`, tex: P.cache ? "K\\leftarrow[K;\\,x_tW_K],\\ V\\leftarrow[V;\\,x_tW_V],\\ o_t=\\operatorname{softmax}\\Big(\\frac{q_tK^\\top}{\\sqrt d}\\Big)V" : "K=X_{1:t}W_K\\ \\text{(all rows again)}", st: { toks: toks.slice(), cached: T, newRow: T - 1, recompute: !P.cache, out: g }, m: { cache: flopsCache + 1, nocache: flopsNo + T } });
      flopsCache += 1; flopsNo += T;
      toks.push(g);
    });
    frames.push({ phase: "cost", major: true, title: `Generated ${GEN.length} tokens: ${flopsCache} token-passes with cache vs ${flopsNo} without`, text: "Caching trades memory for compute. The memory cost is real: every layer stores K and V for every token of every sequence in the batch, and decoding must read all of it for each new token, which is why decoding is memory-bandwidth bound.", tex: "\\text{time/token}\\approx\\frac{\\text{weight bytes}+\\text{KV bytes}}{\\text{memory bandwidth}}", st: { toks: toks.slice(), cached: toks.length, newRow: null, recompute: false, final: true }, m: { cache: flopsCache, nocache: flopsNo } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "kv", fps: 1, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div data-r="seq"></div><div class="g2" style="margin-top:10px"><div><div class="sub-cap">K cache (rows = tokens)</div><div data-r="K"></div></div><div><div class="sub-cap">V cache</div><div data-r="V"></div></div></div></div>`,
      legend: ui.legend([["var(--series-3)", "cached (reused)"], ["var(--series-4)", "computed this step"], ["var(--series-2)", "recomputed (wasted)"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "generation", html: ui.check("cache", "use KV cache", true) },
        { title: "serving calculator", html: ui.select("model", "model", Object.entries(MODELS).map(([k, v]) => [k, v.name]), "m70") + ui.select("gpu", "GPU", Object.entries(GPUS).map(([k, v]) => [k, v.name]), "h100") + ui.range("ngpu", "GPUs", 1, 8, 1, 4) + ui.select("ctx", "context per sequence", [[4096, "4k"], [32768, "32k"], [131072, "128k"]], 32768) + ui.select("kvb", "KV precision", [[2, "BF16"], [1, "FP8"]], 2) },
      ],
      phases: { prefill: { label: "prefill", color: 0 }, decode: { label: "decode", color: 2 }, cost: { label: "cost", color: 3 } },
      panels: [{ id: "srv", title: "how many sequences fit?", sub: "weights + KV cache in GPU memory", html: `<div data-r="srv"></div>`, wide: true }],
      charts: [{ id: "f", title: "cumulative token-passes (∝ compute)", series: [{ key: "cache", label: "with cache", color: col(2), digits: 0 }, { key: "nocache", label: "without cache", color: col(1), digits: 0 }] }],
      onFrame: render,
    });
    const vec = (t, k) => LLM.wordVec(t + (k ? "#k" : "#v"), 6);
    function rebuild(at = "start") { lab.load(buildFrames({ cache: lab.val("cache") }), { at, play: at === "start" }); calc(); }
    function calc() {
      const m = MODELS[lab.val("model")], g = GPUS[lab.val("gpu")], n = lab.val("ngpu"), ctx = +lab.val("ctx"), kvb = +lab.val("kvb");
      const wBytes = m.params * 2, mem = g.mem * n * 0.9;
      const kvTok = m.kv * kvb, kvSeq = kvTok * ctx;
      const free = mem - wBytes;
      const nSeq = Math.max(0, Math.floor(free / kvSeq));
      const readBytes = (m.active || m.params) * 2 + kvSeq * 0.5; // avg half-full cache
      const tps = (g.bw * n) / readBytes;
      lab.R("srv").innerHTML = LLM.stack([{ label: "weights (BF16)", value: wBytes / 1e9, color: "var(--series-5)" }, { label: nSeq > 0 ? `KV for ${nSeq} sequence${nSeq > 1 ? "s" : ""}` : "KV (no full sequence fits)", value: (nSeq * kvSeq) / 1e9, color: "var(--series-3)" }], mem / 1e9, { unit: "GB" }) +
        `<div class="kv" style="margin-top:10px"><span>KV per token</span><b>${LLM.fmtBytes(kvTok)}</b><span>KV per ${LLM.fmtNum(ctx)}-token sequence</span><b>${LLM.fmtBytes(kvSeq)}</b><span>max concurrent sequences</span><b>${free <= 0 ? "weights don't fit" : nSeq}</b><span>≈ decode speed, 1 sequence (bandwidth bound)</span><b>${free <= 0 ? "–" : fmt(tps, 0) + " tok/s"}</b></div><div class="note">Rough upper bounds: 90% usable memory, tensor-parallel across GPUs, ignoring activations and overheads. ${m.active ? "MoE reads only active experts' weights per token." : ""}</div>`;
    }
    function render(f) {
      const st = f.st, T = st.toks.length;
      lab.R("cap").textContent = st.final ? "full sequence" : st.newRow == null ? "prompt" : `generating token ${T - PROMPT.length + 1}`;
      lab.R("seq").innerHTML = LLM.tokStrip(st.toks.map((t, i) => ({ t, cls: i < PROMPT.length ? "" : "ok" })).concat(st.out && !st.final ? [{ t: st.out, cls: "ghost", title: "about to be produced" }] : []));
      const color = (i) => (st.recompute ? "rgba(252,165,165,0.55)" : i === st.newRow ? "color-mix(in srgb, var(--series-4) 70%, transparent)" : "color-mix(in srgb, var(--series-3) 45%, transparent)");
      for (const k of ["K", "V"]) {
        const M = st.toks.map((t) => vec(t, k === "K"));
        Lab.matrix(lab.R(k), { cell: 18, labelW: 46, labelH: 14, showValues: false, maxW: 260, color: () => "transparent" }).set(M, { rowL: st.toks, colL: [] });
        // recolour rows
        lab.R(k).querySelectorAll("rect.mx-cell").forEach((r, idx) => { const i = Math.floor(idx / 6); r.setAttribute("fill", color(i)); });
      }
      const m = MODELS[lab.val("model")];
      lab.readout(`<div class="kv"><span>sequence length</span><b>${T}</b><span>cached rows</span><b>${st.cached}</b><span>K/V computed this step</span><b>${st.recompute ? T : st.newRow != null ? 1 : st.cached}</b><span>${m.name.split(",")[0]} KV for these tokens</span><b>${LLM.fmtBytes(m.kv * 2 * T)}</b></div>`);
    }
    lab.watch(["cache"], () => rebuild());
    lab.watch(["model", "gpu", "ngpu", "ctx", "kvb"], calc);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("kv-cache", {
    traits: { stage: "inference", year: "2017", level: 2, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Cache update", tex: "K_t=[K_{t-1};\\,k_t],\\quad V_t=[V_{t-1};\\,v_t]" },
      { name: "Decode attention", tex: "o_t=\\operatorname{softmax}\\big(q_tK_t^\\top/\\sqrt{d}\\big)V_t" },
      { name: "Cache size", tex: "2\\,L\\,h_{kv}\\,d_h\\,b\\cdot T\\cdot B" },
      { name: "Bandwidth bound", tex: "t_{\\text{token}}\\gtrsim\\frac{\\text{bytes(weights)}+\\text{bytes(KV)}}{\\text{HBM bandwidth}}" },
    ],
    complexity: { train: "n/a (training uses full parallel attention)", predict: "O(Td)\\text{ per token with cache vs }O(T^2d)\\text{ without}", memory: "O(L\\,T\\,h_{kv}d_h)", note: "Generating N tokens costs O(N²) attention work with a cache (each step reads all previous keys) instead of O(N³) without one." },
    history: [
      { year: "2017", text: "Incremental decoding with cached keys/values appears in the original Tensor2Tensor transformer implementation." },
      { year: "2022", text: "<b>Pope et al.</b> (Google): 'Efficiently Scaling Transformer Inference' analyses KV cache memory and bandwidth." },
      { year: "2023", text: "<b>Kwon et al.</b>: PagedAttention (vLLM) manages the cache in fixed-size blocks; <b>Xiao et al.</b>: StreamingLLM keeps sink + recent tokens." },
      { year: "2024", text: "Prefix/prompt caching becomes a product feature (Anthropic, OpenAI, Google APIs); SGLang's RadixAttention shares cache prefixes." },
      { year: "2025-26", text: "KV offloading to CPU/SSD and disaggregated prefill/decode (e.g. NVIDIA Dynamo, llm-d) for long-context agents." },
    ],
    libraries: [["Hugging Face", "model.generate(..., use_cache=True); DynamicCache / StaticCache"], ["vLLM", "--kv-cache-dtype fp8 --gpu-memory-utilization 0.9"], ["SGLang", "RadixAttention prefix sharing"]],
    related: [{ id: "gqa-mla", why: "shrinking the cache" }, { id: "serving", why: "paged cache and batching" }, { id: "cag", why: "preloading a corpus into the cache" }, { id: "speculative-decoding", why: "more tokens per cache read" }],
  });

  MLApp.register({
    id: "kv-cache",
    name: "KV Cache",
    category: "Attention & Long Context",
    tagline: "prefill once, decode one row at a time",
    description: "Watch a prompt prefill the key/value cache in one pass, then each decode step add a single row instead of recomputing everything (toggle the cache off to see the waste). A serving calculator shows how weights plus KV cache decide how many sequences fit on your GPUs and roughly how fast they decode.",
    info: {
      type: "Inference optimisation - store each token's attention keys and values so later decoding steps reuse them.",
      scenario: "Every autoregressive LLM deployment. Also the basis of prompt caching, cache-augmented generation and prefix sharing across requests.",
      inputs: "The prompt, then one new token per step.",
      output: "Next-token logits per step; a growing K/V store per layer.",
      intuition: {
        definition: "In a causal transformer a token's keys and values never change once computed, because they only depend on earlier tokens. So compute them once, keep them, and for each new token compute just its own q, k, v and attend over the stored keys.",
        steps: ["Prefill: run the full prompt in parallel; store K, V for every layer.", "Decode: embed the newest token, compute its q, k, v.", "Append k, v to the cache.", "Attend q over all cached keys; produce logits; sample.", "Repeat until stop."],
        applications: ["Chat and API inference", "Prompt/prefix caching discounts", "Multi-turn agents reusing long contexts", "Cache-augmented generation (CAG)"],
      },
      math: [
        { title: "Without cache", formula: "step t costs O(t·d²) projections + O(t²·d) attention", note: "Total O(N³)-ish for N tokens." },
        { title: "With cache", formula: "step t costs O(d²) projections + O(t·d) attention", note: "Linear per step." },
        { title: "Prefill vs decode", formula: "compute-bound vs memory-bound", note: "Prefill multiplies matrices; decode multiplies one vector by big matrices." },
        { title: "Bytes per token", formula: "2 L h_kv d_h b", note: "Times context times batch = cache memory." },
      ],
      pipeline: [{ label: "prompt" }, { label: "prefill → cache" }, { label: "decode token" }, { label: "append k,v" }, { label: "repeat", accent: "green" }],
      decisionFunction: { text: "o_t = softmax(q_t [K_cache; k_t]ᵀ / √d) [V_cache; v_t]", mechanism: "Exactly the same output as full recomputation; only redundant work is skipped." },
      assumptions: [{ name: "Causal attention", why: "Earlier K/V must not depend on later tokens.", check: "Bidirectional encoders cannot cache this way." }],
      regularization: [{ name: "Prompt caching", formula: "reuse cache across requests with a shared prefix", note: "APIs bill cached input tokens at a discount." }, { name: "Sliding-window cache", formula: "keep last W tokens (+ sinks)", note: "Bounded memory for streaming." }, { name: "KV quantisation / eviction", formula: "FP8/INT4, H2O, SnapKV", note: "Smaller or sparser caches." }],
      hyperparameters: [{ name: "KV dtype", range: "BF16 / FP8 / INT4", increasing: "-", strategy: "FP8 is usually near-lossless." }, { name: "max context", range: "4k - 1M", increasing: "Memory grows linearly.", strategy: "Size for the 95th-percentile request." }],
      metrics: ["Time to first token (prefill)", "Time per output token (decode)", "KV memory per sequence", "Cache hit rate (prompt caching)"],
      typicalUses: ["All LLM inference"],
      diagnostics: ["Throughput collapses at long contexts → cache reads dominate; use GQA/MLA, FP8 KV.", "OOM under load → too many concurrent sequences; paged allocation and admission control."],
      advantages: ["Large compute savings", "Exact (no approximation)", "Enables prompt caching economics"],
      limitations: [{ name: "Memory hungry", note: "grows with layers × heads × context × batch", fix: "GQA/MLA, quantisation, paging, offloading." }, { name: "Bandwidth bound decoding", note: "low GPU utilisation", fix: "batching, speculative decoding." }],
      pitfalls: [{ problem: "Changing the prompt prefix breaks cache reuse", solution: "Put stable content (system prompt, tools, documents) first and volatile content last." }, { problem: "Assuming weights are the only memory cost", solution: "Compute KV memory for target context and batch." }],
      workedExample: {
        setup: "Generate 1,000 tokens after a 1,000-token prompt.",
        steps: ["Without cache: steps process 1,000, 1,001, …, 1,999 tokens ≈ 1.5M token-passes.", "With cache: one prefill pass over 1,000 tokens plus 1,000 single-token steps ≈ 2,000 token-passes.", "Roughly 750× fewer token-passes (attention reads still grow with length)."],
        result: "≈ 1.5M vs ≈ 2k token-passes",
      },
      quickRef: [{ name: "Cache/token", formula: "2Lh_kv d_h b" }, { name: "Prefill", formula: "parallel, compute-bound" }, { name: "Decode", formula: "serial, bandwidth-bound" }],
      code: `out = model(prompt_ids, use_cache=True)
past = out.past_key_values
nxt = out.logits[:, -1].argmax(-1, keepdim=True)
for _ in range(50):
    out = model(nxt, past_key_values=past, use_cache=True)   # one token in
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)`,
      whyChain: [
        { q: "Why is decoding memory-bound?", a: "Each step multiplies one token's vector by every weight matrix and reads the whole cache: lots of bytes, few FLOPs per byte. GPUs can do ~300 FLOPs per byte loaded, so they mostly wait on memory." },
        { q: "Why do APIs discount cached input tokens?", a: "If a request shares a prefix with a recent one, the provider reuses that prefix's KV cache and skips the prefill compute, so it is cheaper to serve." },
      ],
    },
    mount,
  });
})();
