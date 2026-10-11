(() => {
  const { ui, col, fmt, esc } = Lab;
  // Published configurations (from model cards / configs).
  const MODELS = {
    llama70: { name: "Llama 3 70B (GQA)", L: 80, hq: 64, hkv: 8, dh: 128, mla: null },
    llama8: { name: "Llama 3 8B (GQA)", L: 32, hq: 32, hkv: 8, dh: 128, mla: null },
    dsv3: { name: "DeepSeek-V3 (MLA)", L: 61, hq: 128, hkv: 128, dh: 128, mla: { dc: 512, dr: 64 } },
    q35: { name: "Qwen3.5-397B (gated attn, 15 of 60 layers)", L: 15, hq: 32, hkv: 2, dh: 256, mla: null },
  };
  const SCHEMES = ["mha", "gqa", "mqa", "mla"];
  const SNAME = { mha: "MHA", gqa: "GQA", mqa: "MQA", mla: "MLA" };
  function kvPerToken(scheme, m, g, bytes) {
    if (scheme === "mla") { const c = m.mla || { dc: 4 * m.dh, dr: m.dh / 2 }; return m.L * (c.dc + c.dr) * bytes; }
    const hkv = scheme === "mha" ? m.hq : scheme === "mqa" ? 1 : g;
    return 2 * m.L * hkv * m.dh * bytes;
  }
  function buildFrames(P) {
    const m = MODELS[P.model];
    const frames = [];
    const b = P.bytes;
    const per = Object.fromEntries(SCHEMES.map((s) => [s, kvPerToken(s, m, P.groups, b)]));
    frames.push({ phase: "mha", major: true, title: `MHA: every query head has its own key and value head`, text: `During generation the model caches K and V for every past token, every layer and every head. For ${m.name.split(" (")[0]}-sized dimensions that is ${LLM.fmtBytes(per.mha)} per token, or ${LLM.fmtBytes(per.mha * P.ctx)} for a ${LLM.fmtNum(P.ctx)}-token context. Decoding is limited by reading this cache from memory, not by FLOPs.`, tex: "\\text{KV bytes/token}=2\\cdot L\\cdot h\\cdot d_h\\cdot b", st: { s: "mha" } });
    frames.push({ phase: "mqa", major: true, title: "MQA: all query heads share one K/V head", text: `Shazeer (2019): keep many query heads but a single key and value head. The cache shrinks by ${m.hq}× (${LLM.fmtBytes(per.mqa)} per token), but quality can drop and training can be less stable.`, tex: "\\text{KV bytes/token}=2\\cdot L\\cdot 1\\cdot d_h\\cdot b", st: { s: "mqa" } });
    frames.push({ phase: "gqa", major: true, title: `GQA: ${m.hq} query heads share ${P.groups} K/V heads (groups of ${Math.round(m.hq / P.groups)})`, text: `Ainslie et al. (2023): the middle ground used by Llama 2/3, Qwen, Mistral, Gemma. Quality close to MHA, cache ${Math.round(m.hq / P.groups)}× smaller (${LLM.fmtBytes(per.gqa)} per token). Existing MHA checkpoints can be 'uptrained' to GQA by mean-pooling heads.`, tex: "\\text{KV bytes/token}=2\\cdot L\\cdot g\\cdot d_h\\cdot b", st: { s: "gqa" } });
    frames.push({ phase: "mla", major: true, title: "MLA: cache one small latent vector per token, rebuild K and V from it", text: `DeepSeek-V2/V3's multi-head latent attention down-projects each token to a latent c (d_c = ${m.mla ? m.mla.dc : 4 * m.dh}) plus a small decoupled RoPE key (d_r = ${m.mla ? m.mla.dr : m.dh / 2}). Only these are cached: ${LLM.fmtBytes(per.mla)} per token. Per-head keys and values are up-projections of c.`, tex: "c_t=W_{DKV}h_t,\\quad k_t^{(i)}=W_{UK}^{(i)}c_t,\\quad v_t^{(i)}=W_{UV}^{(i)}c_t", st: { s: "mla", step: 1 } });
    frames.push({ phase: "mla", title: "MLA trick: absorb the up-projections into the query and output", text: "Because q·(W_UK c) = (W_UKᵀ q)·c, the key up-projection can be folded into the query projection, and W_UV into W_O. At inference the model attends directly over the cached latents, with full multi-head expressiveness.", tex: "q_t^{(i)\\top}k_s^{(i)}=\\big(W_{UK}^{(i)\\top}q_t^{(i)}\\big)^{\\!\\top}c_s", st: { s: "mla", step: 2 } });
    frames.push({ phase: "cmp", major: true, title: `Memory at ${LLM.fmtNum(P.ctx)} tokens × batch ${P.batch}`, text: `MHA ${LLM.fmtBytes(per.mha * P.ctx * P.batch)} · GQA ${LLM.fmtBytes(per.gqa * P.ctx * P.batch)} · MQA ${LLM.fmtBytes(per.mqa * P.ctx * P.batch)} · MLA ${LLM.fmtBytes(per.mla * P.ctx * P.batch)}. The KV cache, not the weights, decides how many users and how much context one GPU can serve.`, tex: "\\text{KV memory}=\\text{bytes/token}\\times T\\times B", st: { s: "cmp" } });
    return { frames, per };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "gqa", fps: 0.6, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 340" role="img" aria-label="query and key-value head sharing"></svg>`,
      legend: ui.legend([["var(--series-1)", "query heads"], ["var(--series-3)", "cached K/V (or latent)"], ["var(--series-4)", "up-projection (not cached)"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "model", html: ui.select("model", "dimensions from", Object.entries(MODELS).map(([k, v]) => [k, v.name]), "llama70") + ui.range("groups", "GQA: number of K/V heads", 1, 16, 1, 8) + ui.select("bytes", "cache precision", [[2, "BF16 (2 bytes)"], [1, "FP8 (1 byte)"], [0.5, "4-bit (0.5 byte)"]], 2) },
        { title: "workload", html: ui.select("ctx", "context length", [[8192, "8k"], [32768, "32k"], [131072, "128k"], [1048576, "1M"]], 131072) + ui.range("batch", "concurrent sequences", 1, 64, 1, 8) },
      ],
      phases: { mha: { label: "MHA", color: 1 }, mqa: { label: "MQA", color: 4 }, gqa: { label: "GQA", color: 0 }, mla: { label: "MLA", color: 2 }, cmp: { label: "compare", color: 3 } },
      panels: [{ id: "mem", title: "KV-cache memory vs context length", sub: "log scale · dashed = 80 GB GPU", html: `<div data-r="mem"></div>` }, { id: "tbl", title: "per-token cache", html: `<div data-r="tbl"></div>` }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ model: lab.val("model"), groups: lab.val("groups"), bytes: +lab.val("bytes"), ctx: +lab.val("ctx"), batch: lab.val("batch") });
    function rebuild(at = "start") {
      const m = MODELS[lab.val("model")];
      const g = lab.ctl("groups"); g.max = Math.min(16, m.hq);
      R = buildFrames(P());
      lab.load(R.frames, { at, play: at === "start" });
      drawMem();
    }
    function drawMem() {
      const el = lab.R("mem"); el.innerHTML = "";
      const p = P(), xs = d3.range(10, 20.01, 0.25).map((e) => Math.pow(2, e));
      const ymax = R.per.mha * 1048576 * p.batch, ymin = R.per.mla * 1024 * p.batch;
      const plt = Lab.xy(el, { w: 360, h: 170, xd: [10, 20], yd: [Math.max(1e6, ymin / 2), ymax * 2], logY: true, xLabel: "log₂ context", yLabel: "bytes" });
      SCHEMES.forEach((s, i) => plt.line(s, xs.map((x) => [Math.log2(x), R.per[s] * x * p.batch]), { color: col([1, 0, 4, 2][i]) }));
      plt.line("gpu", [[10, 80e9], [20, 80e9]], { color: "var(--text-faint)", dash: "4 3", width: 1.2 });
      plt.vline(Math.log2(p.ctx));
      el.insertAdjacentHTML("beforeend", `<div class="lab-card-note">${SCHEMES.map((s, i) => `<span class="legend-item"><span class="swatch" style="background:${col([1, 0, 4, 2][i])}"></span>${SNAME[s]}</span>`).join(" ")}</div>`);
      lab.R("tbl").innerHTML = `<table class="mini-table"><tr><th>scheme</th><th>per token</th><th>@ context × batch</th><th>vs MHA</th></tr>${SCHEMES.map((s) => `<tr><td>${SNAME[s]}</td><td>${LLM.fmtBytes(R.per[s])}</td><td>${LLM.fmtBytes(R.per[s] * p.ctx * p.batch)}</td><td>${(R.per.mha / R.per[s]).toFixed(1)}× smaller</td></tr>`).join("")}</table>`;
    }
    function render(f) {
      const m = MODELS[lab.val("model")], s = f.st.s, p = P();
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      const nq = Math.min(16, m.hq), scale = m.hq / nq;
      const g = s === "mha" ? nq : s === "mqa" ? 1 : s === "gqa" ? Math.max(1, Math.round(p.groups / scale)) || 1 : 1;
      const qx = (i) => 40 + i * (640 / nq) + 640 / nq / 2 - 14;
      svg.append("text").attr("x", 20).attr("y", 30).attr("class", "lbl").text(`${m.hq} query heads${scale > 1 ? ` (showing ${nq}, each box = ${scale})` : ""}`);
      for (let i = 0; i < nq; i++) { svg.append("rect").attr("x", qx(i)).attr("y", 40).attr("width", 28).attr("height", 34).attr("rx", 4).attr("fill", "color-mix(in srgb, var(--series-1) 35%, var(--bg-raised))").attr("stroke", "var(--series-1)"); svg.append("text").attr("x", qx(i) + 14).attr("y", 61).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text("Q" + (i + 1)); }
      if (s === "mla" || s === "cmp") {
        const latY = 250, upY = 160;
        svg.append("text").attr("x", 20).attr("y", upY - 14).attr("class", "lbl").text("per-head K, V rebuilt on the fly (not cached)");
        for (let i = 0; i < nq; i++) { svg.append("rect").attr("x", qx(i)).attr("y", upY).attr("width", 28).attr("height", 30).attr("rx", 4).attr("fill", "color-mix(in srgb, var(--series-4) 25%, var(--bg-raised))").attr("stroke", "var(--series-4)").attr("stroke-dasharray", f.st.step === 2 ? "3 3" : null).attr("opacity", f.st.step === 2 ? 0.4 : 1); svg.append("line").attr("x1", qx(i) + 14).attr("x2", qx(i) + 14).attr("y1", 74).attr("y2", upY).attr("stroke", "var(--text-faint)").attr("stroke-opacity", 0.5); svg.append("line").attr("x1", qx(i) + 14).attr("x2", 360).attr("y1", upY + 30).attr("y2", latY).attr("stroke", "var(--series-4)").attr("stroke-opacity", 0.4); }
        svg.append("rect").attr("x", 250).attr("y", latY).attr("width", 220).attr("height", 40).attr("rx", 6).attr("fill", "color-mix(in srgb, var(--series-3) 35%, var(--bg-raised))").attr("stroke", "var(--series-3)").attr("stroke-width", 2);
        svg.append("text").attr("x", 360).attr("y", latY + 18).attr("text-anchor", "middle").attr("class", "lbl-strong").text(`latent c (${m.mla ? m.mla.dc : 4 * m.dh}) + RoPE key (${m.mla ? m.mla.dr : m.dh / 2})`);
        svg.append("text").attr("x", 360).attr("y", latY + 32).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9.5px").text("the only thing cached per token per layer");
        if (f.st.step === 2) svg.append("text").attr("x", 360).attr("y", 130).attr("text-anchor", "middle").attr("class", "lbl-strong").text("W_UK absorbed into W_Q: queries attend to latents directly");
      } else {
        const ky = 220;
        svg.append("text").attr("x", 20).attr("y", ky - 14).attr("class", "lbl").text(`${s === "mha" ? m.hq : s === "mqa" ? 1 : p.groups} K/V head${(s === "mha" ? m.hq : s === "mqa" ? 1 : p.groups) > 1 ? "s" : ""} (cached)`);
        const kw = Math.min(110, 640 / g - 8);
        const kx = (j) => 40 + j * (640 / g) + (640 / g - kw) / 2;
        for (let i = 0; i < nq; i++) { const j = Math.min(g - 1, Math.floor((i * g) / nq)); svg.append("line").attr("x1", qx(i) + 14).attr("y1", 74).attr("x2", kx(j) + kw / 2).attr("y2", ky).attr("stroke", col(j)).attr("stroke-opacity", 0.6).attr("stroke-width", 1.4); }
        for (let j = 0; j < g; j++) { svg.append("rect").attr("x", kx(j)).attr("y", ky).attr("width", kw).attr("height", 44).attr("rx", 5).attr("fill", `color-mix(in srgb, ${col(j)} 30%, var(--bg-raised))`).attr("stroke", "var(--series-3)").attr("stroke-width", 1.6); svg.append("text").attr("x", kx(j) + kw / 2).attr("y", ky + 26).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", kw < 40 ? "8px" : "10px").text(kw < 40 ? "KV" : `K${j + 1} V${j + 1}`); }
      }
      svg.append("text").attr("x", 360).attr("y", 330).attr("text-anchor", "middle").attr("class", "lbl-strong").text(s === "cmp" ? `MHA ${LLM.fmtBytes(R.per.mha)} → GQA ${LLM.fmtBytes(R.per.gqa)} → MQA ${LLM.fmtBytes(R.per.mqa)} → MLA ${LLM.fmtBytes(R.per.mla)} per token` : `${SNAME[s]}: ${LLM.fmtBytes(R.per[s])} per token  ·  ${LLM.fmtBytes(R.per[s] * p.ctx * p.batch)} for ${LLM.fmtNum(p.ctx)} tokens × ${p.batch}`);
      lab.readout(`<div class="kv"><span>layers</span><b>${m.L}</b><span>query heads</span><b>${m.hq}</b><span>head dim</span><b>${m.dh}</b><span>${SNAME[s === "cmp" ? "gqa" : s]} KV / token</span><b>${LLM.fmtBytes(R.per[s === "cmp" ? "gqa" : s])}</b></div><div class="note">MHA/MQA/MLA rows reuse the selected model's dimensions as a what-if; only the model's own scheme matches the real checkpoint.</div>`);
    }
    lab.watch(["model", "groups", "bytes", "ctx", "batch"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("gqa-mla", {
    traits: { stage: "model", year: "2023", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "KV cache (MHA/GQA)", tex: "M_{KV}=2\\,L\\,h_{kv}\\,d_h\\,b\\cdot T\\cdot B" },
      { name: "GQA grouping", tex: "K_{g(i)},V_{g(i)},\\quad g(i)=\\lfloor i\\,h_{kv}/h_q\\rfloor" },
      { name: "MLA compression", tex: "c^{KV}_t=W^{DKV}h_t\\in\\mathbb R^{d_c},\\ d_c\\ll h\\,d_h" },
      { name: "MLA cache", tex: "M_{KV}=L\\,(d_c+d_h^R)\\,b\\cdot T\\cdot B" },
    ],
    complexity: { train: "\\approx\\text{MHA}", predict: "\\text{memory-bound: } O(T\\,h_{kv}d_h)\\text{ bytes read per token}", memory: "O(L\\,T\\,h_{kv}d_h)", note: "Decoding reads the whole KV cache for every generated token, so bytes per token directly set tokens/second at long context." },
    history: [
      { year: "2019", text: "<b>Shazeer</b>: 'Fast Transformer Decoding: One Write-Head is All You Need' (MQA)." },
      { year: "2022", text: "<b>PaLM</b> uses MQA at 540B scale." },
      { year: "2023", text: "<b>Ainslie et al.</b>: GQA and uptraining; <b>Llama 2 70B</b> adopts GQA." },
      { year: "2024", text: "<b>DeepSeek-V2</b> introduces multi-head latent attention (MLA); kept in DeepSeek-V3 (Dec 2024)." },
      { year: "2025-26", text: "MLA adopted beyond DeepSeek (e.g. Kimi K2); hybrid models like Qwen3.5 use GQA only in their few full-attention layers (2 KV heads)." },
    ],
    libraries: [["Hugging Face", "config.num_key_value_heads", "GQA in Llama/Qwen/Mistral configs"], ["vLLM / SGLang", "MLA kernels for DeepSeek models"], ["FlashInfer", "batch decode kernels for GQA and MLA"]],
    related: [{ id: "kv-cache", why: "what is being cached" }, { id: "multi-head-attention", why: "the baseline" }, { id: "serving", why: "cache memory sets batch size" }, { id: "case-studies", why: "DeepSeek's architecture" }],
  });

  MLApp.register({
    id: "gqa-mla",
    name: "MQA, GQA & MLA",
    category: "Attention & Long Context",
    tagline: "share or compress keys and values",
    description: "See how query heads share key/value heads in MHA, MQA and GQA, how DeepSeek's multi-head latent attention caches one small latent instead, and size the resulting KV cache for real model dimensions (Llama 3, DeepSeek-V3, Qwen3.5) at any context length and batch size.",
    info: {
      type: "Architecture optimisation - reduces the size of the key/value cache that dominates memory and bandwidth during autoregressive decoding.",
      scenario: "Every production LLM: Llama 3, Qwen, Mistral and Gemma use GQA; DeepSeek-V2/V3 and Kimi K2 use MLA; PaLM used MQA.",
      inputs: "Query/key/value projections of a transformer layer.",
      output: "Same attention output, with fewer (or compressed) cached K/V vectors per token.",
      intuition: {
        definition: "Generating each token requires reading every cached key and value. Most of that memory is redundant across heads. MQA shares one K/V head across all query heads; GQA shares one per group; MLA stores a single low-rank latent per token from which every head's K and V can be reconstructed.",
        steps: ["Count cache: 2 × layers × KV heads × head dim × bytes per token.", "MQA: KV heads = 1.", "GQA: KV heads = groups (e.g. 8 for 64 query heads).", "MLA: cache a d_c-dim latent + small RoPE key.", "At inference, absorb MLA's up-projections into Q and O."],
        applications: ["Long-context serving (128k–1M tokens)", "High-batch inference", "On-device models"],
      },
      math: [
        { title: "MHA cache", formula: "2 L h d_h b per token", note: "Llama-3-70B-sized dims, h = 64: 2.5 MB/token in BF16." },
        { title: "GQA cache", formula: "2 L g d_h b", note: "g = 8 → 320 KB/token (8× smaller)." },
        { title: "MLA cache", formula: "L (d_c + d_R) b", note: "DeepSeek-V3: 61 × (512 + 64) × 2 B ≈ 70 KB/token." },
        { title: "Weight absorption", formula: "qᵀ(W_UK c) = (W_UKᵀ q)ᵀ c", note: "Attend in latent space; no explicit K." },
      ],
      pipeline: [{ label: "h_t" }, { label: "down-project" }, { label: "cache c_t", accent: "green" }, { label: "attend (absorbed)" }, { label: "W_O" }],
      decisionFunction: { text: "head i uses K_{g(i)}, V_{g(i)} (GQA) or W_UK^{(i)}c, W_UV^{(i)}c (MLA)", mechanism: "Fewer distinct key/value sets per token, or one shared compressed representation." },
      assumptions: [{ name: "Heads' K/V are redundant", why: "Sharing loses information if heads need distinct keys.", check: "Compare quality vs MHA at equal training budget." }],
      regularization: [{ name: "Uptraining", formula: "mean-pool MHA heads into groups, train ~5%", note: "Convert existing checkpoints to GQA." }, { name: "KV quantisation", formula: "FP8 / INT4 cache", note: "Orthogonal 2–4× saving." }, { name: "Cross-layer KV sharing", formula: "reuse caches across layers", note: "Another axis (e.g. YOCO, CLA)." }],
      hyperparameters: [{ name: "KV heads g", range: "1 - h", increasing: "Better quality, bigger cache.", strategy: "8 is the common choice for large models." }, { name: "latent d_c (MLA)", range: "256 - 1024", increasing: "Quality ↑, cache ↑.", strategy: "DeepSeek-V3 uses 512." }],
      metrics: ["KV bytes per token", "Tokens/s at long context", "Quality vs MHA baseline"],
      typicalUses: ["Serving efficiency"],
      diagnostics: ["Decode throughput falling sharply with context → cache-bandwidth bound; reduce KV size.", "OOM at large batch → compute KV memory before choosing batch."],
      advantages: ["Large memory and bandwidth savings", "More concurrent users per GPU", "Longer contexts on the same hardware"],
      limitations: [{ name: "MQA quality loss", note: "a single K/V head can bottleneck", fix: "GQA." }, { name: "MLA complexity", note: "RoPE does not commute with absorption", fix: "decoupled RoPE key, special kernels." }],
      pitfalls: [{ problem: "Ignoring KV cache when sizing GPUs", solution: "Weights may fit while the cache for your context and batch does not." }],
      workedExample: {
        setup: "Llama 3 70B: L = 80, 8 KV heads, d_h = 128, BF16, 128k context, batch 1.",
        steps: ["Per token: 2 × 80 × 8 × 128 × 2 B = 327,680 B ≈ 320 KB.", "× 131,072 tokens ≈ 40 GiB.", "With MHA (64 KV heads) it would be ≈ 320 GiB.", "With an FP8 cache: ≈ 20 GiB."],
        result: "≈ 40 GiB of KV cache for one 128k-token sequence",
      },
      quickRef: [{ name: "MHA", formula: "2Lhd_hb" }, { name: "GQA", formula: "2Lgd_hb" }, { name: "MQA", formula: "2Ld_hb" }, { name: "MLA", formula: "L(d_c+d_R)b" }],
      code: `# GQA in PyTorch: repeat each KV head for its group of query heads
k = k.repeat_interleave(n_q_heads // n_kv_heads, dim=1)   # (B, h_q, T, d)
v = v.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
# (PyTorch >= 2.5 also accepts enable_gqa=True without repeating)`,
      whyChain: [
        { q: "Why does KV size matter more than FLOPs at inference?", a: "Each decode step does little compute per byte: it multiplies one query by every cached key. GPUs are then limited by memory bandwidth, so time per token is roughly bytes read / bandwidth." },
        { q: "Why does MLA need a separate RoPE key?", a: "RoPE applies a position-dependent rotation between q and k, which would sit between W_UK and c and prevent absorbing W_UK into the query. DeepSeek adds a small separate key that carries RoPE." },
      ],
    },
    mount,
  });
})();
