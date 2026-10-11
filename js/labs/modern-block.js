(() => {
  const { ui, col, fmt, esc } = Lab;
  const silu = (x) => x / (1 + Math.exp(-x));
  const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x ** 3)));
  const relu = (x) => Math.max(0, x);
  const lnorm = (v) => { const m = v.reduce((a, b) => a + b, 0) / v.length; const s = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length + 1e-6); return { m, s, out: v.map((x) => (x - m) / s) }; };
  const rms = (v) => { const r = Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length + 1e-6); return { r, out: v.map((x) => x / r) }; };
  function buildFrames(P) {
    const R = LLM.rng(P.seed);
    const v = Array.from({ length: 8 }, (_, i) => +(R.randn() * 1.3 + (i === 2 ? 3 : 0) + 0.8).toFixed(2));
    const frames = [];
    frames.push({ phase: "overview", major: true, arch: [], title: "2017 block vs 2025 block", text: "The skeleton is unchanged (attention + MLP, residuals), but nearly every component was swapped for something cheaper or more stable. Llama, Qwen, DeepSeek, Mistral and Gemma all share most of these upgrades.", tex: "x\\leftarrow x+\\operatorname{Attn}(\\operatorname{RMSNorm}(x)),\\quad x\\leftarrow x+\\operatorname{SwiGLU}(\\operatorname{RMSNorm}(x))", st: { v: "overview", vec: v } });
    const L = lnorm(v);
    frames.push({ phase: "norm", major: true, title: `LayerNorm: subtract the mean (${fmt(L.m, 2)}), divide by the std (${fmt(L.s, 2)})`, text: "LayerNorm re-centres and re-scales each token's vector, then applies a learned gain γ and bias β. It keeps activations in a predictable range layer after layer.", tex: "\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sqrt{\\sigma^2+\\epsilon}}+\\beta", st: { v: "norm", vec: v, which: "ln" } });
    const Rm = rms(v);
    frames.push({ phase: "norm", title: `RMSNorm: skip the mean, divide by the root-mean-square (${fmt(Rm.r, 2)})`, text: "Zhang & Sennrich (2019): the re-centring turned out not to matter much. Dropping it (and β) saves compute and memory traffic with equal quality, so almost every modern LLM uses RMSNorm.", tex: "\\mathrm{RMSNorm}(x)=\\gamma\\odot\\frac{x}{\\sqrt{\\tfrac1d\\sum_ix_i^2+\\epsilon}}", st: { v: "norm", vec: v, which: "rms" } });
    frames.push({ phase: "act", major: true, title: "Activations: ReLU → GELU → SiLU", text: "ReLU has a hard kink and a dead zone. GELU (BERT, GPT-2/3) and SiLU/Swish are smooth and let small negative values through, which helps optimisation.", tex: "\\mathrm{GELU}(x)=x\\,\\Phi(x),\\quad \\mathrm{SiLU}(x)=x\\,\\sigma(x)", st: { v: "act" } });
    const xg = v.map((x) => x * 0.6), xu = v.map((x, i) => (i % 2 ? -x : x) * 0.5);
    frames.push({ phase: "act", title: "SwiGLU: a gated MLP with three matrices", text: "Shazeer (2020): split the up-projection into a gate path and a value path and multiply them element-wise. The gate decides, per hidden unit, how much of the value passes. To keep parameters equal, d_ff shrinks from 4d to ≈ 8d/3.", tex: "\\operatorname{SwiGLU}(x)=W_{\\text{down}}\\big(\\mathrm{SiLU}(xW_{\\text{gate}})\\odot xW_{\\text{up}}\\big)", st: { v: "swiglu", g: xg, u: xu } });
    frames.push({ phase: "place", major: true, title: "Norm placement: post-norm vs pre-norm", text: "Post-norm (2017) normalises after the residual add, so the signal and its gradient must pass through a LayerNorm at every layer: there is no clean identity path. Xiong et al. (2020) showed post-norm has very large gradients near the output at initialisation, so it needs a careful learning-rate warm-up. Pre-norm keeps an untouched residual 'highway' from input to output: gradients reach every layer directly, and deep stacks train with little or no warm-up.", tex: "\\text{post: }x\\leftarrow\\mathrm{LN}(x+f(x))\\qquad\\text{pre: }x\\leftarrow x+f(\\mathrm{LN}(x))", st: { v: "grad" } });
    frames.push({ phase: "place", title: "Extra stabilisers: QK-norm, no biases, z-loss, sandwich norms", text: "Large runs suffer loss spikes when attention logits grow. Normalising q and k before their dot product (QK-norm: OLMo 2, Qwen3, Gemma 3), removing bias terms, and small auxiliary losses keep training stable at scale.", tex: "s_{ij}=\\frac{\\mathrm{RMSNorm}(q_i)^\\top\\mathrm{RMSNorm}(k_j)}{\\sqrt{d_k}}", st: { v: "table" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "modern", fps: 0.6, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 340" role="img" aria-label="modern transformer block components"></svg>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "toy settings", html: ui.range("seed", "random vector seed", 1, 30, 1, 4) },
        { title: "MLP sizing", html: ui.range("d", "d_model", 512, 8192, 512, 4096) + ui.select("mlp", "MLP type", [["gelu", "GELU, d_ff = 4d (2 matrices)"], ["swiglu", "SwiGLU, d_ff = 8d/3 (3 matrices)"], ["swiglu35", "SwiGLU, d_ff = 3.5d (Llama 3 8B)"]], "swiglu") },
      ],
      phases: { overview: { label: "overview", color: 0 }, norm: { label: "normalisation", color: 4 }, act: { label: "activation", color: 5 }, place: { label: "stability", color: 3 } },
      panels: [{ id: "mlp", title: "MLP parameters per layer", html: `<div data-r="mlpcalc"></div>` }, { id: "tbl", title: "what changed, and who uses it", wide: true, html: `<table class="mini-table"><tr><th>component</th><th>2017 transformer / GPT-2</th><th>modern default</th><th>seen in</th></tr><tr><td>normalisation</td><td>LayerNorm (post → pre in GPT-2)</td><td>RMSNorm, pre-norm (+ QK-norm)</td><td>Llama, Qwen3, DeepSeek, Gemma 3, OLMo 2</td></tr><tr><td>positions</td><td>sinusoidal / learned absolute</td><td>RoPE (large base, YaRN)</td><td>almost all</td></tr><tr><td>MLP</td><td>ReLU / GELU, 4d</td><td>SwiGLU, ≈ 8d/3–3.5d; or MoE</td><td>Llama, Qwen, DeepSeek, Mistral</td></tr><tr><td>attention</td><td>MHA</td><td>GQA or MLA; sometimes hybrid linear layers</td><td>Llama 3 (GQA), DeepSeek (MLA), Qwen3.5 (hybrid)</td></tr><tr><td>biases</td><td>everywhere</td><td>mostly removed</td><td>Llama, PaLM</td></tr><tr><td>embeddings</td><td>tied</td><td>untied in large models, tied in small</td><td>Gemma (tied), Llama 3 (untied)</td></tr></table>` }],
      onFrame: render,
    });
    function calc() {
      const d = lab.val("d"), t = lab.val("mlp");
      const ff = t === "gelu" ? 4 * d : t === "swiglu" ? Math.round((8 * d) / 3 / 256) * 256 : 3.5 * d;
      const mats = t === "gelu" ? 2 : 3;
      const p = mats * d * ff;
      lab.R("mlpcalc").innerHTML = `<div class="kv"><span>d_ff</span><b>${LLM.fmtNum(ff)}</b><span>matrices</span><b>${mats} × (${LLM.fmtNum(d)} × ${LLM.fmtNum(ff)})</b><span>MLP params / layer</span><b>${LLM.fmtNum(p)}</b><span>vs attention (4d²)</span><b>${fmt(p / (4 * d * d), 2)}×</b></div><div class="note">8d/3 with three matrices ≈ 8d² parameters, the same as GELU's 4d with two.</div>`;
    }
    function rebuild(at = "start") { lab.load(buildFrames({ seed: lab.val("seed") }), { at, play: at === "start" }); calc(); }
    function bars(svg, vals, x0, y0, w, h, color, label, lo = -3, hi = 4) {
      const y = d3.scaleLinear().domain([lo, hi]).range([y0 + h, y0]);
      const bw = w / vals.length;
      svg.append("line").attr("x1", x0).attr("x2", x0 + w).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "var(--border)");
      vals.forEach((v, i) => { svg.append("rect").attr("x", x0 + i * bw + 2).attr("width", bw - 4).attr("y", Math.min(y(0), y(v))).attr("height", Math.max(0.5, Math.abs(y(v) - y(0)))).attr("rx", 2).attr("fill", color).attr("opacity", 0.85); svg.append("text").attr("x", x0 + i * bw + bw / 2).attr("y", v >= 0 ? y(v) - 3 : y(v) + 10).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "8.5px").text(v.toFixed(2)); });
      svg.append("text").attr("x", x0).attr("y", y0 - 6).attr("class", "lbl").text(label);
    }
    function render(f) {
      const st = f.st;
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      if (st.v === "overview") {
        const blk = (x, title, rows, color) => {
          svg.append("text").attr("x", x + 140).attr("y", 24).attr("text-anchor", "middle").attr("class", "lbl-strong").text(title);
          rows.forEach((r, i) => { const y = 300 - i * 38; svg.append("rect").attr("x", x + 40).attr("y", y).attr("width", 200).attr("height", 30).attr("rx", 6).attr("fill", r[1] ? `color-mix(in srgb, ${color} 22%, var(--bg-raised))` : "var(--bg-raised)").attr("stroke", r[1] ? color : "var(--border)"); svg.append("text").attr("x", x + 140).attr("y", y + 19).attr("text-anchor", "middle").attr("class", "lbl").text(r[0]); if (i) svg.append("line").attr("x1", x + 140).attr("x2", x + 140).attr("y1", y + 30).attr("y2", y + 38).attr("stroke", "var(--text-faint)"); });
        };
        blk(20, "2017 (post-norm)", [["token + sinusoidal pos", 0], ["multi-head attention", 0], ["⊕ then LayerNorm", 0], ["MLP: ReLU, 4d, biases", 0], ["⊕ then LayerNorm", 0], ["… × L", 0], ["unembed (tied)", 0]], "var(--series-2)");
        blk(380, "2025 (Llama / Qwen / DeepSeek style)", [["token embedding", 0], ["RMSNorm (pre)", 1], ["GQA/MLA + RoPE (+QK-norm)", 1], ["⊕ residual", 0], ["RMSNorm (pre)", 1], ["SwiGLU MLP or MoE, no bias", 1], ["⊕ … × L → RMSNorm → unembed", 0]], "var(--series-3)");
      } else if (st.v === "norm") {
        bars(svg, st.vec, 40, 50, 300, 230, "var(--series-1)", "input x (one token, 8 dims)");
        const out = st.which === "ln" ? lnorm(st.vec).out : rms(st.vec).out;
        bars(svg, out, 400, 50, 300, 230, st.which === "ln" ? "var(--series-4)" : "var(--series-3)", st.which === "ln" ? "LayerNorm(x): mean 0, std 1" : "RMSNorm(x): RMS 1, mean not removed");
        const m = st.vec.reduce((a, b) => a + b, 0) / st.vec.length;
        if (st.which === "ln") { const y = d3.scaleLinear().domain([-3, 4]).range([280, 50]); svg.append("line").attr("x1", 40).attr("x2", 340).attr("y1", y(m)).attr("y2", y(m)).attr("stroke", "var(--series-4)").attr("stroke-dasharray", "5 3"); svg.append("text").attr("x", 342).attr("y", y(m) + 3).attr("class", "lbl").text("μ"); }
        svg.append("text").attr("x", 360).attr("y", 325).attr("text-anchor", "middle").attr("class", "lbl").text(st.which === "ln" ? "2 reductions (mean, variance), learned γ and β" : "1 reduction (sum of squares), learned γ only");
      } else if (st.v === "act") {
        const x = d3.scaleLinear().domain([-4, 4]).range([60, 680]), y = d3.scaleLinear().domain([-1, 4]).range([310, 30]);
        svg.append("line").attr("x1", 60).attr("x2", 680).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "var(--border)");
        svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 30).attr("y2", 310).attr("stroke", "var(--border)");
        const xs = d3.range(-4, 4.01, 0.05);
        [[relu, "ReLU", 1], [gelu, "GELU", 4], [silu, "SiLU / Swish", 2]].forEach(([fn, name, c], i) => { svg.append("path").attr("d", d3.line().x((t) => x(t)).y((t) => y(fn(t)))(xs)).attr("fill", "none").attr("stroke", col(c)).attr("stroke-width", 2.4); svg.append("text").attr("x", 80).attr("y", 50 + i * 16).attr("fill", col(c)).style("font-size", "11px").style("font-family", "var(--mono)").text(name); });
        svg.append("text").attr("x", x(-2.2)).attr("y", y(-0.35)).attr("class", "lbl").text("smooth, small negative dip");
      } else if (st.v === "swiglu") {
        bars(svg, st.g, 30, 50, 200, 200, "var(--series-4)", "gate: x·W_gate", -3, 3);
        bars(svg, st.g.map(silu), 260, 50, 200, 200, "var(--series-5)", "SiLU(gate)", -3, 3);
        bars(svg, st.u, 490, 50, 200, 200, "var(--series-1)", "value: x·W_up", -3, 3);
        const prod = st.g.map((g, i) => silu(g) * st.u[i]);
        bars(svg, prod, 260, 280, 200, 40, "var(--series-3)", "", -3, 3);
        svg.append("text").attr("x", 470).attr("y", 300).attr("class", "lbl-strong").text("⊙ product → W_down");
      } else if (st.v === "grad") {
        const stack = (x0, title, pre) => {
          svg.append("text").attr("x", x0 + 130).attr("y", 22).attr("text-anchor", "middle").attr("class", "lbl-strong").text(title);
          const ys = [290, 220, 150, 80];
          svg.append("line").attr("x1", x0 + 40).attr("x2", x0 + 40).attr("y1", 330).attr("y2", 40).attr("stroke", pre ? "var(--series-3)" : "var(--text-faint)").attr("stroke-width", pre ? 5 : 2).attr("stroke-opacity", pre ? 0.8 : 0.6);
          ys.forEach((y, i) => {
            const fx = x0 + 150;
            if (pre) {
              svg.append("rect").attr("x", fx - 40).attr("y", y - 24).attr("width", 50).attr("height", 20).attr("rx", 4).attr("fill", "color-mix(in srgb, var(--series-4) 25%, var(--bg-raised))").attr("stroke", "var(--series-4)");
              svg.append("text").attr("x", fx - 15).attr("y", y - 10).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text("norm");
              svg.append("rect").attr("x", fx + 20).attr("y", y - 24).attr("width", 70).attr("height", 20).attr("rx", 4).attr("fill", "var(--bg-raised)").attr("stroke", "var(--border)");
              svg.append("text").attr("x", fx + 55).attr("y", y - 10).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text(i % 2 ? "MLP" : "attention");
              svg.append("path").attr("d", `M${x0 + 40},${y + 6} H${fx - 15} V${y - 4}`).attr("fill", "none").attr("stroke", "var(--text-faint)");
              svg.append("path").attr("d", `M${fx + 55},${y - 24} V${y - 34} H${x0 + 46}`).attr("fill", "none").attr("stroke", "var(--text-faint)");
              svg.append("circle").attr("cx", x0 + 40).attr("cy", y - 34).attr("r", 7).attr("fill", "var(--bg)").attr("stroke", "var(--series-3)").attr("stroke-width", 2);
              svg.append("text").attr("x", x0 + 40).attr("y", y - 30).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "10px").text("+");
            } else {
              svg.append("rect").attr("x", fx + 20).attr("y", y - 4).attr("width", 70).attr("height", 20).attr("rx", 4).attr("fill", "var(--bg-raised)").attr("stroke", "var(--border)");
              svg.append("text").attr("x", fx + 55).attr("y", y + 10).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text(i % 2 ? "MLP" : "attention");
              svg.append("path").attr("d", `M${x0 + 40},${y + 6} H${fx + 20}`).attr("fill", "none").attr("stroke", "var(--text-faint)");
              svg.append("path").attr("d", `M${fx + 55},${y - 4} V${y - 22} H${x0 + 46}`).attr("fill", "none").attr("stroke", "var(--text-faint)");
              svg.append("circle").attr("cx", x0 + 40).attr("cy", y - 22).attr("r", 7).attr("fill", "var(--bg)").attr("stroke", "var(--text-faint)");
              svg.append("text").attr("x", x0 + 40).attr("y", y - 18).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "10px").text("+");
              svg.append("rect").attr("x", x0 + 18).attr("y", y - 46).attr("width", 44).attr("height", 16).attr("rx", 4).attr("fill", "color-mix(in srgb, var(--series-2) 30%, var(--bg-raised))").attr("stroke", "var(--series-2)");
              svg.append("text").attr("x", x0 + 40).attr("y", y - 35).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text("norm");
            }
          });
          svg.append("text").attr("x", x0 + 130).attr("y", 338).attr("text-anchor", "middle").attr("class", "lbl").style("fill", pre ? "var(--series-3)" : "var(--series-2)").style("font-size", "9.5px").text(pre ? "clean residual highway for gradients" : "every path crosses a norm");
        };
        stack(10, "post-norm (2017)", false);
        stack(370, "pre-norm (GPT-2 onward)", true);
      } else {
        const items = [["QK-norm", "normalise q, k per head before the dot product", "OLMo 2, Qwen3, Gemma 3"], ["no biases", "drop bias vectors in linear layers", "PaLM, Llama"], ["z-loss", "penalise (log Z)² of the output softmax", "PaLM, OLMo"], ["sandwich / post+pre norm", "extra norm after each sublayer", "Gemma 2/3, OLMo 2"], ["logit soft-cap", "c·tanh(z/c) on logits", "Gemma 2"], ["gated attention", "sigmoid gate on attention output", "Qwen3-Next, Qwen3.5"]];
        items.forEach((it, i) => { const y = 30 + i * 48; svg.append("rect").attr("x", 30).attr("y", y).attr("width", 660).attr("height", 40).attr("rx", 6).attr("fill", "var(--bg-raised)").attr("stroke", "var(--border)"); svg.append("text").attr("x", 46).attr("y", y + 25).attr("class", "lbl-strong").text(it[0]); svg.append("text").attr("x", 230).attr("y", y + 25).attr("class", "lbl").text(it[1]); svg.append("text").attr("x", 676).attr("y", y + 25).attr("text-anchor", "end").attr("class", "lbl").style("fill", "var(--series-3)").text(it[2]); });
      }
      lab.readout(`<div class="kv"><span>RMSNorm ops / token</span><b>~3d</b><span>LayerNorm ops / token</span><b>~5d</b><span>SwiGLU matrices</span><b>3</b></div>`);
    }
    lab.watch(["seed"], () => rebuild("end"));
    lab.watch(["d", "mlp"], calc);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("modern-block", {
    traits: { stage: "model", year: "2023", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "RMSNorm", tex: "\\bar x=\\frac{x}{\\sqrt{\\tfrac1d\\lVert x\\rVert^2+\\epsilon}}\\odot\\gamma" },
      { name: "SwiGLU", tex: "\\operatorname{FFN}(x)=\\big(\\operatorname{SiLU}(xW_1)\\odot xW_3\\big)W_2" },
      { name: "SiLU", tex: "\\operatorname{SiLU}(x)=x\\,\\sigma(x)" },
      { name: "Pre-norm residual", tex: "x_{l+1}=x_l+F_l(\\operatorname{Norm}(x_l))" },
    ],
    complexity: { train: "\\approx\\text{same FLOPs as 2017 block at equal params}", predict: "-", memory: "-", note: "The upgrades are about stability and quality per FLOP, not asymptotic cost. RMSNorm saves a reduction; SwiGLU keeps parameters equal by shrinking d_ff." },
    history: [
      { year: "2016", text: "<b>Hendrycks & Gimpel</b>: GELU; <b>Ba et al.</b>: LayerNorm." },
      { year: "2017", text: "<b>Ramachandran et al.</b>: Swish (SiLU) found by search." },
      { year: "2019", text: "<b>Zhang & Sennrich</b>: RMSNorm. GPT-2 moves to pre-norm." },
      { year: "2020", text: "<b>Shazeer</b>: 'GLU Variants Improve Transformer' (SwiGLU); <b>Xiong et al.</b>: on layer normalization placement." },
      { year: "2022", text: "<b>PaLM</b> combines SwiGLU, no biases, parallel blocks, RoPE, MQA." },
      { year: "2023", text: "<b>Llama</b> popularises the RMSNorm + SwiGLU + RoPE recipe in open models; Llama 2 70B adds GQA." },
      { year: "2024-25", text: "QK-norm and extra norms spread (OLMo 2, Gemma 3, Qwen3); gated attention in Qwen3-Next." },
    ],
    libraries: [["PyTorch", "nn.RMSNorm(d)  # torch >= 2.4"], ["Hugging Face", "LlamaRMSNorm, LlamaMLP (gate_proj, up_proj, down_proj)"], ["nanoGPT / litgpt", "minimal readable implementations"]],
    related: [{ id: "transformer-block", why: "the 2017 baseline" }, { id: "moe", why: "replacing the MLP with experts" }, { id: "gqa-mla", why: "the attention upgrade" }, { id: "positional-encoding", why: "RoPE" }],
  });

  MLApp.register({
    id: "modern-block",
    name: "Modern LLM Block: RMSNorm, SwiGLU, Pre-norm",
    category: "Modern Architecture & Training",
    tagline: "what changed since 2017, and why",
    description: "Compare the 2017 transformer block with today's Llama/Qwen/DeepSeek-style block. Step through LayerNorm vs RMSNorm on a real vector, ReLU vs GELU vs SiLU, the SwiGLU gate, and why moving the norm inside the residual branch (pre-norm) keeps deep stacks trainable.",
    info: {
      type: "Architecture - the set of component upgrades shared by most 2023–2026 LLMs.",
      scenario: "Reading any modern model card or config.json: rms_norm_eps, hidden_act: silu, intermediate_size, num_key_value_heads, rope_theta all refer to these choices.",
      inputs: "Residual stream vectors.",
      output: "Same interface as the classic block, with better stability and quality per FLOP.",
      intuition: {
        definition: "Scaling transformers to hundreds of layers and trillions of tokens exposed weaknesses: post-norm gradients, expensive normalisation, kinked activations, unstable attention logits. Each was fixed by a small, local substitution, and the substitutions stuck because they are cheap and reliable.",
        steps: ["Normalise before each sublayer (pre-norm) with RMSNorm.", "Use RoPE inside attention; GQA/MLA for cheaper KV.", "Replace the GELU MLP with SwiGLU (or MoE).", "Remove biases; add QK-norm or z-loss for stability.", "Keep residual adds untouched."],
        applications: ["Llama 2/3/4", "Qwen2.5/3/3.5", "DeepSeek V2/V3/V4", "Mistral, Gemma, OLMo"],
      },
      math: [
        { title: "RMSNorm", formula: "x / RMS(x) · γ", note: "No mean subtraction, no β." },
        { title: "SwiGLU", formula: "W₂(SiLU(W₁x) ⊙ W₃x)", note: "Gate × value; three matrices." },
        { title: "Equal-parameter width", formula: "3·d·(8d/3) = 8d² = 2·d·4d", note: "Why d_ff ≈ 2.67d for SwiGLU." },
        { title: "Pre-norm", formula: "x + F(Norm(x))", note: "Identity path keeps ∂x_L/∂x_l ≈ I + small terms." },
        { title: "QK-norm", formula: "Norm(q)·Norm(k)", note: "Bounds attention logits." },
      ],
      pipeline: [{ label: "RMSNorm" }, { label: "GQA + RoPE" }, { label: "⊕" }, { label: "RMSNorm" }, { label: "SwiGLU / MoE" }, { label: "⊕", accent: "green" }],
      decisionFunction: { text: "h ← h + Attn(RMSNorm(h));  h ← h + SwiGLU(RMSNorm(h))", mechanism: "Same residual-stream design; every sublayer sees a normalised input and writes an additive update." },
      assumptions: [{ name: "Gains are empirical", why: "Most choices were validated by ablations, not theory.", check: "Re-ablate at your scale if deviating." }],
      regularization: [{ name: "Parallel attention + MLP", formula: "x + Attn(N x) + MLP(N x)", note: "GPT-J, PaLM; faster on TPUs." }, { name: "DeepNorm", formula: "x·α + F(x) with scaled init", note: "Stabilises very deep post-norm models." }, { name: "mHC (DeepSeek V4)", formula: "manifold-constrained hyper-connections", note: "Generalised, learnable residual connections across layers." }],
      hyperparameters: [{ name: "intermediate_size", range: "2.67d - 4d", increasing: "More MLP capacity.", strategy: "Llama 3 8B: 14,336 for d = 4,096 (3.5d)." }, { name: "rms_norm_eps", range: "1e-6 - 1e-5", increasing: "-", strategy: "Copy from the reference config." }],
      metrics: ["Loss vs compute (quality per FLOP)", "Loss spikes per run", "Gradient norm by layer"],
      typicalUses: ["Designing or reading LLM architectures"],
      diagnostics: ["Gradient norm collapsing toward early layers → post-norm-style instability.", "Loss spikes with large attention logits → add QK-norm, lower LR."],
      advantages: ["Stable training at depth", "Fewer FLOPs and parameters wasted", "Shared recipe simplifies tooling"],
      limitations: [{ name: "Pre-norm representation drift", note: "residual norm grows with depth", fix: "extra norms, scaled init." }, { name: "SwiGLU needs 3 matmuls", note: "more kernel launches", fix: "fused kernels." }],
      pitfalls: [{ problem: "Loading weights into a model with a different MLP layout", solution: "gate/up/down naming and order differ across codebases." }],
      workedExample: {
        setup: "x = (2, 0, −2, 4).",
        steps: ["LayerNorm: mean 1, centred (1, −1, −3, 3), std √5 ≈ 2.236 → (0.45, −0.45, −1.34, 1.34).", "RMSNorm: RMS = √((4 + 0 + 4 + 16)/4) = √6 ≈ 2.449 → (0.82, 0, −0.82, 1.63).", "RMSNorm keeps the mean offset; the next linear layer can absorb it."],
        result: "LN: (0.45, −0.45, −1.34, 1.34); RMS: (0.82, 0, −0.82, 1.63)",
      },
      quickRef: [{ name: "RMSNorm", formula: "x/RMS(x)·γ" }, { name: "SwiGLU", formula: "W₂(SiLU(W₁x)⊙W₃x)" }, { name: "d_ff", formula: "≈ 8d/3" }],
      code: `class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6): super().__init__(); self.g = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x): return self.g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__(); self.gate, self.up, self.down = nn.Linear(d, ff, False), nn.Linear(d, ff, False), nn.Linear(ff, d, False)
    def forward(self, x): return self.down(F.silu(self.gate(x)) * self.up(x))`,
      whyChain: [
        { q: "Why does gating help MLPs?", a: "A multiplicative gate lets each hidden unit's contribution depend on the input in a second, independent way, a richer function class at the same parameter count. Empirically SwiGLU lowers perplexity across scales." },
        { q: "Why remove biases?", a: "With normalisation everywhere they add little, cost memory and can hurt stability; removing them simplifies sharding and quantisation." },
      ],
    },
    mount,
  });
})();
