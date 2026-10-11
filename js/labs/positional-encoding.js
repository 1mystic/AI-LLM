(() => {
  const { ui, col, fmt, esc } = Lab;
  const sinPE = (p, d, base) => Array.from({ length: d }, (_, i) => { const k = Math.floor(i / 2); const f = 1 / Math.pow(base, (2 * k) / d); return i % 2 ? Math.cos(p * f) : Math.sin(p * f); });
  const theta = (k, d, base) => 1 / Math.pow(base, (2 * k) / d);
  const rot = (v, a) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
  // RoPE-style score between a fixed q and k (all pairs equal) at positions m, n
  function ropeScore(m, n, d, base, scaleFn) {
    let s = 0;
    for (let k = 0; k < d / 2; k++) { const th = scaleFn(k); s += Math.cos((m - n) * th); }
    return s / (d / 2);
  }
  function scaling(method, d, base, Ltrain, Ltarget) {
    const s = Math.max(1, Ltarget / Ltrain);
    if (method === "none" || s === 1) return (k) => theta(k, d, base);
    if (method === "pi") return (k) => theta(k, d, base) / s;
    if (method === "ntk") { const b2 = base * Math.pow(s, d / (d - 2)); return (k) => theta(k, d, b2); }
    // YaRN-style ramp: interpolate low frequencies, keep high frequencies
    return (k) => {
      const th = theta(k, d, base), wl = (2 * Math.PI) / th;
      const r = Ltrain / wl; // rotations within training context
      const alpha = 1, beta = 32;
      const g = r < alpha ? 0 : r > beta ? 1 : (r - alpha) / (beta - alpha);
      return (1 - g) * (th / s) + g * th;
    };
  }

  function buildFrames(P) {
    const { d, base, T, Ltrain, Ltarget, method } = P;
    const frames = [];
    frames.push({ phase: "why", major: true, title: "Attention alone cannot tell word order", text: "Self-attention compares every token with every other token through dot products. Shuffle the input and the outputs are shuffled the same way: “dog bites man” and “man bites dog” contain the same information. Position must be injected.", tex: "\\operatorname{Attn}(\\Pi X)=\\Pi\\,\\operatorname{Attn}(X)\\quad\\text{(permutation equivariance)}", st: { v: "perm" } });
    frames.push({ phase: "sin", major: true, title: `Sinusoidal encodings (2017): ${d} dimensions × ${T} positions`, text: "Each pair of dimensions is a sine/cosine at its own frequency, from fast (left) to very slow (right), like the hands of a clock. Every position gets a unique pattern, and the vector is simply added to the token embedding.", tex: "PE_{p,2k}=\\sin\\!\\Big(\\frac{p}{b^{2k/d}}\\Big),\\quad PE_{p,2k+1}=\\cos\\!\\Big(\\frac{p}{b^{2k/d}}\\Big)", st: { v: "heat" } });
    frames.push({ phase: "sin", title: "Similarity between encodings depends on distance", text: "The dot product PE(p)·PE(q) depends only on p − q and falls off with distance, so the model can learn relative-position patterns. But the information is mixed into the token embedding and has to survive every layer.", tex: "PE_p\\cdot PE_q=\\sum_k\\cos\\big((p-q)\\,\\theta_k\\big)", st: { v: "simdist" } });
    for (let m = 0; m <= 6; m++) frames.push({ phase: "rope", major: m === 0, title: m === 0 ? "RoPE: rotate queries and keys instead of adding a vector" : `RoPE at position m = ${m}: each 2-D pair rotates by m·θ_k`, text: m === 0 ? "Rotary embeddings (Su et al., 2021; used by Llama, Qwen, DeepSeek, Mistral…) split q and k into 2-D pairs and rotate pair k by angle m·θ_k, where m is the token's position. Nothing is added to the embedding." : m < 3 ? "Fast pairs (left) spin quickly and resolve nearby positions; slow pairs (right) barely move and carry long-range information." : "Because both q and k are rotated, their dot product only sees the angle difference (m − n)·θ_k: relative position for free.", tex: m === 0 ? "\\tilde q_m=R_{\\Theta,m}\\,q_m,\\quad R=\\operatorname{diag}\\!\\left(\\begin{smallmatrix}\\cos m\\theta_k&-\\sin m\\theta_k\\\\\\sin m\\theta_k&\\cos m\\theta_k\\end{smallmatrix}\\right)" : "\\tilde q_m^\\top\\tilde k_n=q_m^\\top R_{\\Theta,\\,n-m}\\,k_n", st: { v: "rope", m } });
    frames.push({ phase: "rope", title: "RoPE scores decay (roughly) with relative distance", text: "For identical q and k, the score averages cos((m − n)θ_k) over frequencies: high nearby, oscillating and shrinking further away, a soft locality prior.", tex: "s(m-n)=\\tfrac{2}{d}\\sum_k\\cos\\big((m-n)\\theta_k\\big)", st: { v: "ropescore" } });
    frames.push({ phase: "alibi", major: true, title: "ALiBi: no embedding at all, just a distance penalty", text: "Attention with Linear Biases (Press et al., 2022; BLOOM, MPT) subtracts m_h·|i − j| from each attention score, with a different slope per head. Steep heads look locally, shallow heads look far. It extrapolates to longer inputs gracefully.", tex: "s_{ij}=q_i^\\top k_j-m_h\\,(i-j),\\quad m_h=2^{-8h/H}", st: { v: "alibi" } });
    frames.push({ phase: "long", major: true, title: `Extending context: trained on ${Ltrain}, asked for ${Ltarget}`, text: "Past the training length, slow RoPE pairs reach angles they never saw. Each bar shows how far pair k rotates over the training window (grey) versus the target window (colour). Bars that exceed the grey line are out of distribution.", tex: "\\text{max angle}_k=L\\,\\theta_k", st: { v: "long", method: "none" } });
    frames.push({ phase: "long", title: `Fix with ${{ pi: "position interpolation (PI)", ntk: "NTK-aware base scaling", yarn: "YaRN (per-frequency ramp)", none: "no scaling" }[method]}`, text: method === "pi" ? "PI divides every position by s = L_target/L_train: all angles fit, but fast pairs lose resolution (neighbouring tokens look more alike). Needs a short fine-tune." : method === "ntk" ? "NTK-aware scaling raises the base b, slowing the low frequencies a lot and the high frequencies barely, preserving local resolution. Works even without fine-tuning." : method === "yarn" ? "YaRN interpolates only the slow pairs that would go out of range, leaves fast pairs alone, and adds an attention temperature. Qwen3.5 uses YaRN to stretch 262k native context to ~1M." : "Without scaling, perplexity explodes beyond the training length.", tex: method === "pi" ? "\\theta_k'=\\theta_k/s" : method === "ntk" ? "b'=b\\,s^{d/(d-2)}" : method === "yarn" ? "\\theta_k'=(1-\\gamma_k)\\,\\theta_k/s+\\gamma_k\\,\\theta_k" : "\\theta_k'=\\theta_k", st: { v: "long", method } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "pe", fps: 1,
      plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 360" role="img" aria-label="positional encoding visual"></svg>`,
      legend: ui.legend([["var(--series-1)", "positive"], ["var(--series-2)", "negative"], ["var(--series-3)", "query / key pair"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "encoding", html: ui.range("d", "head dimension d", 8, 64, 8, 32) + ui.select("base", "RoPE / sinusoid base b", [[100, "100"], [10000, "10,000 (original)"], [500000, "500,000 (Llama 3)"], [1000000, "1,000,000"]], 10000) + ui.range("T", "positions shown", 16, 128, 8, 64) },
        { title: "long context", html: ui.select("Ltrain", "trained context", [[2048, "2k"], [4096, "4k"], [8192, "8k"], [32768, "32k"]], 4096) + ui.select("Ltarget", "target context", [[8192, "8k"], [16384, "16k"], [32768, "32k"], [131072, "128k"]], 32768) + ui.select("method", "scaling method", [["pi", "position interpolation"], ["ntk", "NTK-aware"], ["yarn", "YaRN"], ["none", "none"]], "yarn") },
      ],
      phases: { why: { label: "why", color: 1 }, sin: { label: "sinusoidal", color: 0 }, rope: { label: "RoPE", color: 2 }, alibi: { label: "ALiBi", color: 4 }, long: { label: "long context", color: 3 } },
      panels: [{ id: "cmp", title: "comparison", wide: true, html: `<table class="mini-table"><tr><th>method</th><th>where</th><th>relative?</th><th>extrapolates</th><th>used by</th></tr><tr><td>learned absolute</td><td>added to input</td><td>no</td><td>no</td><td>GPT-2, BERT</td></tr><tr><td>sinusoidal</td><td>added to input</td><td>implicitly</td><td>poorly</td><td>2017 transformer</td></tr><tr><td>RoPE</td><td>rotates q, k</td><td>yes</td><td>with scaling</td><td>Llama, Qwen, DeepSeek, Mistral</td></tr><tr><td>ALiBi</td><td>bias on scores</td><td>yes</td><td>well</td><td>BLOOM, MPT</td></tr><tr><td>NoPE</td><td>none (causal mask only)</td><td>implicit</td><td>mixed</td><td>some layers of recent hybrids</td></tr></table>` }],
      onFrame: render,
    });
    const P = () => ({ d: lab.val("d"), base: +lab.val("base"), T: lab.val("T"), Ltrain: +lab.val("Ltrain"), Ltarget: +lab.val("Ltarget"), method: lab.val("method") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function heat(svg, M, x0, y0, w, h, colorFn) {
      const R = M.length, C = M[0].length, cw = w / C, ch = h / R;
      const g = svg.append("g");
      M.forEach((row, i) => row.forEach((v, j) => g.append("rect").attr("x", x0 + j * cw).attr("y", y0 + i * ch).attr("width", cw + 0.3).attr("height", ch + 0.3).attr("fill", colorFn(v))));
    }
    const div = (v) => { const P_ = Lab.palRGB(); const t = Lab.clamp(v, -1, 1); const c = t < 0 ? P_[1] : P_[0]; return `rgba(${c[0]},${c[1]},${c[2]},${Math.abs(t) * 0.9 + 0.04})`; };
    function render(f) {
      const p = P(), st = f.st;
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      if (st.v === "perm") {
        const A = ["dog", "bites", "man"], B = ["man", "bites", "dog"];
        [[A, 60], [B, 210]].forEach(([toks, y], r) => {
          svg.append("text").attr("x", 30).attr("y", y - 18).attr("class", "lbl").text(r ? "shuffled input" : "input");
          toks.forEach((t, i) => { svg.append("rect").attr("x", 30 + i * 96).attr("y", y).attr("width", 86).attr("height", 30).attr("rx", 6).attr("fill", "var(--bg-raised)").attr("stroke", "var(--border)"); svg.append("text").attr("x", 73 + i * 96).attr("y", y + 20).attr("text-anchor", "middle").attr("class", "lbl-strong").text(t); });
          svg.append("text").attr("x", 340).attr("y", y + 20).attr("class", "lbl").text("→ attention →");
          toks.forEach((t, i) => { svg.append("rect").attr("x", 450 + i * 86).attr("y", y).attr("width", 78).attr("height", 30).attr("rx", 6).attr("fill", `color-mix(in srgb, ${col(["dog", "bites", "man"].indexOf(t))} 30%, var(--bg-raised))`).attr("stroke", "var(--border)"); svg.append("text").attr("x", 489 + i * 86).attr("y", y + 20).attr("text-anchor", "middle").attr("class", "lbl").text(`out(${t})`); });
        });
        svg.append("text").attr("x", 360).attr("y", 320).attr("text-anchor", "middle").attr("class", "lbl").text("same per-token outputs, just reordered: without positions, word order is invisible");
      } else if (st.v === "heat") {
        const M = Array.from({ length: p.T }, (_, i) => sinPE(i, p.d, p.base));
        svg.append("text").attr("x", 60).attr("y", 18).attr("class", "lbl").text("dimension → (fast … slow)");
        svg.append("text").attr("x", 22).attr("y", 190).attr("class", "lbl").attr("transform", "rotate(-90 22 190)").text("position ↓");
        heat(svg, M, 60, 26, 620, 320, div);
      } else if (st.v === "simdist") {
        const P0 = sinPE(Math.floor(p.T / 2), p.d, p.base);
        const xs = d3.range(0, p.T);
        const sc = xs.map((q) => LLM.dot(P0, sinPE(q, p.d, p.base)) / (p.d / 2));
        const x = d3.scaleLinear().domain([0, p.T - 1]).range([60, 690]), y = d3.scaleLinear().domain([-1, 1]).range([320, 30]);
        svg.append("line").attr("x1", 60).attr("x2", 690).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "var(--border)");
        svg.append("path").attr("d", d3.line().x((d, i) => x(i)).y((d) => y(d))(sc)).attr("fill", "none").attr("stroke", col(0)).attr("stroke-width", 2);
        svg.append("line").attr("x1", x(p.T / 2)).attr("x2", x(p.T / 2)).attr("y1", 30).attr("y2", 320).attr("stroke", "var(--series-3)").attr("stroke-dasharray", "4 3");
        svg.append("text").attr("x", x(p.T / 2) + 6).attr("y", 44).attr("class", "lbl").text(`reference position ${Math.floor(p.T / 2)}`);
        svg.append("text").attr("x", 690).attr("y", 344).attr("text-anchor", "end").attr("class", "lbl").text("other position q →");
        svg.append("text").attr("x", 64).attr("y", 24).attr("class", "lbl").text("normalised PE(p) · PE(q)");
      } else if (st.v === "rope") {
        const nPairs = Math.min(6, p.d / 2);
        const ks = Array.from({ length: nPairs }, (_, i) => Math.round((i * (p.d / 2 - 1)) / Math.max(1, nPairs - 1)));
        ks.forEach((k, i) => {
          const cx = 70 + i * 116, cy = 150, R = 46;
          const th = theta(k, p.d, p.base);
          svg.append("circle").attr("cx", cx).attr("cy", cy).attr("r", R).attr("fill", "none").attr("stroke", "var(--border)");
          for (let mm = 0; mm < st.m; mm++) { const a = mm * th; svg.append("line").attr("x1", cx).attr("y1", cy).attr("x2", cx + R * Math.cos(a)).attr("y2", cy - R * Math.sin(a)).attr("stroke", "var(--text-faint)").attr("stroke-opacity", 0.25); }
          const a = st.m * th;
          svg.append("line").attr("x1", cx).attr("y1", cy).attr("x2", cx + R * Math.cos(a)).attr("y2", cy - R * Math.sin(a)).attr("stroke", "var(--series-3)").attr("stroke-width", 3).attr("stroke-linecap", "round");
          svg.append("text").attr("x", cx).attr("y", cy + R + 18).attr("text-anchor", "middle").attr("class", "lbl").text(`pair k=${k}`);
          svg.append("text").attr("x", cx).attr("y", cy + R + 31).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text(`θ=${th < 0.01 ? th.toExponential(1) : th.toFixed(3)}`);
          svg.append("text").attr("x", cx).attr("y", cy + R + 44).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text(`angle ${((a * 180) / Math.PI % 360).toFixed(0)}°`);
        });
        svg.append("text").attr("x", 360).attr("y", 40).attr("text-anchor", "middle").attr("class", "lbl-strong").text(`token at position m = ${st.m}`);
        svg.append("text").attr("x", 360).attr("y", 330).attr("text-anchor", "middle").attr("class", "lbl").text("faint spokes: earlier positions · one 2-D pair per circle, frequencies θ_k = b^(−2k/d)");
      } else if (st.v === "ropescore") {
        const fn = (k) => theta(k, p.d, p.base);
        const D = 256, xs = d3.range(0, D);
        const sc = xs.map((r) => ropeScore(r, 0, p.d, p.base, fn));
        const x = d3.scaleLinear().domain([0, D - 1]).range([60, 690]), y = d3.scaleLinear().domain([-0.4, 1]).range([320, 30]);
        svg.append("line").attr("x1", 60).attr("x2", 690).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "var(--border)");
        svg.append("path").attr("d", d3.line().x((d, i) => x(i)).y((d) => y(d))(sc)).attr("fill", "none").attr("stroke", col(2)).attr("stroke-width", 2);
        svg.append("text").attr("x", 690).attr("y", 344).attr("text-anchor", "end").attr("class", "lbl").text("relative distance m − n →");
        svg.append("text").attr("x", 64).attr("y", 24).attr("class", "lbl").text("score of identical q, k vs distance");
      } else if (st.v === "alibi") {
        const H = 4, N = 16;
        for (let h = 0; h < H; h++) {
          const slope = Math.pow(2, (-8 * (h + 1)) / H);
          const M = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (j > i ? NaN : -slope * (i - j))));
          const x0 = 20 + h * 176;
          svg.append("text").attr("x", x0 + 80).attr("y", 30).attr("text-anchor", "middle").attr("class", "lbl").text(`head ${h + 1} · slope ${slope.toFixed(3)}`);
          heat(svg, M, x0, 40, 160, 160, (v) => (isNaN(v) ? "var(--bg-inset)" : div(Math.max(-1, v / 4))));
          const xs = d3.range(0, 40), sx = d3.scaleLinear().domain([0, 39]).range([x0, x0 + 160]), sy = d3.scaleLinear().domain([-8, 0]).range([330, 230]);
          svg.append("path").attr("d", d3.line().x((d) => sx(d)).y((d) => sy(Math.max(-8, -slope * d)))(xs)).attr("fill", "none").attr("stroke", col(4)).attr("stroke-width", 2);
          svg.append("line").attr("x1", x0).attr("x2", x0 + 160).attr("y1", 330).attr("y2", 330).attr("stroke", "var(--border)");
        }
        svg.append("text").attr("x", 360).attr("y", 220).attr("text-anchor", "middle").attr("class", "lbl").text("bias added to attention score vs distance i − j (causal: future masked)");
      } else if (st.v === "long") {
        const kk = p.d / 2, fn0 = (k) => theta(k, p.d, p.base), fn = scaling(st.method, p.d, p.base, p.Ltrain, p.Ltarget);
        const bw = 640 / kk;
        const lg = (v) => Math.log10(Math.max(1e-3, v));
        const y = d3.scaleLinear().domain([-1, 7]).range([310, 40]);
        for (let k = 0; k < kk; k++) {
          const tr = lg(p.Ltrain * fn0(k)), tg = lg(p.Ltarget * fn(k));
          const x = 50 + k * bw;
          const ood = p.Ltarget * fn(k) > p.Ltrain * fn0(k) * 1.0001 && p.Ltrain * fn0(k) < 2 * Math.PI;
          svg.append("rect").attr("x", x + 1).attr("y", y(tg)).attr("width", bw - 2).attr("height", Math.max(0.5, y(-1) - y(tg))).attr("fill", ood ? "var(--series-2)" : "var(--series-3)").attr("opacity", 0.75);
          svg.append("line").attr("x1", x).attr("x2", x + bw).attr("y1", y(tr)).attr("y2", y(tr)).attr("stroke", "var(--text)").attr("stroke-width", 2);
        }
        svg.append("line").attr("x1", 50).attr("x2", 690).attr("y1", y(Math.log10(2 * Math.PI))).attr("y2", y(Math.log10(2 * Math.PI))).attr("stroke", "var(--series-4)").attr("stroke-dasharray", "5 4");
        svg.append("text").attr("x", 688).attr("y", y(Math.log10(2 * Math.PI)) - 5).attr("text-anchor", "end").attr("class", "lbl").text("one full turn (2π)");
        [0, 2, 4, 6].forEach((t) => svg.append("text").attr("x", 44).attr("y", y(t) + 3).attr("text-anchor", "end").attr("class", "lbl").text("10^" + t));
        svg.append("text").attr("x", 50).attr("y", 30).attr("class", "lbl").text("total rotation (radians, log) per pair  ·  — trained range  ·  bar = target range (red = never seen)");
        svg.append("text").attr("x", 690).attr("y", 340).attr("text-anchor", "end").attr("class", "lbl").text("pair k → (fast … slow)");
      }
      const s = Math.max(1, p.Ltarget / p.Ltrain);
      lab.readout(`<div class="kv"><span>head dim d</span><b>${p.d}</b><span>fastest wavelength</span><b>${fmt(2 * Math.PI, 2)} tokens</b><span>slowest wavelength</span><b>${LLM.fmtNum((2 * Math.PI) / theta(p.d / 2 - 1, p.d, p.base))} tokens</b><span>extension factor s</span><b>${s}×</b></div>`);
    }
    lab.watch(["d", "base", "T", "Ltrain", "Ltarget", "method"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("positional-encoding", {
    traits: { stage: "model", year: "2021", level: 2, math: 3, prod: 3, trend: false },
    tex: [
      { name: "Sinusoidal", tex: "PE_{p,2k}=\\sin(p\\,\\theta_k),\\ PE_{p,2k+1}=\\cos(p\\,\\theta_k),\\ \\theta_k=b^{-2k/d}" },
      { name: "RoPE relative property", tex: "\\langle R_m q,\\,R_n k\\rangle=\\langle q,\\,R_{n-m}k\\rangle" },
      { name: "ALiBi", tex: "\\operatorname{softmax}\\big(q_iK^\\top-m_h\\,[i-1,\\dots,1,0]\\big)" },
      { name: "Position interpolation", tex: "f'(x,m)=f\\big(x,\\,m\\,L/L'\\big)" },
      { name: "NTK-aware base", tex: "b'=b\\cdot s^{d/(d-2)}" },
    ],
    complexity: { train: "O(Td)", predict: "O(d)\\text{ per token}", memory: "O(1)\\text{ (no parameters)}", note: "RoPE and sinusoidal encodings are parameter-free and cheap; RoPE is applied to q and k in every attention layer and is fused into attention kernels." },
    history: [
      { year: "2017", text: "<b>Vaswani et al.</b>: sinusoidal absolute encodings (and learned ones perform about the same)." },
      { year: "2018", text: "<b>Shaw et al.</b>: relative position representations; GPT and BERT use learned absolute positions." },
      { year: "2019", text: "<b>Transformer-XL</b> and <b>T5</b> (bucketed relative bias)." },
      { year: "2021", text: "<b>Su et al.</b>: RoFormer introduces rotary position embedding (RoPE)." },
      { year: "2022", text: "<b>Press, Smith & Lewis</b>: ALiBi, 'train short, test long'." },
      { year: "2023", text: "<b>Chen et al.</b> (Meta): position interpolation; community 'NTK-aware' scaling; <b>Peng et al.</b>: YaRN." },
      { year: "2024-26", text: "Large RoPE bases (Llama 3: 500k) and YaRN-style extension become standard for 128k–1M contexts; some hybrids use no positional encoding in certain layers." },
    ],
    libraries: [["Hugging Face", "config.rope_scaling = {'rope_type': 'yarn', 'factor': 4.0, 'original_max_position_embeddings': 32768}"], ["PyTorch", "torchtune.modules.RotaryPositionalEmbeddings(dim, max_seq_len)"], ["vLLM", "--rope-scaling '{\"rope_type\":\"yarn\",\"factor\":4}'"]],
    related: [{ id: "multi-head-attention", why: "where RoPE is applied" }, { id: "efficient-attention", why: "other long-context tricks" }, { id: "embeddings", why: "sinusoidal PE is added to these" }, { id: "context-engineering", why: "using long context well" }],
  });

  MLApp.register({
    id: "positional-encoding",
    name: "Positional Encodings & RoPE",
    category: "Embeddings",
    tagline: "sinusoids, rotations, ALiBi, YaRN",
    description: "Why attention needs position information, then four answers: sinusoidal encodings, rotary embeddings (watch 2-D pairs rotate at different speeds), ALiBi distance penalties, and how PI, NTK scaling and YaRN stretch a model trained on 4k tokens to 32k or more.",
    info: {
      type: "Architecture component - injects token order into a permutation-equivariant attention mechanism.",
      scenario: "Every transformer. Modern decoder LLMs almost all use RoPE with a large base, plus a scaling method (YaRN/NTK) to extend context after pre-training.",
      inputs: "Token positions (integers) and the query/key (or input) vectors.",
      output: "Position-aware vectors or attention scores.",
      intuition: {
        definition: "Attention compares tokens by content only. Positional encodings make the comparison depend on where tokens are. Absolute schemes stamp each position with a vector; RoPE rotates queries and keys so their dot product depends on relative distance; ALiBi simply penalises far-away tokens.",
        steps: ["Choose frequencies θ_k = b^(−2k/d) from fast to slow.", "Sinusoidal: add sin/cos(pθ_k) to the embedding.", "RoPE: rotate each 2-D pair of q and k by pθ_k.", "ALiBi: subtract slope × distance from scores.", "For longer contexts, rescale positions or frequencies (PI / NTK / YaRN)."],
        applications: ["Llama, Qwen, DeepSeek, Mistral, Gemma (RoPE)", "BLOOM, MPT (ALiBi)", "GPT-2, BERT (learned absolute)", "Context extension to 128k–1M tokens"],
      },
      math: [
        { title: "Frequencies", formula: "θ_k = b^(−2k/d),  k = 0 … d/2 − 1", note: "Wavelengths range from 2π tokens to ~2π·b tokens." },
        { title: "RoPE rotation", formula: "(q₂ₖ, q₂ₖ₊₁) ← rotate by m·θ_k", note: "Equivalent to multiplying complex numbers q·e^{imθ}." },
        { title: "Relative property", formula: "(R_m q)ᵀ(R_n k) = qᵀR_{n−m}k", note: "Scores depend on content and relative offset only." },
        { title: "ALiBi", formula: "s_ij − m_h (i − j)", note: "Geometric slopes per head; no parameters." },
        { title: "Interpolation", formula: "m → m / s", note: "Fit a longer sequence into the trained angle range." },
        { title: "NTK / YaRN", formula: "change b, or ramp per frequency", note: "Keep fast (local) frequencies intact, stretch slow ones." },
      ],
      pipeline: [{ label: "positions" }, { label: "θ_k" }, { label: "rotate q, k" }, { label: "q·k scores" }, { label: "softmax", accent: "green" }],
      decisionFunction: { text: "score(m, n) = Σ_k Re[q_k k̄_k e^{i(m−n)θ_k}]", mechanism: "Each frequency contributes a cosine of the relative offset; fast frequencies detect adjacency, slow ones encode coarse distance." },
      assumptions: [{ name: "Positions seen in training", why: "Angles beyond the trained range are out of distribution.", check: "Evaluate perplexity and needle tests beyond the training length." }],
      regularization: [{ name: "Partial RoPE", formula: "rotate only part of the head dim", note: "DeepSeek MLA uses a decoupled RoPE key; Qwen3.5's gated attention rotates 64 of 256 dims." }, { name: "Large base", formula: "b = 500k – 1M+", note: "Slower lowest frequency for long context." }, { name: "NoPE layers", formula: "no encoding", note: "Causal masking alone leaks position; used in some layers of hybrid models." }],
      hyperparameters: [{ name: "base b", range: "10k - 10M", increasing: "Longer wavelengths; better long-range, slightly worse local resolution.", strategy: "Increase with target context." }, { name: "scaling factor s", range: "1 - 32", increasing: "Longer context, more distortion.", strategy: "s = target/trained; fine-tune briefly after." }, { name: "method", range: "PI / NTK / YaRN", increasing: "-", strategy: "YaRN is the common default today." }],
      metrics: ["Perplexity vs position", "Needle-in-a-haystack retrieval", "RULER / long-context benchmarks"],
      typicalUses: ["Every transformer layer", "Context extension fine-tunes"],
      diagnostics: ["Perplexity spikes right after the training length → no or insufficient scaling.", "Model loses track of nearby order after extension → too much interpolation of high frequencies (use YaRN/NTK)."],
      advantages: ["RoPE: relative, parameter-free, compatible with KV caching", "ALiBi: extrapolates without tuning", "Scaling methods extend context cheaply"],
      limitations: [{ name: "Extrapolation is not free", note: "models degrade beyond trained lengths", fix: "scale + fine-tune on long data." }, { name: "Long context ≠ good use of context", note: "lost-in-the-middle effects", fix: "see Context Engineering." }],
      pitfalls: [{ problem: "Mismatched rope_scaling between training and serving", solution: "Copy the model's config exactly into the inference engine." }, { problem: "Interleaved vs half-split RoPE layout", solution: "Implementations differ in how pairs are formed; weights only work with the layout they were trained with." }],
      workedExample: {
        setup: "d = 4, b = 10,000: θ₀ = 1, θ₁ = 0.01. Positions m = 3, n = 1.",
        steps: ["Pair 0 rotates q by 3 rad and k by 1 rad; the score sees 3 − 1 = 2 rad.", "Pair 1 rotates by 0.03 and 0.01 rad; it sees 0.02 rad.", "Shift both tokens by +100: angle differences are unchanged.", "So the score depends only on the offset (2), not absolute positions."],
        result: "relative offset 2 → angles (2, 0.02) regardless of absolute position",
      },
      quickRef: [{ name: "θ_k", formula: "b^(−2k/d)" }, { name: "RoPE", formula: "rotate q,k by mθ" }, { name: "ALiBi", formula: "−m_h|i−j|" }, { name: "PI", formula: "m/s" }],
      code: `def rope(x, pos, base=10000.0):          # x: (..., T, d)
    d = x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2) / d)  # theta_k
    ang = pos[:, None] * inv[None, :]           # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)`,
      whyChain: [
        { q: "Why rotate instead of add?", a: "Rotation preserves vector norms and makes the q·k dot product depend on the angle difference, i.e. relative position, which is exactly what attention needs. Added encodings get mixed into content and must survive every layer." },
        { q: "Why multiple frequencies?", a: "A single frequency would be periodic and ambiguous (positions 0 and 2π/θ look the same). A spectrum from fast to slow resolves both nearby and far positions, like the hands of a clock." },
        { q: "Why does PI need fine-tuning but NTK sometimes doesn't?", a: "PI compresses every frequency, including the fast ones the model relies on for local order, so it must re-learn. NTK/YaRN leave fast frequencies nearly untouched." },
      ],
    },
    mount,
  });
})();
