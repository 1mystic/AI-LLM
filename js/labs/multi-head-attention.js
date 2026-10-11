(() => {
  const { ui, col, fmt, esc } = Lab;
  // Hand-built heads that reproduce patterns found in trained models.
  const HEADS = {
    prev: { name: "previous-token", desc: "attends to the token just before" },
    sink: { name: "first-token sink", desc: "parks attention on position 0 when nothing matches" },
    content: { name: "same-word / content", desc: "attends to similar or repeated words" },
    local: { name: "local window", desc: "averages the last few tokens" },
    induct: { name: "induction", desc: "finds the earlier copy of the current token and looks at what followed it" },
  };
  function headScores(kind, toks, i, j) {
    const T = toks.length;
    if (kind === "prev") return j === i - 1 ? 4 : j === i ? 1 : 0;
    if (kind === "sink") return j === 0 ? 2.5 : (LLM.cos(LLM.wordVec(toks[i]), LLM.wordVec(toks[j])) > 0.6 && j !== i ? 2.5 : 0);
    if (kind === "content") return 4 * LLM.cos(LLM.wordVec(toks[i]), LLM.wordVec(toks[j])) - (i === j ? 2.5 : 0);
    if (kind === "local") return i - j <= 2 && j <= i ? 4 : 0;
    if (kind === "induct") return j > 0 && toks[j - 1] === toks[i] && j - 1 !== i ? 5 : j === 0 ? 1 : 0;
    return 0;
  }
  function compute(toks, kinds, causal, temp) {
    const T = toks.length;
    return kinds.map((k) => {
      const S = toks.map((_, i) => toks.map((__, j) => headScores(k, toks, i, j)));
      const M = S.map((r, i) => r.map((v, j) => (causal && j > i ? -Infinity : v)));
      const A = M.map((r) => LLM.softmax(r, temp));
      return { k, S, A };
    });
  }
  function buildFrames(toks, P) {
    const kinds = P.heads;
    const H = compute(toks, kinds, P.causal, P.temp);
    const dm = 512, h = kinds.length, dk = dm / h;
    const frames = [];
    frames.push({ phase: "split", major: true, arch: ["x", "proj"], title: `Split d_model = ${dm} into ${h} head${h > 1 ? "s" : ""} of d_k = ${dk}`, text: "Multi-head attention runs several attention operations in parallel, each with its own query/key/value projections into a smaller subspace. Same total compute as one big head, but each head can specialise in a different relationship.", tex: "Q_h=XW_Q^{(h)},\\ K_h=XW_K^{(h)},\\ V_h=XW_V^{(h)},\\quad W^{(h)}\\in\\mathbb R^{d\\times d/h}", st: { show: -1 } });
    H.forEach((hd, hi) => {
      frames.push({ phase: "head", major: hi === 0, arch: ["proj", "head" + Math.min(hi, 2)], title: `Head ${hi + 1}: ${HEADS[hd.k].name}`, text: `This head ${HEADS[hd.k].desc}. ${hd.k === "prev" ? "Previous-token heads are among the first circuits to form in training." : hd.k === "sink" ? "Real models dump excess attention on the first token (an 'attention sink'), which is why streaming methods keep it in cache." : hd.k === "induct" ? "Induction heads (Olsson et al., 2022) pair with a previous-token head in an earlier layer and drive in-context copying: '…A B … A' → predict B." : hd.k === "content" ? "Content heads match on meaning, linking words to related earlier words." : "Local heads behave like a small convolution over recent tokens."} ${P.causal ? "The causal mask blanks the upper triangle." : "No mask: tokens also see the future (encoder style)."}`, tex: "A_h=\\operatorname{softmax}\\Big(\\frac{Q_hK_h^\\top}{\\sqrt{d_k}}+M\\Big)", st: { show: hi } });
    });
    frames.push({ phase: "concat", major: true, arch: ["head0", "head1", "head2", "cat"], title: "Concatenate the heads' outputs", text: "Each head produces a T × d_k output (its attention weights times its values). Stacking them side by side restores T × d_model.", tex: "\\operatorname{Concat}(A_1V_1,\\dots,A_hV_h)\\in\\mathbb R^{T\\times d}", st: { show: "all" } });
    frames.push({ phase: "concat", arch: ["cat", "wo", "out"], title: "Output projection W_O mixes the heads", text: "A final d × d matrix lets the heads' results interact before they are added back into the residual stream. Hover a token to see all heads' arcs at once.", tex: "\\operatorname{MHA}(X)=\\operatorname{Concat}_h(A_hV_h)\\,W_O", st: { show: "all" } });
    return { frames, H };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "mha", fps: 0.9, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap">tokens · hover one to see where each head looks</div><svg data-r="arcs" viewBox="0 0 720 120" style="width:100%;height:auto;display:block"></svg><div data-r="toks" class="chip-row" style="justify-content:space-around;margin:0 0 12px"></div><div class="g2" data-r="grid"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "input", html: `<div class="field"><label>sentence (≤ 12 words)</label><input type="text" data-k="txt" value="the cat sat on the mat and the cat slept" /></div><div class="note">Repeat a word to trigger the induction head.</div>` },
        { title: "heads", html: Object.entries(HEADS).map(([k, v], i) => ui.check("h_" + k, v.name, i < 4)).join("") + ui.check("causal", "causal mask (decoder)", true) + ui.range("temp", "softmax temperature", 0.3, 3, 0.1, 1) },
      ],
      arch: { w: 380, h: 140, nodes: [{ id: "x", label: "X", sub: "T×d", x: 30, y: 70, w: 40, kind: "data" }, { id: "proj", label: "W_Q,K,V", sub: "per head", x: 98, y: 70, w: 70, kind: "param" }, { id: "head0", label: "head 1", x: 182, y: 30, w: 58, kind: "op" }, { id: "head1", label: "head 2", x: 182, y: 70, w: 58, kind: "op" }, { id: "head2", label: "head h", x: 182, y: 110, w: 58, kind: "op" }, { id: "cat", label: "concat", x: 262, y: 70, w: 56, kind: "op" }, { id: "wo", label: "W_O", x: 318, y: 70, w: 40, kind: "param" }, { id: "out", label: "out", x: 358, y: 70, w: 34, kind: "out" }], edges: [{ from: "x", to: "proj" }, { from: "proj", to: "head0" }, { from: "proj", to: "head1" }, { from: "proj", to: "head2" }, { from: "head0", to: "cat" }, { from: "head1", to: "cat" }, { from: "head2", to: "cat" }, { from: "cat", to: "wo" }, { from: "wo", to: "out" }] },
      phases: { split: { label: "split heads", color: 4 }, head: { label: "per-head attention", color: 0 }, concat: { label: "combine", color: 2 } },
      panels: [{ id: "ent", title: "head statistics", html: `<div data-r="ent"></div>` }],
      onFrame: render,
    });
    let R = null, toks = [], hover = null;
    const heads = () => Object.keys(HEADS).filter((k) => lab.val("h_" + k));
    function rebuild(at = "start") {
      toks = String(lab.ctl("txt").value || "").trim().toLowerCase().split(/\s+/).filter(Boolean).slice(0, 12);
      if (!toks.length) toks = ["hello"];
      let hs = heads(); if (!hs.length) { lab.ctl("h_prev").checked = true; hs = ["prev"]; }
      if (hover != null && hover >= toks.length) hover = null;
      R = buildFrames(toks, { heads: hs, causal: lab.val("causal"), temp: lab.val("temp") });
      lab.load(R.frames, { at, play: at === "start" });
    }
    function render(f) {
      const T = toks.length, show = f.st.show;
      const qi = hover != null ? hover : T - 1;
      const tk = lab.R("toks");
      tk.innerHTML = toks.map((t, i) => `<span class="tok${qi === i ? " on" : ""}" data-i="${i}">${esc(t)}</span>`).join("");
      tk.querySelectorAll(".tok").forEach((el) => { el.onmouseenter = () => { hover = +el.dataset.i; lab.player.redraw(); }; });
      const arcsEl = lab.R("arcs");
      const arcs = d3.select(arcsEl); arcs.selectAll("*").remove();
      // Anchor arc endpoints to the measured chip centres so every arc lands
      // on its token even when chips have uneven widths (space-around does
      // not place them on a uniform grid). Falls back to even spacing.
      const svgBox = arcsEl.getBoundingClientRect();
      const chips = [...tk.querySelectorAll(".tok")];
      const step = Math.min(64, 700 / T);
      let centres = null;
      if (chips.length === T && svgBox.width > 1) {
        centres = chips.map((c) => {
          const r = c.getBoundingClientRect();
          return Math.min(712, Math.max(8, (((r.left + r.width / 2) - svgBox.left) / svgBox.width) * 720));
        });
      }
      const xs = (i) => centres ? centres[i] : 360 + (i - (T - 1) / 2) * step;
      const visible = show === -1 ? [] : show === "all" ? R.H.map((_, i) => i) : [show];
      if (visible.length && T > 1) arcs.append("line").attr("x1", Math.max(4, xs(0) - 14)).attr("x2", Math.min(716, xs(T - 1) + 14)).attr("y1", 118).attr("y2", 118).attr("stroke", "var(--border-soft)").attr("stroke-width", 1);
      visible.forEach((hi) => R.H[hi].A[qi].forEach((w, j) => {
        if (w < 0.03 || j === qi) return;
        const x1 = xs(qi), x2 = xs(j);
        const apex = Math.max(6, 118 - (Math.min(110, 20 + Math.abs(x2 - x1) * 0.4) + hi * 4) * 1.5);
        arcs.append("path").attr("d", `M${x1},118 Q${(x1 + x2) / 2},${apex} ${x2},118`).attr("fill", "none").attr("stroke", col(hi)).attr("stroke-width", 1 + 7 * w).attr("stroke-opacity", 0.3 + 0.65 * w);
        arcs.append("circle").attr("cx", x2).attr("cy", 116).attr("r", 2.2).attr("fill", col(hi)).attr("opacity", 0.9);
      }));
      if (!visible.length) arcs.append("text").attr("x", 360).attr("y", 70).attr("text-anchor", "middle").attr("class", "lbl").text("arcs appear once heads compute attention");
      const grid = lab.R("grid"); grid.innerHTML = "";
      R.H.forEach((hd, hi) => {
        const on = show === "all" || show === hi;
        const d = document.createElement("div"); d.className = "box" + (show === hi ? " on" : ""); d.style.opacity = on || show === -1 ? 1 : 0.45;
        d.innerHTML = `<h5 style="color:${col(hi)}">head ${hi + 1} · ${HEADS[hd.k].name}</h5>`;
        const hold = document.createElement("div"); d.appendChild(hold); grid.appendChild(d);
        Lab.matrix(hold, { cell: T > 9 ? 18 : 22, labelW: 40, labelH: 16, showValues: false, maxW: 300 }).set(hd.A.map((r, i) => r.map((v, j) => (lab.val("causal") && j > i ? NaN : v))), { rowL: toks.map((t) => t.slice(0, 5)), colL: toks.map((t) => t.slice(0, 3)), range: [0, 1], hl: { r: qi } });
      });
      lab.R("ent").innerHTML = `<table class="mini-table"><tr><th>head</th><th>mean entropy</th><th>top key for “${esc(toks[qi])}”</th></tr>${R.H.map((hd, hi) => { const ent = hd.A.map((r) => LLM.entropy(r)); const top = LLM.argmax(hd.A[qi]); return `<tr><td style="color:${col(hi)}">${HEADS[hd.k].name}</td><td>${fmt(ent.reduce((a, b) => a + b, 0) / ent.length, 2)} nats</td><td class="mono">${esc(toks[top])} (${(hd.A[qi][top] * 100).toFixed(0)}%)</td></tr>`; }).join("")}</table>`;
      const h = R.H.length;
      lab.readout(`<div class="kv"><span>heads</span><b>${h}</b><span>d_k (for d = 512)</span><b>${512 / h}</b><span>score matrices</span><b>${h} × ${T}×${T}</b><span>attention FLOPs ≈ 4·T²·d</span><b>${LLM.fmtNum(4 * T * T * 512)}</b></div><div class="note">Patterns are hand-built to mimic heads found in trained models (Olsson et al. 2022; Xiao et al. 2023).</div>`);
    }
    lab.watch(["causal", "temp", ...Object.keys(HEADS).map((k) => "h_" + k)], () => rebuild("end"));
    lab.ctl("txt").addEventListener("change", () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("multi-head-attention", {
    traits: { stage: "model", year: "2017", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Scaled dot-product attention", tex: "\\operatorname{Attn}(Q,K,V)=\\operatorname{softmax}\\Big(\\frac{QK^\\top}{\\sqrt{d_k}}+M\\Big)V" },
      { name: "Multi-head", tex: "\\operatorname{MHA}(X)=\\operatorname{Concat}(\\text{head}_1,\\dots,\\text{head}_h)W_O" },
      { name: "Head", tex: "\\text{head}_i=\\operatorname{Attn}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)})" },
      { name: "Induction pattern", tex: "\\dots A\\,B\\dots A\\ \\Rightarrow\\ \\text{attend to }B,\\ \\text{predict }B" },
    ],
    complexity: { train: "O(T^2d+Td^2)", predict: "O(Td+d^2)\\text{ per new token}", memory: "O(hT^2)\\text{ naive scores}", note: "Splitting into heads does not change FLOPs; it changes what can be represented. FlashAttention avoids storing the h·T² score matrices." },
    history: [
      { year: "2014", text: "<b>Bahdanau, Cho & Bengio</b>: attention for translation." },
      { year: "2017", text: "<b>Vaswani et al.</b>: scaled dot-product, multi-head attention (8 heads)." },
      { year: "2019", text: "<b>Voita et al.</b>, <b>Michel et al.</b>: many heads can be pruned; a few specialised heads do most work." },
      { year: "2021", text: "<b>Elhage et al.</b> (Anthropic): a mathematical framework for transformer circuits." },
      { year: "2022", text: "<b>Olsson et al.</b>: induction heads and in-context learning." },
      { year: "2023", text: "<b>Xiao et al.</b>: attention sinks (StreamingLLM)." },
    ],
    libraries: [["PyTorch", "F.scaled_dot_product_attention(q, k, v, is_causal=True)"], ["PyTorch", "nn.MultiheadAttention(d_model, num_heads, batch_first=True)"], ["TransformerLens", "model.run_with_cache(tokens); cache['pattern', layer]", "inspect attention patterns"]],
    related: [{ id: "gqa-mla", why: "sharing keys and values across heads" }, { id: "transformer-block", why: "where MHA sits" }, { id: "flash-attention", why: "fast exact attention" }, { id: "logit-lens", why: "interpreting heads" }],
  });

  MLApp.register({
    id: "multi-head-attention",
    name: "Multi-Head & Causal Attention",
    category: "Attention & Long Context",
    tagline: "several heads, several relationships",
    description: "Run up to five attention heads side by side on your sentence: previous-token, attention sink, content, local window and induction heads, patterns that real trained models develop. Toggle the causal mask and temperature, hover any token to see every head's arcs, then watch the heads concatenate and project.",
    info: {
      type: "Architecture component - several scaled dot-product attention operations in parallel subspaces, combined by a linear projection.",
      scenario: "The token-mixing sublayer of every transformer block; decoders use the causal version.",
      inputs: "The normalised residual stream X ∈ ℝ^{T×d}.",
      output: "A T × d update to add back to the residual stream.",
      intuition: {
        definition: "One attention head produces one weighted average per token, so it can follow one kind of relationship at a time. Multi-head attention gives the model several smaller heads, each with its own idea of 'relevant': the previous word, a matching word, the start of the sequence, the word after an earlier copy of this one.",
        steps: ["Project X into h sets of (Q, K, V), each of width d/h.", "Each head computes its own causal attention weights.", "Each head mixes its values.", "Concatenate head outputs.", "Project with W_O and add to the residual stream."],
        applications: ["All transformer LLMs", "Interpretability: identifying head circuits (induction, name movers)", "Vision and speech transformers"],
      },
      math: [
        { title: "Per-head width", formula: "d_k = d_model / h", note: "Typically 64 or 128." },
        { title: "Causal mask", formula: "M_ij = −∞ for j > i", note: "Upper triangle blank: no peeking at the future." },
        { title: "Output", formula: "Σ_h A_h V_h W_O^{(h)}", note: "Concat + W_O equals a sum of per-head projections." },
        { title: "Induction circuit", formula: "prev-token head (layer ℓ) → induction head (ℓ+1)", note: "Implements copying of repeated sequences, a basis of in-context learning." },
      ],
      pipeline: [{ label: "X" }, { label: "h × (Q,K,V)" }, { label: "h × softmax" }, { label: "concat" }, { label: "W_O", accent: "green" }],
      decisionFunction: { text: "out_i = Σ_h Σ_{j≤i} a^{(h)}_{ij} v^{(h)}_j W_O^{(h)}", mechanism: "Each head retrieves a different weighted mixture of earlier tokens; W_O merges them." },
      assumptions: [{ name: "Heads are redundant enough to prune", why: "Studies remove many heads with little loss.", check: "Ablate heads and measure loss." }],
      regularization: [{ name: "MQA / GQA / MLA", formula: "share or compress K, V", note: "Smaller KV cache (next lab)." }, { name: "QK-norm", formula: "normalise q, k before the dot product", note: "Prevents attention logit growth (used in several 2024–26 models)." }, { name: "Gated attention", formula: "out ⊙ σ(gate(x))", note: "Qwen3-Next/3.5 add an output gate per head; reduces attention sinks." }],
      hyperparameters: [{ name: "heads h", range: "8 - 128", increasing: "More patterns, smaller d_k.", strategy: "Keep d_k ≈ 64–128." }, { name: "temperature (√d_k)", range: "fixed", increasing: "-", strategy: "The 1/√d_k scaling is the built-in temperature." }],
      metrics: ["Attention entropy per head", "Head ablation impact on loss", "Prefix-matching / copying scores (induction)"],
      typicalUses: ["Token mixing in transformers"],
      diagnostics: ["Heads with all weight on token 0 are sinks, normal in trained models.", "Collapsed heads (entropy ~0 everywhere) can indicate training instability (logit growth)."],
      advantages: ["Parallel specialisation", "Same cost as single-head", "Interpretable patterns"],
      limitations: [{ name: "KV cache grows with heads", note: "memory-bound decoding", fix: "GQA, MLA." }, { name: "Quadratic in T", note: "per head", fix: "efficient attention." }],
      pitfalls: [{ problem: "Reading attention weights as explanations", solution: "Attention shows where information is read from, not why the model decided; use attribution and causal interventions too." }],
      workedExample: {
        setup: "Sequence 'A B C A', induction head at the last position.",
        steps: ["Query: the current token A.", "Keys that score highly: positions whose previous token is A, i.e. position 2 (B).", "The head copies B's value forward.", "The model predicts B next: in-context pattern completion."],
        result: "'… A B … A' → predicts 'B'",
      },
      quickRef: [{ name: "MHA", formula: "Concat(head_h) W_O" }, { name: "d_k", formula: "d/h" }, { name: "Mask", formula: "−∞ above diagonal" }],
      code: `q = x @ Wq; k = x @ Wk; v = x @ Wv                    # (B, T, d)
q, k, v = [t.view(B, T, h, d // h).transpose(1, 2) for t in (q, k, v)]   # (B, h, T, d_k)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
y = y.transpose(1, 2).reshape(B, T, d) @ Wo`,
      whyChain: [
        { q: "Why many small heads instead of one big one?", a: "A softmax picks one blended distribution per query. With h heads, each token gets h different distributions, so the layer can attend to syntax, position and content at once." },
        { q: "What is an attention sink?", a: "Softmax weights must sum to 1, so a head with nothing relevant to attend to still has to put weight somewhere; models learn to park it on the first token. Dropping that token from the cache breaks streaming generation." },
      ],
    },
    mount,
  });
})();
