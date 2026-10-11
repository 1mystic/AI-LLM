(() => {
  const { ui, col, fmt, esc } = Lab;
  const D = 8, H = 2, DK = D / H, DFF = 32;
  const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x ** 3)));
  const ln = (v) => { const m = v.reduce((a, b) => a + b, 0) / v.length; const s = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length + 1e-5); return v.map((x) => (x - m) / s); };
  const mm = (X, W) => X.map((r) => W[0].map((_, j) => r.reduce((s, v, k) => s + v * W[k][j], 0)));
  const addM = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
  function weights(L, seed) {
    const Ls = [];
    for (let l = 0; l < L; l++) Ls.push({ Wq: LLM.randMat(D, D, seed + l * 10 + 1, 0.5), Wk: LLM.randMat(D, D, seed + l * 10 + 2, 0.5), Wv: LLM.randMat(D, D, seed + l * 10 + 3, 0.4), Wo: LLM.randMat(D, D, seed + l * 10 + 4, 0.3), W1: LLM.randMat(D, DFF, seed + l * 10 + 5, 0.35), W2: LLM.randMat(DFF, D, seed + l * 10 + 6, 0.15) });
    return Ls;
  }
  function forward(tokens, L, seed) {
    const T = tokens.length;
    const E = tokens.map((t) => LLM.wordVec(t, D).map((v) => v * 1.2));
    const PE = tokens.map((_, p) => Array.from({ length: D }, (_, i) => { const k = Math.floor(i / 2); const f = 1 / Math.pow(100, (2 * k) / D); return 0.5 * (i % 2 ? Math.cos(p * f) : Math.sin(p * f)); }));
    let X = addM(E, PE);
    const W = weights(L, seed);
    const trace = [{ k: "embed", X: E }, { k: "pos", X: X.map((r) => r.slice()) }];
    W.forEach((w, l) => {
      const N1 = X.map(ln);
      trace.push({ k: "ln1", l, X: N1 });
      const Q = mm(N1, w.Wq), K = mm(N1, w.Wk), V = mm(N1, w.Wv);
      const heads = [];
      const O = X.map(() => new Array(D).fill(0));
      for (let h = 0; h < H; h++) {
        const sl = (M) => M.map((r) => r.slice(h * DK, (h + 1) * DK));
        const q = sl(Q), k = sl(K), v = sl(V);
        const A = q.map((qi, i) => LLM.softmax(k.map((kj, j) => (j > i ? -Infinity : LLM.dot(qi, kj) / Math.sqrt(DK)))));
        heads.push(A);
        A.forEach((row, i) => row.forEach((a, j) => { for (let d = 0; d < DK; d++) O[i][h * DK + d] += a * v[j][d]; }));
      }
      const att = mm(O, w.Wo);
      trace.push({ k: "attn", l, X: att, A: heads });
      X = addM(X, att);
      trace.push({ k: "res1", l, X: X.map((r) => r.slice()) });
      const N2 = X.map(ln);
      trace.push({ k: "ln2", l, X: N2 });
      const Hh = mm(N2, w.W1).map((r) => r.map(gelu));
      const M = mm(Hh, w.W2);
      trace.push({ k: "mlp", l, X: M, Hh });
      X = addM(X, M);
      trace.push({ k: "res2", l, X: X.map((r) => r.slice()) });
    });
    const NF = X.map(ln);
    trace.push({ k: "lnf", X: NF });
    // unembed against a small candidate vocabulary (tied embeddings)
    const cand = ["the", "cat", "dog", "sat", "on", "mat", "rug", "ran", "queen", "model", "token", "."];
    const logits = NF.map((h) => cand.map((c) => LLM.dot(h, LLM.wordVec(c, D).map((v) => v * 1.2))));
    trace.push({ k: "out", X: NF, logits, cand });
    return trace;
  }
  const NAMES = { embed: "token embedding", pos: "+ positional encoding", ln1: "LayerNorm 1", attn: "masked multi-head attention", res1: "residual add", ln2: "LayerNorm 2", mlp: "MLP (d → 4d → d)", res2: "residual add", lnf: "final LayerNorm", out: "unembed + softmax" };
  function buildFrames(tokens, L, seed, focus) {
    const tr = forward(tokens, L, seed);
    const frames = [];
    const T = tokens.length;
    const norms = (X) => X.map((r) => Math.sqrt(LLM.dot(r, r)));
    tr.forEach((s, si) => {
      const lbl = (s.l != null ? `layer ${s.l + 1} · ` : "") + NAMES[s.k];
      const m = { norm: norms(tr[si].k.startsWith("res") || s.k === "pos" || s.k === "embed" ? s.X : tr.slice(0, si + 1).reverse().find((t) => t.k.startsWith("res") || t.k === "pos").X)[focus] };
      const base = { si, arch: [s.k === "res1" || s.k === "res2" ? "add" : s.k === "ln1" || s.k === "ln2" || s.k === "lnf" ? "ln" : s.k === "pos" ? "pos" : s.k], m };
      const texts = {
        embed: [`Each of the ${T} tokens becomes a ${D}-dim vector`, "Rows are tokens, columns are dimensions. This matrix (T × d) is the residual stream: every later sublayer reads from it and adds its result back into it.", "X^{(0)}=E[x_{1:T}]\\in\\mathbb R^{T\\times d}"],
        pos: ["Add position information", "Here sinusoidal; modern models apply RoPE inside attention instead (see Positional Encodings).", "X\\leftarrow X+P"],
        ln1: ["Pre-norm: normalise each token's vector before attention", "LayerNorm rescales each row to zero mean and unit variance (then a learned gain). Normalising the input to each sublayer, not the stream itself, keeps deep stacks stable.", "\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sigma}+\\beta"],
        attn: [`Attention: tokens exchange information (${H} heads)`, `Each head computes causal attention weights (lower-triangular). The heatmaps show where each token looks; the highlighted row is “${esc(tokens[focus])}”. This is the only step where tokens interact.`, "\\operatorname{MHA}(X)=\\operatorname{Concat}_h\\Big(\\operatorname{softmax}\\big(\\tfrac{Q_hK_h^\\top}{\\sqrt{d_k}}+M\\big)V_h\\Big)W_O"],
        res1: ["Residual connection: add attention's output to the stream", "The block learns an update, not a replacement. Gradients flow straight through the additions, which is what lets 100+ layer models train.", "X\\leftarrow X+\\operatorname{MHA}(\\mathrm{LN}(X))"],
        ln2: ["Normalise again before the MLP", "", "\\tilde X=\\mathrm{LN}(X)"],
        mlp: [`MLP: expand to ${DFF} hidden units, GELU, project back`, "Applied to every token independently with the same weights. Two thirds of a transformer's parameters live here; interpretability work finds many facts stored in MLP weights.", "\\operatorname{MLP}(x)=W_2\\,\\mathrm{GELU}(W_1x)"],
        res2: ["Second residual add closes the block", L > 1 && s.l < L - 1 ? "The output has the same shape as the input, so blocks stack. Layer " + (s.l + 2) + " starts now." : "Real models stack 24–100+ of these blocks.", "X\\leftarrow X+\\operatorname{MLP}(\\mathrm{LN}(X))"],
        lnf: ["Final LayerNorm", "One last normalisation of the residual stream.", "h_T=\\mathrm{LN}(X_T)"],
        out: [`Unembed: compare “${esc(tokens[focus])}”'s final vector with every token embedding`, "Logits = dot products with the (tied) embedding table, then softmax gives the next-token distribution. The weights here are random, so the distribution is not meaningful; in a trained model this is where “the cat sat on the” turns into “mat”.", "p(x_{t+1}\\mid x_{\\le t})=\\operatorname{softmax}(h_tE^\\top)"],
      }[s.k];
      frames.push({ phase: s.k === "attn" ? "attn" : s.k === "mlp" ? "mlp" : s.k.startsWith("res") ? "res" : s.k === "out" ? "out" : "norm", major: s.k === "embed" || s.k === "ln1" || s.k === "out", title: `${lbl}: ${texts[0]}`, text: texts[1], tex: texts[2], st: { ...base, row: null }, arch: base.arch, m });
      if (s.k === "attn" && s.l === 0) for (let i = 0; i < T; i++) frames.push({ phase: "attn", title: `layer 1 · token ${i + 1} “${tokens[i]}” attends to positions 1…${i + 1}`, text: i === 0 ? "Token by token: the first token can only attend to itself (causal mask)." : `“${esc(tokens[i])}” mixes values from itself and the ${i} token${i > 1 ? "s" : ""} before it, weighted by query·key similarity.`, tex: "o_i=\\sum_{j\\le i}a_{ij}v_j", st: { ...base, row: i }, arch: ["attn"], m });
    });
    return { frames, tr };
  }
  function params(c) {
    const emb = c.V * c.d, pos = c.learnedPos ? c.ctx * c.d : 0;
    const attn = (2 + 2 * (c.kv || 1)) * c.d * c.d, mlp = (c.swiglu ? 3 : 2) * c.d * c.ff, norms = 4 * c.d;
    const perLayer = attn + mlp + norms;
    const total = emb * (c.tied ? 1 : 2) + pos + c.L * perLayer + 2 * c.d;
    return { emb: emb * (c.tied ? 1 : 2), pos, attn: c.L * attn, mlp: c.L * mlp, norms: c.L * norms + 2 * c.d, total, flops: 2 * (total - emb) + 2 * c.L * c.ctx * c.d };
  }
  const PRESETS = {
    gpt2s: { name: "GPT-2 small", V: 50257, d: 768, L: 12, ff: 3072, ctx: 1024, learnedPos: true, tied: true, swiglu: false },
    gpt2xl: { name: "GPT-2 XL", V: 50257, d: 1600, L: 48, ff: 6400, ctx: 1024, learnedPos: true, tied: true, swiglu: false },
    gpt3: { name: "GPT-3 175B", V: 50257, d: 12288, L: 96, ff: 49152, ctx: 2048, learnedPos: true, tied: true, swiglu: false },
    llama8: { name: "Llama 3 8B (GQA, SwiGLU)", V: 128256, d: 4096, L: 32, ff: 14336, ctx: 8192, learnedPos: false, tied: false, swiglu: true, kv: 0.25 },
  };
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "tblock", fps: 1.4, plane: false,
      stageHTML: `<div class="html-stage"><div class="g2" style="grid-template-columns:minmax(0,0.85fr) minmax(0,1.6fr)"><div data-r="stack"></div><div><div class="sub-cap" data-r="cap">residual stream</div><div data-r="mx" class="hscroll"></div><div data-r="extra" style="margin-top:10px"></div></div></div></div>`,
      legend: ui.legend([["var(--series-1)", "positive"], ["var(--series-2)", "negative"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "input", html: `<div class="field"><label>sentence (≤ 7 words)</label><input type="text" data-k="txt" value="the cat sat on the" /></div>` + ui.range("L", "layers", 1, 3, 1, 2) + ui.range("seed", "weight seed", 1, 20, 1, 3) + ui.range("focus", "focus token (position)", 1, 7, 1, 5) },
        { title: "parameter calculator", html: ui.select("preset", "configuration", Object.entries(PRESETS).map(([k, v]) => [k, v.name]), "gpt2s") },
      ],
      arch: {
        w: 380, h: 130,
        nodes: [{ id: "embed", label: "embed", x: 34, y: 95, w: 54, kind: "data" }, { id: "pos", label: "+pos", x: 34, y: 40, w: 48, kind: "param" }, { id: "ln", label: "LN", x: 110, y: 40, w: 40, kind: "op" }, { id: "attn", label: "MHA", sub: "mix tokens", x: 170, y: 40, w: 70, kind: "op" }, { id: "mlp", label: "MLP", sub: "per token", x: 260, y: 40, w: 70, kind: "op" }, { id: "add", label: "⊕", sub: "residual", x: 215, y: 98, w: 56, kind: "param" }, { id: "out", label: "unembed", sub: "softmax", x: 335, y: 95, w: 70, kind: "out" }],
        edges: [{ from: "embed", to: "pos" }, { from: "pos", to: "ln" }, { from: "ln", to: "attn" }, { from: "attn", to: "add" }, { from: "add", to: "mlp", bend: -20 }, { from: "mlp", to: "add", bend: -20 }, { from: "add", to: "out" }],
      },
      phases: { norm: { label: "normalise", color: 4 }, attn: { label: "attention", color: 0 }, res: { label: "residual", color: 3 }, mlp: { label: "MLP", color: 5 }, out: { label: "output", color: 2 } },
      panels: [{ id: "params", title: "where the parameters are", sub: "params ≈ 12·L·d² + 2·V·d", html: `<div data-r="params"></div>`, wide: true }],
      charts: [{ id: "norm", title: "‖residual stream‖ of the focus token", series: [{ key: "norm", label: "L2 norm", color: col(3) }] }],
      onFrame: render,
    });
    let R = null, tokens = [];
    function rebuild(at = "start") {
      tokens = String(lab.ctl("txt").value || "").trim().toLowerCase().split(/\s+/).filter(Boolean).slice(0, 7);
      if (!tokens.length) tokens = ["hello"];
      const focus = Math.min(lab.val("focus"), tokens.length) - 1;
      R = buildFrames(tokens, lab.val("L"), lab.val("seed") * 100, focus);
      lab.load(R.frames, { at, play: at === "start" });
      drawParams();
    }
    function drawParams() {
      const c = PRESETS[lab.val("preset")];
      const p = params(c);
      const items = [["embeddings" + (c.tied ? " (tied)" : " + unembed"), p.emb, 0], ["positions", p.pos, 4], ["attention projections", p.attn, 1], ["MLP" + (c.swiglu ? " (SwiGLU, 3 matrices)" : " (2 matrices)"), p.mlp, 5], ["norms", p.norms, 3]];
      lab.R("params").innerHTML = `<div class="g2"><div>${LLM.pbars(items.map(([l, v, ci]) => ({ l, v: v / p.total, text: LLM.fmtNum(v), color: col(ci) })), { w: 200 })}</div><div class="kv"><span>total parameters</span><b>${LLM.fmtNum(p.total)}</b><span>layers × d_model</span><b>${c.L} × ${c.d}</b><span>FLOPs / token (forward)</span><b>${LLM.fmtNum(p.flops)}</b><span>training FLOPs / token ≈ 6N</span><b>${LLM.fmtNum(6 * p.total)}</b><span>weights in bf16</span><b>${LLM.fmtBytes(p.total * 2)}</b></div></div><div class="note">Counts are the standard approximation (biases ignored). Llama-style models use SwiGLU (three MLP matrices) and grouped-query attention (8 KV heads for 32 query heads), which shrinks the K/V projections.</div>`;
    }
    function render(f) {
      const s = R.tr[f.st.si];
      const focus = Math.min(lab.val("focus"), tokens.length) - 1;
      const L = lab.val("L");
      const rows = [["embed", "token embedding"], ["pos", "+ position"]];
      for (let l = 0; l < L; l++) rows.push([`ln1-${l}`, `L${l + 1} · LayerNorm`], [`attn-${l}`, `L${l + 1} · multi-head attention`], [`res1-${l}`, `L${l + 1} · ⊕ residual`], [`ln2-${l}`, `L${l + 1} · LayerNorm`], [`mlp-${l}`, `L${l + 1} · MLP`], [`res2-${l}`, `L${l + 1} · ⊕ residual`]);
      rows.push(["lnf", "final LayerNorm"], ["out", "unembed → softmax"]);
      const cur = s.l != null ? `${s.k}-${s.l}` : s.k;
      const ci = rows.findIndex((r) => r[0] === cur);
      lab.R("stack").innerHTML = `<div class="pipe" style="flex-direction:column;align-items:stretch;gap:3px">${rows.map((r, i) => `<div class="pipe-node${i === ci ? " on" : i < ci ? " done" : ""}" style="padding:3px 8px;flex-direction:row;justify-content:space-between"><b style="font-size:11px;font-weight:${i === ci ? 700 : 500}">${r[1]}</b><span>${r[0].startsWith("attn") ? "T×T mix" : r[0].startsWith("mlp") ? "d→4d→d" : r[0] === "out" ? "d→|V|" : "T×d"}</span></div>`).join("")}</div>`;
      const dims = Array.from({ length: D }, (_, i) => "d" + (i + 1));
      lab.R("cap").textContent = s.k === "attn" ? "attention output (added to the stream next)" : s.k === "mlp" ? "MLP output (added to the stream next)" : s.k.startsWith("ln") ? "normalised copy fed to the next sublayer" : "residual stream X (rows = tokens)";
      const upto = f.st.row != null ? f.st.row : Infinity;
      Lab.matrix(lab.R("mx"), { cell: 30, labelW: 56, labelH: 18, fmtv: (v) => (isFinite(v) ? v.toFixed(1) : ""), maxW: 420 }).set(s.X.map((r, i) => (i > upto ? r.map(() => NaN) : r)), { rowL: tokens, colL: dims, hl: { r: f.st.row != null ? f.st.row : focus } });
      const ex = lab.R("extra");
      if (s.k === "attn") {
        ex.innerHTML = `<div class="sub-cap">attention weights per head (row = query, column = key)</div><div class="g2" data-r="heads"></div>`;
        s.A.forEach((A, h) => { const d = document.createElement("div"); d.innerHTML = `<div class="sub-cap">head ${h + 1}</div>`; ex.querySelector('[data-r="heads"]').appendChild(d); const hold = document.createElement("div"); d.appendChild(hold); Lab.matrix(hold, { cell: 22, labelW: 44, labelH: 16, fmtv: (v) => (isFinite(v) && v > 0.005 ? v.toFixed(2).slice(1) : ""), maxW: 240 }).set(A.map((r, i) => r.map((v, j) => (j > i || i > upto ? NaN : v))), { rowL: tokens, colL: tokens.map((t) => t.slice(0, 3)), range: [0, 1], hl: { r: f.st.row != null ? f.st.row : focus } }); });
      } else if (s.k === "mlp") {
        ex.innerHTML = `<div class="sub-cap">hidden GELU activations of “${esc(tokens[focus])}” (${DFF} units)</div>`;
        const hold = document.createElement("div"); ex.appendChild(hold);
        Lab.matrix(hold, { cell: 12, labelW: 4, labelH: 4, showValues: false, maxW: 420 }).set([s.Hh[focus]], { rowL: [""], colL: [] });
      } else if (s.k === "out") {
        const p = LLM.softmax(s.logits[focus]);
        ex.innerHTML = `<div class="sub-cap">next-token distribution after “${esc(tokens.slice(0, focus + 1).join(" "))}” (untrained weights)</div>` + LLM.pbars(s.cand.map((c, i) => ({ l: c, v: p[i] })).sort((a, b) => b.v - a.v).slice(0, 6));
      } else ex.innerHTML = "";
      const c = PRESETS[lab.val("preset")];
      lab.readout(`<div class="kv"><span>tokens T</span><b>${tokens.length}</b><span>d_model</span><b>${D}</b><span>heads × d_k</span><b>${H} × ${DK}</b><span>d_ff</span><b>${DFF}</b><span>toy params</span><b>${LLM.fmtNum(L * (4 * D * D + 2 * D * DFF))}</b></div><div class="note">Shapes are what matter: every sublayer maps T×d → T×d, so blocks stack. Weights are random.</div>`);
    }
    lab.watch(["L", "seed", "focus"], () => rebuild("end"));
    lab.watch(["preset"], drawParams);
    lab.ctl("txt").addEventListener("change", () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("transformer-block", {
    traits: { stage: "model", year: "2017", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Pre-norm block", tex: "X\\leftarrow X+\\operatorname{MHA}(\\mathrm{LN}(X)),\\quad X\\leftarrow X+\\operatorname{MLP}(\\mathrm{LN}(X))" },
      { name: "Attention", tex: "\\operatorname{softmax}\\Big(\\frac{QK^\\top}{\\sqrt{d_k}}+M\\Big)V" },
      { name: "MLP", tex: "W_2\\,\\phi(W_1x+b_1)+b_2,\\quad W_1\\in\\mathbb R^{4d\\times d}" },
      { name: "Parameter count", tex: "N\\approx 12\\,L\\,d^2\\ (+\\,|V|d\\ \\text{embeddings})" },
      { name: "Training compute", tex: "C\\approx 6\\,N\\,D\\ \\text{FLOPs}" },
    ],
    complexity: { train: "O(L(Td^2+T^2d))", predict: "O(L(d^2+Td))\\text{ per token with KV cache}", memory: "O(LTd)\\text{ activations}", note: "The d² terms (projections, MLP) dominate for short contexts; the T² attention term dominates for long contexts." },
    history: [
      { year: "2015", text: "<b>He et al.</b>: residual connections (ResNet); <b>Ba et al.</b> (2016): layer normalisation." },
      { year: "2017", text: "<b>Vaswani et al.</b>, 'Attention Is All You Need': the transformer (post-norm encoder-decoder)." },
      { year: "2018", text: "<b>GPT</b> (decoder-only) and <b>BERT</b> (encoder-only) split the family." },
      { year: "2019", text: "<b>GPT-2</b> moves LayerNorm to the input of each sublayer (pre-norm)." },
      { year: "2020", text: "<b>Xiong et al.</b> explain why pre-norm trains without warm-up; <b>GPT-3</b> scales the block to 175B parameters." },
      { year: "2023+", text: "The 'modern block': RMSNorm, SwiGLU, RoPE, GQA, no biases (see Modern LLM Block)." },
    ],
    libraries: [["PyTorch", "nn.TransformerDecoderLayer(d_model, nhead, norm_first=True)"], ["nanoGPT", "class Block: x = x + self.attn(self.ln_1(x)); x = x + self.mlp(self.ln_2(x))"], ["Hugging Face", "AutoModelForCausalLM.from_pretrained(...)"]],
    related: [{ id: "multi-head-attention", why: "the mixing sublayer in detail" }, { id: "modern-block", why: "today's version of this block" }, { id: "encoder-decoder", why: "BERT vs T5 vs GPT" }, { id: "logit-lens", why: "reading the residual stream" }],
  });

  MLApp.register({
    id: "transformer-block",
    name: "The Transformer Block",
    category: "Transformer Architecture",
    tagline: "LN → attention → ⊕ → LN → MLP → ⊕",
    description: "Follow a sentence through a tiny decoder-only transformer: embeddings, positions, pre-norm, causal multi-head attention computed token by token, residual adds, the MLP, and the unembedding. Watch the residual stream matrix change at every sublayer, and size real models (GPT-2 to GPT-3) with the parameter calculator.",
    info: {
      type: "Architecture - the repeated unit of every transformer: an attention sublayer and an MLP sublayer, each wrapped in normalisation and a residual connection.",
      scenario: "Every LLM is an embedding layer, a stack of L identical blocks (24 to 100+), a final norm and an unembedding.",
      inputs: "A T × d matrix of token vectors (the residual stream).",
      output: "A T × d matrix of the same shape, so blocks can be stacked.",
      intuition: {
        definition: "Think of the residual stream as a shared workspace with one row per token. Each block reads a normalised copy, lets tokens exchange information with attention, writes the result back by addition, then processes each token on its own with an MLP and writes again. Depth composes many such read-compute-write steps.",
        steps: ["Embed tokens; add or apply position information.", "Attention sublayer: LN → MHA (causal) → add to stream.", "MLP sublayer: LN → expand ×4 → GELU → project → add.", "Repeat for L layers.", "Final LN, project to vocabulary logits, softmax."],
        applications: ["GPT, Claude, Llama, Qwen, DeepSeek (decoder-only)", "BERT (encoder-only)", "T5 (encoder-decoder)", "Vision transformers, speech and protein models"],
      },
      math: [
        { title: "Residual stream", formula: "X^{(ℓ+1)} = X^{(ℓ)} + f(LN(X^{(ℓ)}))", note: "Sublayers add updates; the identity path carries gradients." },
        { title: "Attention sublayer", formula: "softmax(QKᵀ/√d_k + M)V W_O", note: "M is the causal mask (−∞ above the diagonal)." },
        { title: "MLP sublayer", formula: "W₂ GELU(W₁ x)", note: "d → 4d → d, applied per token." },
        { title: "Parameters per layer", formula: "4d² (attention) + 8d² (MLP) = 12d²", note: "Plus small norm parameters." },
        { title: "FLOPs per token", formula: "≈ 2N forward, 6N training", note: "Each parameter does one multiply-add forward and two backward." },
      ],
      pipeline: [{ label: "embed + pos" }, { label: "LN → MHA → ⊕" }, { label: "LN → MLP → ⊕" }, { label: "× L" }, { label: "LN → unembed", accent: "green" }],
      decisionFunction: { text: "p(x_{t+1} | x_{≤t}) = softmax(LN(X_t^{(L)}) Eᵀ)", mechanism: "The last row of the residual stream after L blocks, normalised and compared with every token embedding, predicts the next token." },
      lossFunction: { text: "L = −Σₜ log p(x_{t+1} | x_{≤t})", mechanism: "Causal masking lets one forward pass produce a prediction (and a loss term) at every position simultaneously." },
      assumptions: [{ name: "Fixed maximum context", why: "Positions and memory limit T.", check: "See long-context techniques." }],
      regularization: [{ name: "Post-norm (2017)", formula: "LN(x + f(x))", note: "Needs warm-up; unstable when deep." }, { name: "Pre-norm (GPT-2+)", formula: "x + f(LN(x))", note: "Stable default." }, { name: "Parallel block (GPT-J, PaLM)", formula: "x + MHA(LN x) + MLP(LN x)", note: "Faster on hardware; similar quality at scale." }, { name: "Dropout", formula: "on attention and residual", note: "Often 0 for large pre-training runs." }],
      hyperparameters: [{ name: "d_model", range: "512 - 16,384", increasing: "Width; params grow with d².", strategy: "Scale together with depth." }, { name: "layers L", range: "6 - 128", increasing: "Depth; more sequential compute.", strategy: "Aspect ratio d/L ≈ 50–200." }, { name: "heads", range: "8 - 128", increasing: "More attention patterns, smaller d_k.", strategy: "d_k = 64–128." }, { name: "d_ff", range: "4d (or 8d/3 with SwiGLU)", increasing: "MLP capacity.", strategy: "Keep the standard ratio." }],
      metrics: ["Training/validation loss", "Parameter count and FLOPs", "Throughput (tokens/s)"],
      typicalUses: ["Language modelling", "Any sequence modelling"],
      diagnostics: ["Residual stream norm growing a lot with depth is normal in pre-norm models; exploding norms signal instability.", "Use the logit lens (Interpretability) to see predictions forming layer by layer."],
      advantages: ["Fully parallel over positions in training", "Stackable, uniform, hardware-friendly", "Scales predictably (scaling laws)"],
      limitations: [{ name: "Quadratic attention", note: "cost grows with T²", fix: "efficient attention variants." }, { name: "Sequential generation", note: "one token per forward pass at inference", fix: "KV cache, speculative decoding." }],
      pitfalls: [{ problem: "Forgetting the causal mask in a decoder", solution: "Training loss looks amazing; generation is garbage (the model peeked)." }, { problem: "Mixing up pre-norm and post-norm checkpoints", solution: "Weights only work with the layout they were trained with." }],
      workedExample: {
        setup: "GPT-2 small: d = 768, L = 12, |V| = 50,257, context 1,024, tied embeddings.",
        steps: ["Per layer: 12 × 768² ≈ 7.08M parameters.", "12 layers ≈ 85M.", "Token embeddings 50,257 × 768 ≈ 38.6M; positions 1,024 × 768 ≈ 0.8M.", "Total ≈ 124M, matching the published size."],
        result: "≈ 124M parameters",
      },
      quickRef: [{ name: "Block", formula: "x + MHA(LN x); x + MLP(LN x)" }, { name: "Params", formula: "12Ld² + |V|d" }, { name: "Train FLOPs", formula: "6ND" }],
      code: `class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))`,
      whyChain: [
        { q: "Why residual connections?", a: "They make each block learn a small update to an identity map. Gradients reach early layers through the additions undiminished, so very deep stacks train." },
        { q: "Why does the MLP exist if attention does the mixing?", a: "Attention only takes weighted averages of value vectors: it moves information between tokens. The MLP is the per-token non-linear computation that transforms that information, and it holds most parameters." },
        { q: "Why pre-norm rather than post-norm?", a: "With LN inside the residual branch, the identity path is never normalised away, so gradient scale stays controlled with depth and training is stable without delicate warm-up." },
      ],
    },
    mount,
  });
})();
