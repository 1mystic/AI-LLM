(() => {
  const { ui, col, fmt, esc } = Lab;
  const R_ = 16, C_ = 32, NX = 96;
  function setup(seed, outl) {
    const R = LLM.rng(seed);
    const W = Array.from({ length: R_ }, () => Array.from({ length: C_ }, () => R.randn() * 0.05));
    // a few weight outliers
    for (let k = 0; k < outl; k++) W[R.int(R_)][R.int(C_)] = (R.next() < 0.5 ? -1 : 1) * (0.35 + R.next() * 0.3);
    // activations with a few salient (large-magnitude) input channels
    const sal = [3, 17, 26];
    // correlated activations (shared latent factors), as in real hidden states
    const Z = Array.from({ length: 6 }, () => Array.from({ length: NX }, () => R.randn()));
    const mix = Array.from({ length: C_ }, () => Z.map(() => R.randn()));
    const X = Array.from({ length: C_ }, (_, c) => Array.from({ length: NX }, (_, n) => (mix[c].reduce((a, m, k) => a + m * Z[k][n], 0) * 0.5 + R.randn() * 0.3) * (sal.includes(c) ? 12 : 1)));
    return { W, X, sal };
  }
  const qsym = (v, scale, bits) => { const qmax = 2 ** (bits - 1) - 1; return Math.max(-qmax - 1, Math.min(qmax, Math.round(v / scale))) * scale; };
  function rtn(W, bits, gran, gs) {
    const qmax = 2 ** (bits - 1) - 1;
    if (gran === "tensor") { const s = Math.max(...W.flat().map(Math.abs)) / qmax; return W.map((r) => r.map((v) => qsym(v, s, bits))); }
    if (gran === "channel") return W.map((r) => { const s = Math.max(...r.map(Math.abs)) / qmax || 1; return r.map((v) => qsym(v, s, bits)); });
    return W.map((r) => r.map((v, j) => { const g0 = Math.floor(j / gs) * gs; const s = Math.max(...r.slice(g0, g0 + gs).map(Math.abs)) / qmax || 1; return qsym(v, s, bits); }));
  }
  function outErr(W, Q, X) {
    const Y = LLM.matmul(W, X), YQ = LLM.matmul(Q, X);
    let e = 0, n = 0; Y.forEach((r, i) => r.forEach((v, j) => { e += (v - YQ[i][j]) ** 2; n += v * v; }));
    return e / n;
  }
  function awq(W, X, bits, gs, alpha) {
    const act = X.map((r) => r.reduce((s, v) => s + Math.abs(v), 0) / r.length);
    const s = act.map((a) => Math.pow(a, alpha));
    const Ws = W.map((r) => r.map((v, j) => v * s[j]));
    const Q = rtn(Ws, bits, "group", gs);
    return Q.map((r) => r.map((v, j) => v / s[j]));
  }
  function gptq(W, X, bits, gs) {
    // H = X Xᵀ + λI; quantise columns in order, push error onto later columns
    const H = LLM.matmul(X, LLM.T(X)).map((r, i) => r.map((v, j) => v / X[0].length + (i === j ? 0.01 : 0)));
    let Hinv = MLU.inverseN(H);
    const Wc = W.map((r) => r.slice());
    const qmax = 2 ** (bits - 1) - 1;
    const scales = W.map((r) => r.map((_, j) => { const g0 = Math.floor(j / gs) * gs; return Math.max(...r.slice(g0, g0 + gs).map(Math.abs)) / qmax || 1; }));
    const Q = W.map((r) => r.map(() => 0));
    for (let j = 0; j < C_; j++) {
      for (let i = 0; i < R_; i++) {
        const q = qsym(Wc[i][j], scales[i][j], bits);
        Q[i][j] = q;
        const err = (Wc[i][j] - q) / Hinv[j][j];
        for (let k = j + 1; k < C_; k++) Wc[i][k] -= err * Hinv[j][k];
      }
      // remove column j from the inverse Hessian (OBS elimination step)
      const d = Hinv[j][j];
      Hinv = Hinv.map((r, a) => r.map((v, b) => v - (Hinv[a][j] * Hinv[j][b]) / d));
    }
    return Q;
  }
  function buildFrames(P) {
    const S = setup(P.seed, P.outl);
    const res = {
      t8: rtn(S.W, 8, "tensor"), t4: rtn(S.W, P.bits, "tensor"), ch: rtn(S.W, P.bits, "channel"), gr: rtn(S.W, P.bits, "group", P.gs),
      awq: awq(S.W, S.X, P.bits, P.gs, 0.5), gptq: gptq(S.W, S.X, P.bits, P.gs),
    };
    const err = Object.fromEntries(Object.entries(res).map(([k, Q]) => [k, outErr(S.W, Q, S.X)]));
    const frames = [];
    const base = { S, res, err };
    frames.push({ phase: "idea", major: true, title: `Weights are mostly small, bell-shaped… with a few outliers`, text: "Quantisation stores each weight with fewer bits: INT8 has 256 levels, INT4 only 16. A scale factor maps the float range onto the integer grid. The histogram shows the weights of one 16×32 layer; outliers stretch the range.", tex: "q=\\operatorname{clip}\\big(\\operatorname{round}(w/s),\\,-2^{b-1},\\,2^{b-1}-1\\big),\\quad \\hat w=s\\,q", st: { ...base, v: "hist", m: "t8", bits: 8 } });
    frames.push({ phase: "rtn", major: true, title: `INT8 per-tensor round-to-nearest: relative output error ${err.t8.toExponential(1)}`, text: "One scale for the whole matrix (s = max|w| / 127). With 256 levels the grid is fine enough: INT8 weights are nearly lossless for LLMs.", tex: "s=\\frac{\\max|W|}{127}", st: { ...base, v: "hist", m: "t8", bits: 8 } });
    frames.push({ phase: "rtn", title: `INT${P.bits} per-tensor: error ${err.t4.toExponential(1)}`, text: `With ${2 ** P.bits} levels and a range stretched by outliers, most small weights round to just a few values (or zero). Error jumps by orders of magnitude.`, tex: `s=\\frac{\\max|W|}{${2 ** (P.bits - 1) - 1}}`, st: { ...base, v: "hist", m: "t4", bits: P.bits } });
    frames.push({ phase: "gran", major: true, title: `Finer granularity: per-channel ${err.ch.toExponential(1)} → per-group (${P.gs}) ${err.gr.toExponential(1)}`, text: `Give each output row (per-channel) or each block of ${P.gs} weights (per-group) its own scale, so one outlier only hurts its own group. Group size 64–128 is standard for 4-bit LLM weights; the scales cost ~0.25 extra bits per weight.`, tex: "s_g=\\frac{\\max_{i\\in g}|w_i|}{2^{b-1}-1}", st: { ...base, v: "bars" } });
    frames.push({ phase: "awq", major: true, title: `AWQ: protect weights that see large activations (error ${err.awq.toExponential(1)})`, text: `A few input channels carry huge activations (channels ${S.sal.join(", ")} here), so errors in their weights matter most. Activation-aware weight quantisation scales those columns up before quantising (and divides the activation by the same factor), giving them finer effective resolution. No retraining needed.`, tex: "Q(W\\,\\mathrm{diag}(s))\\,\\mathrm{diag}(s)^{-1}X,\\quad s_j=\\overline{|x_j|}^{\\,\\alpha}", st: { ...base, v: "bars", hl: "awq" } });
    frames.push({ phase: "gptq", major: true, title: `GPTQ: quantise column by column, compensating the error (error ${err.gptq.toExponential(1)})`, text: "Using calibration data, GPTQ builds H = XXᵀ (how input dimensions co-vary). After rounding each column it updates the not-yet-quantised columns to cancel the output error, an efficient approximation of Optimal Brain Quantisation. A 175B model quantises in a few GPU-hours.", tex: "\\delta=\\frac{w_j-q_j}{[H^{-1}]_{jj}},\\quad w_{k>j}\\leftarrow w_k-\\delta\\,[H^{-1}]_{jk}", st: { ...base, v: "bars", hl: "gptq" } });
    frames.push({ phase: "mem", major: true, title: "What it buys: memory and speed", text: "Decoding is memory-bound, so halving bytes per weight roughly doubles tokens per second at small batch sizes. Typical choices: FP8 (weights + activations) on Hopper/Blackwell, INT4 weight-only (GPTQ/AWQ, GGUF Q4_K) for local models, MXFP4/NVFP4 for the newest GPUs.", tex: "\\text{bytes}=N\\cdot\\frac{b}{8}\\ (+\\text{scales})", st: { ...base, v: "mem" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "quant", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "quantiser", html: ui.select("bits", "low-bit width", [[4, "INT4"], [3, "INT3"], [2, "INT2"]], 4) + ui.select("gs", "group size", [[4, "4"], [8, "8"], [16, "16"], [32, "32 (= per channel here)"]], 8) },
        { title: "layer", html: ui.range("outl", "weight outliers", 0, 10, 1, 4) + ui.range("seed", "seed", 1, 20, 1, 3) },
        { title: "model size", html: ui.select("N", "parameters", [[8e9, "8B"], [70e9, "70B"], [405e9, "405B"], [671e9, "671B (MoE)"]], 70e9) },
      ],
      phases: { idea: { label: "weights", color: 0 }, rtn: { label: "round-to-nearest", color: 1 }, gran: { label: "granularity", color: 4 }, awq: { label: "AWQ", color: 3 }, gptq: { label: "GPTQ", color: 2 }, mem: { label: "memory", color: 5 } },
      panels: [{ id: "fmt", title: "common formats", wide: true, html: `<table class="mini-table"><tr><th>format</th><th>bits / weight</th><th>where</th></tr><tr><td>BF16</td><td>16</td><td>training, reference inference</td></tr><tr><td>FP8 (E4M3)</td><td>8</td><td>weights + activations on H100/B200 (DeepSeek-V3 trained in FP8)</td></tr><tr><td>INT8 (LLM.int8, SmoothQuant)</td><td>8</td><td>weights (+ activations with smoothing)</td></tr><tr><td>INT4 GPTQ / AWQ</td><td>~4.25 with group scales</td><td>GPU serving of open models (vLLM, TGI)</td></tr><tr><td>GGUF Q4_K_M etc.</td><td>~4.5–5</td><td>llama.cpp / Ollama on laptops</td></tr><tr><td>NF4 (QLoRA)</td><td>4 (+ double quant)</td><td>frozen base for fine-tuning</td></tr><tr><td>MXFP4 / NVFP4</td><td>4 (+ block scales)</td><td>gpt-oss MoE weights; DeepSeek V4 expert weights; Blackwell GPUs</td></tr></table>` }],
      onFrame: render,
    });
    const P = () => ({ bits: +lab.val("bits"), gs: +lab.val("gs"), outl: lab.val("outl"), seed: lab.val("seed") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, el = lab.R("st"), p = P();
      if (st.v === "hist") {
        const w = st.S.W.flat(), q = st.res[st.m].flat();
        el.innerHTML = `<div class="sub-cap">weight histogram (bars) and the ${2 ** st.bits} quantisation levels (ticks) · per-tensor scale</div><svg data-r="h" viewBox="0 0 700 260" style="width:100%;height:auto"></svg><div class="g3" style="margin-top:8px"><div class="box"><h5>levels</h5><div class="big-num">${2 ** st.bits}</div></div><div class="box"><h5>distinct values used</h5><div class="big-num">${new Set(q.map((v) => v.toFixed(6))).size}</div></div><div class="box"><h5>weights rounded to 0</h5><div class="big-num">${q.filter((v) => v === 0).length} / ${q.length}</div></div></div>`;
        const svg = d3.select(el.querySelector('[data-r="h"]'));
        const ext = Math.max(...w.map(Math.abs)) * 1.05;
        const x = d3.scaleLinear().domain([-ext, ext]).range([30, 680]);
        const bins = d3.bin().domain([-ext, ext]).thresholds(80)(w);
        const y = d3.scaleLinear().domain([0, d3.max(bins, (b) => b.length)]).range([220, 20]);
        bins.forEach((b) => svg.append("rect").attr("x", x(b.x0)).attr("width", Math.max(0.5, x(b.x1) - x(b.x0) - 0.5)).attr("y", y(b.length)).attr("height", 220 - y(b.length)).attr("fill", "var(--series-1)").attr("opacity", 0.7));
        const qmax = 2 ** (st.bits - 1) - 1, s = Math.max(...w.map(Math.abs)) / qmax;
        for (let k = -qmax - 1; k <= qmax; k++) { const v = k * s; if (Math.abs(v) <= ext) svg.append("line").attr("x1", x(v)).attr("x2", x(v)).attr("y1", 222).attr("y2", 236).attr("stroke", "var(--series-4)").attr("stroke-width", st.bits === 8 ? 0.4 : 1.6); }
        svg.append("text").attr("x", 30).attr("y", 254).attr("class", "lbl").text(`range ±${fmt(ext / 1.05, 3)} · step ${fmt(s, 4)}`);
      } else if (st.v === "bars") {
        const items = [["INT8 per-tensor", "t8", 0], [`INT${p.bits} per-tensor`, "t4", 1], [`INT${p.bits} per-channel`, "ch", 4], [`INT${p.bits} group ${p.gs}`, "gr", 5], [`AWQ (group ${p.gs})`, "awq", 3], [`GPTQ (group ${p.gs})`, "gptq", 2]];
        const lg = (v) => Math.max(0, Math.log10(v) + 7);
        el.innerHTML = `<div class="sub-cap">relative output error ‖WX − ŴX‖² / ‖WX‖² on calibration activations (log scale, shorter = better)</div>` + LLM.pbars(items.map(([l, k, c]) => ({ l, v: lg(st.err[k]), text: st.err[k].toExponential(2), color: col(c), on: k === st.hl })), { max: Math.max(...items.map(([, k]) => lg(st.err[k]))), w: 340, pct: false }) + `<div class="sub-cap" style="margin-top:12px">activation magnitude per input channel (salient channels drive AWQ)</div><svg data-r="act" viewBox="0 0 700 80" style="width:100%;height:auto"></svg>`;
        const act = st.S.X.map((r) => r.reduce((s, v) => s + Math.abs(v), 0) / r.length), mx = Math.max(...act);
        const svg = d3.select(el.querySelector('[data-r="act"]'));
        act.forEach((a, j) => svg.append("rect").attr("x", 10 + j * 21).attr("width", 17).attr("y", 70 - (a / mx) * 60).attr("height", (a / mx) * 60).attr("fill", st.S.sal.includes(j) ? "var(--series-4)" : "var(--series-1)").attr("opacity", 0.8));
      } else {
        const N = +lab.val("N");
        const rows = [["BF16", 16], ["FP8 / INT8", 8], ["INT4 + group scales", 4.25], ["3-bit", 3.25]];
        el.innerHTML = `<div class="sub-cap">weights for a ${LLM.fmtNum(N)}-parameter model</div>` + LLM.pbars(rows.map(([l, b]) => ({ l, v: (N * b) / 8, text: LLM.fmtBytes((N * b) / 8) })), { w: 320, pct: false }) + `<div class="note" style="margin-top:8px">80 GB GPU fits ≈ ${LLM.fmtNum(80e9 / 2)} params in BF16, ≈ ${LLM.fmtNum((80e9 * 8) / 4.25)} at INT4 (before KV cache).</div>`;
      }
      lab.readout(`<div class="kv"><span>INT${p.bits} group ${p.gs} error</span><b>${st.err.gr.toExponential(2)}</b><span>AWQ</span><b>${st.err.awq.toExponential(2)}</b><span>GPTQ</span><b>${st.err.gptq.toExponential(2)}</b></div><div class="note">Toy layer (16×32) with synthetic outliers; real results depend on model and calibration data.</div>`);
    }
    lab.watch(["bits", "gs", "outl", "seed", "N"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("quantization", {
    traits: { stage: "inference", year: "2022", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Symmetric quantisation", tex: "\\hat w=s\\cdot\\operatorname{clip}(\\lfloor w/s\\rceil,-2^{b-1},2^{b-1}-1)" },
      { name: "Asymmetric (zero-point)", tex: "\\hat w=s\\,(q-z),\\ q=\\lfloor w/s\\rceil+z" },
      { name: "GPTQ update", tex: "\\delta_F=-\\frac{w_q-\\operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}}\\,(H_F^{-1})_{:,q}" },
      { name: "AWQ scaling", tex: "\\mathbf s^*=\\arg\\min_{\\mathbf s}\\big\\lVert Q(W\\operatorname{diag}(\\mathbf s))(\\operatorname{diag}(\\mathbf s)^{-1}X)-WX\\big\\rVert" },
    ],
    complexity: { train: "calibration: minutes to hours", predict: "\\approx\\text{bytes ratio speed-up when memory-bound}", memory: "N\\,b/8", note: "Weight-only quantisation helps decoding (memory-bound); weight+activation (W8A8, FP8) also speeds compute-bound prefill." },
    history: [
      { year: "2018", text: "<b>Jacob et al.</b>: integer-arithmetic-only inference (INT8)." },
      { year: "2022", text: "<b>Dettmers et al.</b>: LLM.int8() (outlier features); <b>Frantar et al.</b>: GPTQ; <b>Xiao et al.</b>: SmoothQuant." },
      { year: "2023", text: "<b>Lin et al.</b>: AWQ; llama.cpp GGUF k-quants; <b>QLoRA</b> NF4." },
      { year: "2024", text: "QuIP#, AQLM push to 2–3 bits; FP8 inference mainstream on H100; DeepSeek-V3 trains in FP8." },
      { year: "2025-26", text: "MXFP4/NVFP4 hardware formats; gpt-oss releases MXFP4 weights; DeepSeek V4 ships FP4 experts." },
    ],
    libraries: [["AutoAWQ / llm-compressor", "oneshot(model, recipe=GPTQModifier(scheme='W4A16'))"], ["bitsandbytes", "load_in_8bit / load_in_4bit"], ["llama.cpp", "llama-quantize model.gguf Q4_K_M"], ["vLLM", "--quantization awq | gptq | fp8"]],
    related: [{ id: "distributed-training", why: "number formats" }, { id: "lora", why: "QLoRA's NF4" }, { id: "kv-cache", why: "quantising the cache" }, { id: "serving", why: "throughput and cost" }],
  });

  MLApp.register({
    id: "quantization",
    name: "Quantisation (INT8/INT4, GPTQ, AWQ)",
    category: "Inference & Serving",
    tagline: "fewer bits per weight, without breaking the model",
    description: "Quantise a real weight matrix and measure the output error: per-tensor INT8 vs INT4, per-channel and per-group scales, how outliers stretch the grid, AWQ's activation-aware scaling of salient channels, and GPTQ's column-by-column error compensation computed with a Hessian from calibration data.",
    info: {
      type: "Inference optimisation - represent weights (and sometimes activations or KV cache) with low-precision numbers.",
      scenario: "Running large models on fewer or smaller GPUs, laptops and phones; increasing serving throughput; QLoRA fine-tuning.",
      inputs: "A trained model (BF16), optionally calibration data.",
      output: "A model with 8-, 4- or fewer-bit weights plus scales.",
      intuition: {
        definition: "Neural networks tolerate noise in their weights. Rounding each weight to one of a few levels saves memory and bandwidth. The art is choosing scales (per tensor, channel or group) and correcting the rounding so the layer's outputs, not just its weights, stay close to the original.",
        steps: ["Choose bits and granularity (e.g. INT4, group 128).", "Compute scales (and zero-points).", "Round weights (RTN), or…", "…use calibration activations to protect salient weights (AWQ) or compensate error (GPTQ).", "Run with dequantising kernels."],
        applications: ["Local LLMs (GGUF Q4)", "Cost-efficient GPU serving (AWQ/GPTQ, FP8)", "QLoRA fine-tuning", "MoE expert compression (MXFP4)"],
      },
      math: [
        { title: "Scale", formula: "s = max|w| / (2^{b−1} − 1)", note: "Symmetric absmax." },
        { title: "Error", formula: "|w − ŵ| ≤ s/2", note: "Outliers raise s for everyone in the group." },
        { title: "Group overhead", formula: "16-bit scale per g weights", note: "g = 128 adds 0.125 bits; with zero-points ~0.25." },
        { title: "Output-aware objective", formula: "min ‖WX − ŴX‖²", note: "What GPTQ and AWQ optimise." },
      ],
      pipeline: [{ label: "BF16 weights" }, { label: "calibration X" }, { label: "scales" }, { label: "round + compensate" }, { label: "INT4 model", accent: "green" }],
      decisionFunction: { text: "ŵ = s·round(w/s) with s per group", mechanism: "A piecewise-constant approximation of each weight; smaller groups mean tighter ranges." },
      assumptions: [{ name: "Calibration data is representative", why: "GPTQ/AWQ fit to it.", check: "Use a few hundred samples of your domain." }],
      regularization: [{ name: "SmoothQuant", formula: "move outlier scale from activations to weights", note: "Enables W8A8." }, { name: "LLM.int8()", formula: "keep outlier features in FP16", note: "Mixed-precision decomposition." }, { name: "QAT", formula: "train with fake quantisation", note: "Best for very low bits; costly." }, { name: "Rotation (QuaRot, SpinQuant)", formula: "Hadamard rotations remove outliers", note: "Good 4-bit activations." }],
      hyperparameters: [{ name: "bits", range: "2 - 8", increasing: "Accuracy, memory.", strategy: "4-bit weights is the sweet spot for most models." }, { name: "group size", range: "32 - 128", increasing: "Smaller overhead, larger error.", strategy: "128 typical, 32–64 at ≤ 3 bits." }],
      metrics: ["Perplexity delta vs BF16", "Task accuracy delta", "Tokens/s and memory"],
      typicalUses: ["Deployment"],
      diagnostics: ["Perplexity blow-up at 4-bit → outliers; use AWQ/GPTQ or rotations.", "Slow despite quantisation → kernels missing for your GPU or batch too large (compute-bound)."],
      advantages: ["2–4× less memory", "Faster memory-bound decoding", "Runs big models on modest hardware"],
      limitations: [{ name: "Accuracy loss at ≤ 3 bits", note: "", fix: "advanced methods or QAT." }, { name: "Kernel support", note: "speed depends on hardware", fix: "use formats your GPU accelerates." }],
      pitfalls: [{ problem: "Quantising embeddings/LM head aggressively", solution: "Often kept at higher precision." }, { problem: "Comparing perplexity across different calibration sets", solution: "Fix the evaluation data." }],
      workedExample: {
        setup: "Group weights (0.02, −0.04, 0.01, 0.30), INT4 symmetric (levels −8…7).",
        steps: ["s = 0.30/7 = 0.0429.", "q = round(w/s) = (0, −1, 0, 7).", "ŵ = (0, −0.043, 0, 0.30): two small weights collapse to 0 because of the outlier.", "Splitting the outlier into its own group would let the others use s = 0.04/7."],
        result: "Outlier → coarse grid → small weights lost",
      },
      quickRef: [{ name: "s", formula: "max|w|/(2^{b−1}−1)" }, { name: "INT4 + g128", formula: "≈ 4.25 bits" }, { name: "Speed-up", formula: "≈ bytes ratio (decode)" }],
      code: `from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus",
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        output_dir="llama-3.1-8b-w4a16", num_calibration_samples=512)`,
      whyChain: [
        { q: "Why does 4-bit work at all with only 16 levels?", a: "Errors are small and mostly independent across many weights; each output is a sum over thousands of products, so rounding noise averages out, especially with per-group scales and error compensation." },
        { q: "Why does quantisation speed up decoding?", a: "Decoding reads every weight once per token and is limited by memory bandwidth; 4-bit weights are a quarter of the bytes of BF16." },
      ],
    },
    mount,
  });
})();
