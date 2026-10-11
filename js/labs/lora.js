(() => {
  const { ui, col, fmt, esc } = Lab;
  const D = 16;
  const NF4 = [-1, -0.6961928, -0.52507305, -0.39491749, -0.28444138, -0.18477343, -0.09105004, 0, 0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1];
  function nf4(W, block = 16) {
    const flat = W.flat(), out = [];
    for (let i = 0; i < flat.length; i += block) {
      const blk = flat.slice(i, i + block), s = Math.max(...blk.map(Math.abs)) || 1;
      for (const v of blk) { const x = v / s; let best = NF4[0]; for (const q of NF4) if (Math.abs(q - x) < Math.abs(best - x)) best = q; out.push(best * s); }
    }
    return W.map((r, i) => r.map((_, j) => out[i * r.length + j]));
  }
  const matmulT = (A, B) => A.map((r) => B.map((c) => LLM.dot(r, c))); // A (m×k) · Bᵀ where B (n×k)
  function run(P) {
    const W0 = LLM.randMat(D, D, 11, 0.5);
    // true task update has rank 2
    const U = LLM.randMat(D, 2, 21, 0.8), V = LLM.randMat(2, D, 22, 0.8);
    const dW = LLM.matmul(U, V);
    const Wt = W0.map((r, i) => r.map((v, j) => v + dW[i][j]));
    const Wb = P.qlora ? nf4(W0) : W0;
    const R = LLM.rng(P.seed);
    let A = LLM.randMat(P.r, D, P.seed + 5, 1 / Math.sqrt(D)), B = Array.from({ length: D }, () => new Array(P.r).fill(0));
    let Wf = Wb.map((r) => r.slice()); // full fine-tune comparison
    const s = P.alpha / P.r;
    const snaps = [];
    const ck = new Set(Lab.checkpoints(P.steps, 40));
    const evalX = Array.from({ length: 64 }, () => Array.from({ length: D }, () => R.randn()));
    const loss = (Wfun) => { let L = 0; for (const x of evalX) { const yp = LLM.matvec(Wfun, x), y = LLM.matvec(Wt, x); L += yp.reduce((a, v, i) => a + (v - y[i]) ** 2, 0); } return L / evalX.length / D; };
    for (let t = 0; t <= P.steps; t++) {
      const BA = LLM.matmul(B, A).map((r) => r.map((v) => v * s));
      const Weff = Wb.map((r, i) => r.map((v, j) => v + BA[i][j]));
      if (ck.has(t)) snaps.push({ t, A: A.map((r) => r.slice()), B: B.map((r) => r.slice()), BA, loss: loss(Weff), full: loss(Wf) });
      if (t === P.steps) break;
      const X = Array.from({ length: 16 }, () => Array.from({ length: D }, () => R.randn()));
      const G = Array.from({ length: D }, () => new Array(D).fill(0)), Gf = Array.from({ length: D }, () => new Array(D).fill(0));
      for (const x of X) {
        const y = LLM.matvec(Wt, x), e = LLM.matvec(Weff, x).map((v, i) => v - y[i]), ef = LLM.matvec(Wf, x).map((v, i) => v - y[i]);
        for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) { G[i][j] += (2 * e[i] * x[j]) / X.length / D; Gf[i][j] += (2 * ef[i] * x[j]) / X.length / D; }
      }
      const dB = LLM.matmul(G, LLM.T(A)).map((r) => r.map((v) => v * s));
      const dA = LLM.matmul(LLM.T(B), G).map((r) => r.map((v) => v * s));
      const clipN = (M, c) => { const n = Math.sqrt(M.flat().reduce((a, v) => a + v * v, 0)); return n > c ? M.map((r) => r.map((v) => (v * c) / n)) : M; };
      const cB = clipN(dB, 2), cA = clipN(dA, 2);
      B = B.map((r, i) => r.map((v, j) => v - P.lr * cB[i][j]));
      A = A.map((r, i) => r.map((v, j) => v - P.lr * cA[i][j]));
      Wf = Wf.map((r, i) => r.map((v, j) => v - P.lr * Gf[i][j]));
    }
    return { W0, Wb, dW, snaps };
  }
  function buildFrames(P) {
    const Rn = run(P);
    const frames = [];
    const full = D * D, lora = P.r * 2 * D;
    frames.push({ phase: "idea", major: true, title: "LoRA: freeze W, learn a low-rank update ΔW = B·A", text: `Fine-tuning changes weights by a ΔW that is approximately low-rank. LoRA (Hu et al., 2021) trains only two thin matrices: A (r × d) and B (d × r). Here d = ${D}, r = ${P.r}: ${lora} trainable numbers instead of ${full} (${((lora / full) * 100).toFixed(0)}%). At 4096 × 4096 with r = 16 the ratio is under 1%.`, tex: "h=W_0x+\\frac{\\alpha}{r}BAx,\\quad B\\in\\mathbb R^{d\\times r},\\ A\\in\\mathbb R^{r\\times d}", st: { s: 0 } });
    frames.push({ phase: "idea", title: "Initialise B = 0, so training starts exactly at the base model", text: "A is random, B is zero, so BA = 0 and the adapted model initially equals the base model. Gradients flow into B first, then into A. The α/r factor keeps the update scale comparable when you change r.", tex: "B_0=0\\ \\Rightarrow\\ \\Delta W_0=0", st: { s: 0 } });
    Rn.snaps.forEach((sn, i) => { if (i === 0) return; frames.push({ phase: "train", major: i === 1, title: `Step ${sn.t}: LoRA loss ${fmt(sn.loss, 4)} · full fine-tune ${fmt(sn.full, 4)}`, text: P.r < 2 ? "Rank 1 cannot represent the rank-2 change the task needs: the loss plateaus above zero. Raise r." : P.qlora ? "QLoRA: the frozen base is stored in 4-bit NF4 (some error), yet the adapter trained in BF16 on top learns the task and partly compensates for quantisation error." : "BA converges toward the true ΔW (compare the heatmaps). Low-rank adapters match full fine-tuning when the needed change is low-rank, which empirically it often is.", tex: "\\min_{A,B}\\ \\mathcal L\\big(W_0+\\tfrac{\\alpha}{r}BA\\big)", st: { s: i }, m: { lora: sn.loss, full: sn.full } }); });
    frames.push({ phase: "merge", major: true, title: "Deploy: merge BA into W (zero extra latency) or keep adapters swappable", text: "Because the update is linear, W' = W₀ + (α/r)BA can be merged after training. Or keep a library of small adapters (MBs each) and hot-swap them on one base model per request (multi-LoRA serving in vLLM/S-LoRA).", tex: "W'=W_0+\\tfrac{\\alpha}{r}BA", st: { s: Rn.snaps.length - 1, merged: true } });
    return { frames, Rn };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "lora", fps: 2, plane: false,
      stageHTML: `<div class="html-stage"><div class="g4" data-r="mats"></div><div class="note" data-r="cap" style="margin-top:8px"></div></div>`,
      legend: ui.legend([["var(--series-1)", "positive"], ["var(--series-2)", "negative"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "LoRA", html: ui.range("r", "rank r", 1, 8, 1, 4) + ui.range("alpha", "scaling α", 1, 32, 1, 8) + ui.check("qlora", "QLoRA: 4-bit NF4 frozen base", false) },
        { title: "training", html: ui.range("lr", "learning rate", 0.02, 0.6, 0.02, 0.2) + ui.range("steps", "steps", 100, 1200, 50, 600) + ui.range("seed", "seed", 1, 20, 1, 1) },
        { title: "real model calculator", html: ui.select("model", "model", [[8, "8B (Llama-3-8B-like)"], [70, "70B"], [405, "405B"]], 8) + ui.select("method", "method", [["full", "full fine-tune (BF16 + Adam)"], ["lora", "LoRA (BF16 base)"], ["qlora", "QLoRA (4-bit base)"]], "qlora") + `<div data-r="calc"></div>` },
      ],
      phases: { idea: { label: "idea", color: 4 }, train: { label: "training", color: 2 }, merge: { label: "merge / serve", color: 0 } },
      charts: [{ id: "l", title: "loss: LoRA vs full fine-tuning (log)", logY: true, series: [{ key: "lora", label: "LoRA", color: col(2) }, { key: "full", label: "full FT", color: col(4), dash: "4 3" }] }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ r: lab.val("r"), alpha: lab.val("alpha"), qlora: lab.val("qlora"), lr: lab.val("lr"), steps: lab.val("steps"), seed: lab.val("seed") });
    function calc() {
      const N = +lab.val("model") * 1e9, m = lab.val("method");
      const L = N === 8e9 ? 32 : N === 70e9 ? 80 : 126, d = N === 8e9 ? 4096 : N === 70e9 ? 8192 : 16384;
      const loraParams = L * 7 * 2 * d * 16; // r=16 on q,k,v,o,gate,up,down (approx d×d shapes)
      const mem = m === "full" ? 16 * N : m === "lora" ? 2 * N + 16 * loraParams : 0.55 * N + 16 * loraParams;
      lab.R("calc").innerHTML = `<div class="kv"><span>trainable params</span><b>${m === "full" ? LLM.fmtNum(N) : LLM.fmtNum(loraParams)}</b><span>≈ memory (excl. activations)</span><b>${LLM.fmtBytes(mem)}</b><span>adapter file</span><b>${m === "full" ? "full checkpoint" : LLM.fmtBytes(loraParams * 2)}</b></div><div class="note">LoRA r = 16 on all linear layers (approximate shapes). QLoRA ≈ 0.5 B/param for NF4 weights + constants.</div>`;
    }
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); calc(); }
    function render(f) {
      const sn = R.Rn.snaps[f.st.s];
      const box = lab.R("mats"); box.innerHTML = "";
      const mk = (title, M, sub, range) => { const d = document.createElement("div"); d.className = "box"; d.innerHTML = `<h5>${title}</h5><div class="sub-cap">${sub}</div>`; const h = document.createElement("div"); d.appendChild(h); box.appendChild(d); Lab.matrix(h, { cell: 9, labelW: 2, labelH: 2, showValues: false, maxW: 170 }).set(M, { rowL: [], colL: [], range }); };
      const rg = (M) => { const m = Math.max(1e-6, ...M.flat().map(Math.abs)); return [-m, m]; };
      const scale = Math.max(...R.Rn.dW.flat().map(Math.abs));
      mk(P().qlora ? "W₀ (NF4, frozen)" : "W₀ (frozen)", R.Rn.Wb, `${D}×${D} = ${D * D}`, rg(R.Rn.Wb));
      mk("B (trainable)", sn.B, `${D}×${P().r}`, rg(sn.B.length ? sn.B : [[1]]));
      mk("A (trainable)", sn.A, `${P().r}×${D}`, rg(sn.A));
      mk(f.st.merged ? "merged ΔW = (α/r)BA" : "(α/r)·BA vs target", sn.BA, `target rank 2 · max |ΔW*| ${fmt(scale, 2)}`, [-scale, scale]);
      lab.R("cap").innerHTML = P().qlora ? `NF4 quantisation error of W₀: mean |W − Q(W)| = ${fmt(R.Rn.W0.flat().reduce((s, v, i) => s + Math.abs(v - R.Rn.Wb.flat()[i]), 0) / (D * D), 4)}` : `trainable: ${2 * D * P().r} of ${D * D + 2 * D * P().r} parameters`;
      const err = Math.sqrt(sn.BA.flat().reduce((s, v, i) => s + (v - R.Rn.dW.flat()[i]) ** 2, 0) / (D * D));
      lab.readout(`<div class="kv"><span>rank r</span><b>${P().r}</b><span>α/r</span><b>${fmt(P().alpha / P().r, 2)}</b><span>LoRA loss</span><b>${fmt(sn.loss, 4)}</b><span>‖BA − ΔW*‖ (RMS)</span><b>${fmt(err, 4)}</b></div>`);
    }
    lab.watch(["r", "alpha", "qlora", "lr", "steps", "seed"], () => rebuild("end"));
    lab.watch(["model", "method"], calc);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("lora", {
    traits: { stage: "training", year: "2021", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "LoRA forward", tex: "h=W_0x+\\frac{\\alpha}{r}BAx" },
      { name: "Trainable parameters", tex: "r(d_{\\text{in}}+d_{\\text{out}})\\ \\text{vs}\\ d_{\\text{in}}d_{\\text{out}}" },
      { name: "Merge", tex: "W'=W_0+\\tfrac{\\alpha}{r}BA" },
      { name: "NF4 quantisation (QLoRA)", tex: "W\\approx s_b\\cdot q_{\\text{NF4}}(W/s_b),\\ s_b=\\max_{i\\in b}|W_i|" },
    ],
    complexity: { train: "\\approx\\text{forward/backward of base} + O(r\\,d)", predict: "0\\ \\text{extra after merging}", memory: "base weights + O(L\\,r\\,d)\\ \\text{trainable state}", note: "Optimizer state shrinks by ~1000×, which is why a 7B model can be fine-tuned on one consumer GPU with QLoRA." },
    history: [
      { year: "2019", text: "<b>Houlsby et al.</b>: adapter layers for parameter-efficient transfer." },
      { year: "2020", text: "<b>Aghajanyan et al.</b>: intrinsic dimensionality: fine-tuning works in tiny subspaces." },
      { year: "2021", text: "<b>Hu et al.</b> (Microsoft): LoRA." },
      { year: "2023", text: "<b>Dettmers et al.</b>: QLoRA (NF4, double quantisation, paged optimizers): 65B fine-tuning on a 48 GB GPU." },
      { year: "2024", text: "Variants: <b>DoRA</b> (weight-decomposed), <b>LoRA+</b>, <b>PiSSA</b>, rsLoRA; multi-LoRA serving (S-LoRA, vLLM)." },
    ],
    libraries: [["PEFT", "LoraConfig(r=16, lora_alpha=32, target_modules='all-linear'); get_peft_model(model, cfg)"], ["bitsandbytes", "BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4')"], ["Unsloth", "fast LoRA/QLoRA kernels"], ["vLLM", "--enable-lora --max-loras 8", "serve many adapters on one base"]],
    related: [{ id: "peft", why: "other parameter-efficient methods" }, { id: "quantization", why: "NF4 and 4-bit weights" }, { id: "sft", why: "what LoRA is usually used for" }, { id: "distillation", why: "forgetting and alternatives" }],
  });

  MLApp.register({
    id: "lora",
    name: "LoRA & QLoRA",
    category: "Fine-tuning",
    tagline: "ΔW = B·A, trained live",
    description: "Train a LoRA adapter live: the base matrix W₀ stays frozen while two thin matrices B and A learn a low-rank update that matches a hidden target change. Vary the rank and α, compare with full fine-tuning, switch on QLoRA's 4-bit NF4 base, and estimate memory for real 8B–405B models.",
    info: {
      type: "Parameter-efficient fine-tuning - low-rank adaptation of frozen weight matrices.",
      scenario: "The default way to fine-tune LLMs on limited hardware: domain adaptation, style, instruction tuning of open models, per-customer adapters.",
      inputs: "A frozen pre-trained model, target modules (attention and/or MLP projections), rank r, scale α.",
      output: "Small adapter matrices (MBs) that can be merged into the base or swapped at serving time.",
      intuition: {
        definition: "The change fine-tuning makes to a big weight matrix tends to live in a small subspace. LoRA forces it to: the update is the product of a tall-thin and a short-wide matrix. You train only those, keep the base frozen, and save optimizer memory by orders of magnitude.",
        steps: ["Pick target layers (often all linear layers).", "Add B (d×r, zero-init) and A (r×d, random) per layer.", "Train A, B with the task loss; base stays frozen.", "Scale the update by α/r.", "Merge W₀ + (α/r)BA, or serve adapters separately."],
        applications: ["Domain-specific assistants", "Per-tenant customisation", "Instruction/RL fine-tuning on a budget", "Diffusion model styles (LoRA started a wave there too)"],
      },
      math: [
        { title: "Update", formula: "ΔW = (α/r) B A, rank ≤ r", note: "r ≪ d (4–64 typical)." },
        { title: "Parameters", formula: "r(d_in + d_out)", note: "4096×4096 with r = 16: 131k vs 16.8M (0.8%)." },
        { title: "Initialisation", formula: "B = 0, A ∼ N(0, σ²)", note: "Training starts at the base model." },
        { title: "QLoRA", formula: "W₀ in NF4, adapters in BF16", note: "Backprop through dequantised weights." },
      ],
      pipeline: [{ label: "frozen W₀" }, { label: "+ B·A" }, { label: "train A, B" }, { label: "merge or swap", accent: "green" }],
      decisionFunction: { text: "h = W₀x + (α/r)B(Ax)", mechanism: "A projects the input into r dimensions, B maps back; the adapter adds a correction to the frozen layer's output." },
      lossFunction: { text: "Same task loss (SFT, DPO, GRPO…) over A, B only", mechanism: "Gradients reach A and B through the frozen network." },
      assumptions: [{ name: "Needed change is low-rank", why: "Otherwise LoRA under-fits.", check: "Compare with higher r or full FT on a held-out set." }],
      regularization: [{ name: "DoRA", formula: "split magnitude and direction", note: "Closer to full FT at low rank." }, { name: "rsLoRA", formula: "scale α/√r", note: "Stable at high rank." }, { name: "LoRA dropout", formula: "dropout on adapter input", note: "Mild regularisation." }, { name: "Double quantisation", formula: "quantise the quantisation constants", note: "QLoRA saves ~0.37 bits/param more." }],
      hyperparameters: [{ name: "rank r", range: "4 - 128", increasing: "More capacity, more memory.", strategy: "8–32 typical; raise for big domain shifts." }, { name: "α", range: "r - 2r", increasing: "Larger effective step.", strategy: "α = 2r is common." }, { name: "target modules", range: "q,v … all-linear", increasing: "Better quality.", strategy: "all-linear usually wins." }, { name: "learning rate", range: "1e-4 - 3e-4", increasing: "Faster.", strategy: "≈ 10× full-FT LR." }],
      metrics: ["Task loss/accuracy vs full fine-tune", "Base-capability regression", "Adapter size"],
      typicalUses: ["Fine-tuning on one GPU", "Multi-tenant adapters"],
      diagnostics: ["Plateau above full-FT loss → raise r or add MLP targets.", "Instability → lower LR or α."],
      advantages: ["~100–1000× fewer trainable parameters", "No inference overhead after merge", "Less catastrophic forgetting than full FT", "Swappable adapters"],
      limitations: [{ name: "Capacity limit", note: "large knowledge injection is hard", fix: "higher rank, continued pre-training." }, { name: "QLoRA speed", note: "dequantisation overhead", fix: "optimised kernels." }],
      pitfalls: [{ problem: "Merging adapters into a quantised base", solution: "Merge into the full-precision base, then re-quantise." }, { problem: "Mismatched base version", solution: "Adapters only work with the exact base they were trained on." }],
      workedExample: {
        setup: "One 4096×4096 projection, r = 16, α = 32.",
        steps: ["Full fine-tune: 16.8M trainable weights (+ 2× for Adam states).", "LoRA: A is 16×4096, B is 4096×16 → 131,072 weights.", "Ratio 0.78%; Adam state shrinks by the same factor.", "Scale α/r = 2 multiplies BA's output."],
        result: "131k trainable instead of 16.8M",
      },
      quickRef: [{ name: "ΔW", formula: "(α/r)BA" }, { name: "Init", formula: "B = 0" }, { name: "Params", formula: "r(d_in+d_out)" }],
      code: `from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="bfloat16")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", quantization_config=bnb)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.05))
model.print_trainable_parameters()`,
      whyChain: [
        { q: "Why initialise B to zero?", a: "So BA = 0 and the adapted model starts identical to the base model; training only moves it as far as the data requires." },
        { q: "Why does LoRA forget less?", a: "The base weights are untouched and the update is constrained to a low-rank subspace, so most of the original function is preserved (Biderman et al., 2024: 'LoRA learns less and forgets less')." },
      ],
    },
    mount,
  });
})();
