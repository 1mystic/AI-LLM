(() => {
  const { ui, col, fmt, esc } = Lab;
  const FORMATS = [
    { id: "fp32", name: "FP32", s: 1, e: 8, m: 23 },
    { id: "bf16", name: "BF16", s: 1, e: 8, m: 7 },
    { id: "fp16", name: "FP16", s: 1, e: 5, m: 10 },
    { id: "e4m3", name: "FP8 E4M3", s: 1, e: 4, m: 3 },
    { id: "e5m2", name: "FP8 E5M2", s: 1, e: 5, m: 2 },
    { id: "fp4", name: "FP4 E2M1", s: 1, e: 2, m: 1 },
  ];
  function quant(x, f) {
    if (x === 0) return 0;
    const bias = 2 ** (f.e - 1) - 1;
    const sign = Math.sign(x), a = Math.abs(x);
    let ex = Math.floor(Math.log2(a));
    const maxE = f.id === "e4m3" ? 8 : f.id === "fp4" ? 2 : 2 ** f.e - 2 - bias;
    const minE = 1 - bias;
    ex = Math.max(minE, Math.min(maxE, ex));
    const step = 2 ** (ex - f.m);
    let q = Math.round(a / step) * step;
    const maxV = f.id === "e4m3" ? 448 : f.id === "fp4" ? 6 : (2 - 2 ** -f.m) * 2 ** maxE;
    q = Math.min(q, maxV);
    return sign * q;
  }
  const range = (f) => { const bias = 2 ** (f.e - 1) - 1; const maxE = f.id === "e4m3" ? 8 : f.id === "fp4" ? 2 : 2 ** f.e - 2 - bias; return { max: f.id === "e4m3" ? 448 : f.id === "fp4" ? 6 : (2 - 2 ** -f.m) * 2 ** maxE, minNormal: 2 ** (1 - bias) }; };
  function mem(P) {
    const N = P.N * 1e9, G = P.G;
    const w = 2 * N, g = 2 * N, opt = 12 * N; // fp32 master + m + v
    const z = P.zero, tp = P.tp, pp = P.pp;
    const dp = Math.max(1, Math.floor(G / (tp * pp)));   // ZeRO shards over the data-parallel group
    const perGPU = { weights: z >= 3 ? w / dp : w, grads: z >= 2 ? g / dp : g, optimizer: z >= 1 ? opt / dp : opt };
    for (const k in perGPU) perGPU[k] /= tp * pp;
    const act = P.act * 1e9 / (tp * pp) * (P.ckpt ? 0.15 : 1);
    perGPU.activations = act;
    return perGPU;
  }
  function buildFrames(P) {
    const frames = [];
    frames.push({ phase: "formats", major: true, title: "Number formats: trading precision and range for speed and memory", text: "A float stores sign, exponent (range) and mantissa (precision). BF16 keeps FP32's 8-bit exponent (same range) with fewer mantissa bits, so it rarely overflows: the default for training. FP8 roughly doubles tensor-core throughput again; FP4 (MXFP4/NVFP4 with per-block scales) is used for inference and increasingly for parts of training.", tex: "x=(-1)^s\\cdot 2^{e-\\text{bias}}\\cdot(1.m)", st: { v: "formats" } });
    frames.push({ phase: "formats", title: `Rounding ${P.x} in each format`, text: "Fewer mantissa bits mean coarser steps; fewer exponent bits mean small values underflow and large ones saturate. Low-precision training keeps a high-precision master copy of weights and uses scaling factors (per tensor or per block) to keep values in range.", tex: "\\epsilon_{\\text{machine}}=2^{-m}", st: { v: "round" } });
    const M = mem(P);
    frames.push({ phase: "memory", major: true, title: `Memory for a ${P.N}B-parameter model with Adam: ≈ 16 bytes per parameter`, text: `BF16 weights (2 B) + BF16 gradients (2 B) + FP32 master weights, momentum and variance (4 + 4 + 4 B). For ${P.N}B parameters that is ${LLM.fmtBytes(16 * P.N * 1e9)} before activations, far more than one GPU holds.`, tex: "\\underbrace{2}_{w}+\\underbrace{2}_{\\nabla}+\\underbrace{4+4+4}_{\\text{Adam (FP32)}}=16\\ \\text{bytes/param}", st: { v: "mem", zero: 0 } });
    frames.push({ phase: "dp", major: true, title: `Data parallelism across ${P.G} GPUs: same model, different batches`, text: "Each GPU holds a full copy, processes its own slice of the batch, and gradients are averaged with an all-reduce every step. Simple and efficient, but memory per GPU does not shrink at all.", tex: "g=\\frac1G\\sum_{i=1}^G g_i\\quad(\\text{all-reduce})", st: { v: "grid", mode: "dp" } });
    [1, 2, 3].forEach((z) => frames.push({ phase: "zero", major: z === 1, title: `ZeRO stage ${z}: shard ${z === 1 ? "optimizer states" : z === 2 ? "optimizer states + gradients" : "optimizer states + gradients + weights (≈ FSDP)"}`, text: z === 1 ? "Each GPU keeps only 1/G of the Adam states and updates only its shard, then the updated weights are gathered. Removes the biggest chunk (12 of 16 bytes)." : z === 2 ? "Gradients are reduce-scattered so each GPU keeps only the shard it needs for its optimizer update." : "Weights themselves are sharded and gathered layer by layer just in time for forward and backward. Memory per GPU ≈ 16N/G, at the cost of more communication.", tex: z === 3 ? "\\text{mem/GPU}\\approx\\frac{16N}{G}+\\text{activations}" : z === 2 ? "\\text{mem/GPU}\\approx 2N+\\frac{14N}{G}" : "\\text{mem/GPU}\\approx 4N+\\frac{12N}{G}", st: { v: "mem", zero: z } }));
    frames.push({ phase: "tp", major: true, title: `Tensor parallelism (×${P.tp}): split each matrix across GPUs`, text: "Megatron-style: split attention heads and the MLP's hidden dimension across GPUs inside a layer; partial results are combined with all-reduces twice per layer. Needs very fast links (NVLink), so it stays within one server.", tex: "Y=XW=X[W_1\\,W_2]=[XW_1\\;XW_2]", st: { v: "grid", mode: "tp" } });
    frames.push({ phase: "pp", major: true, title: `Pipeline parallelism (×${P.pp}): different layers on different GPUs`, text: "Layers are split into stages; micro-batches flow through like an assembly line. The idle 'bubble' at start and end shrinks as the number of micro-batches grows (bubble fraction ≈ (p − 1)/(m + p − 1)).", tex: "\\text{bubble}\\approx\\frac{p-1}{m+p-1}", st: { v: "pipe" } });
    frames.push({ phase: "3d", major: true, title: "3D (and 4D/5D) parallelism: combine them", text: `Frontier runs combine data (with ZeRO/FSDP), tensor, pipeline, expert (MoE) and context (long sequences) parallelism. Your settings: DP ${Math.max(1, Math.floor(P.G / (P.tp * P.pp)))} × TP ${P.tp} × PP ${P.pp} = ${Math.max(1, Math.floor(P.G / (P.tp * P.pp))) * P.tp * P.pp} GPUs.`, tex: "G=\\text{DP}\\times\\text{TP}\\times\\text{PP}\\,(\\times\\text{EP}\\times\\text{CP})", st: { v: "mem", zero: P.zero, final: true } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "dist", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "number formats", html: ui.range("x", "value to round", 0.001, 500, 0.001, 3.14159) },
        { title: "model & cluster", html: ui.range("N", "parameters (billions)", 1, 700, 1, 70) + ui.select("G", "GPUs", [[8, "8"], [64, "64"], [512, "512"], [2048, "2,048"]], 64) + ui.select("zero", "ZeRO stage (final view)", [[0, "none"], [1, "1"], [2, "2"], [3, "3 / FSDP"]], 3) + ui.select("tp", "tensor parallel", [[1, "1"], [2, "2"], [4, "4"], [8, "8"]], 8) + ui.select("pp", "pipeline parallel", [[1, "1"], [2, "2"], [4, "4"], [8, "8"]], 1) + ui.range("act", "activations per sequence-batch (GB)", 1, 200, 1, 60) + ui.check("ckpt", "activation checkpointing", true) },
      ],
      phases: { formats: { label: "number formats", color: 4 }, memory: { label: "memory", color: 1 }, dp: { label: "data parallel", color: 0 }, zero: { label: "ZeRO / FSDP", color: 2 }, tp: { label: "tensor parallel", color: 3 }, pp: { label: "pipeline", color: 5 }, "3d": { label: "combined", color: 6 } },
      panels: [{ id: "gpu", title: "memory per GPU vs an 80 GB card", html: `<div data-r="gpu"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ x: lab.val("x"), N: lab.val("N"), G: +lab.val("G"), zero: +lab.val("zero"), tp: +lab.val("tp"), pp: +lab.val("pp"), act: lab.val("act"), ckpt: lab.val("ckpt") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function gpuBar(zero) {
      const p = { ...P(), zero };
      const m = mem(p);
      lab.R("gpu").innerHTML = LLM.stack([{ label: "weights", value: m.weights / 1e9, color: "var(--series-5)" }, { label: "gradients", value: m.grads / 1e9, color: "var(--series-1)" }, { label: "optimizer (FP32)", value: m.optimizer / 1e9, color: "var(--series-7)" }, { label: "activations", value: m.activations / 1e9, color: "var(--series-3)" }], 80, { unit: "GB" }) + `<div class="note">ZeRO stage ${zero}, TP ${p.tp}, PP ${p.pp}, ${p.G} GPUs${p.ckpt ? ", checkpointing keeps ~15% of activations and recomputes the rest" : ""}. Activation memory is a rough user-set figure.</div>`;
    }
    function render(f) {
      const st = f.st, p = P(), el = lab.R("st");
      if (st.v === "formats" || st.v === "round") {
        el.innerHTML = `<table class="mini-table"><tr><th>format</th><th>bit layout (sign · exponent · mantissa)</th><th>max</th><th>step near 1</th>${st.v === "round" ? `<th>${p.x} →</th><th>rel. error</th>` : ""}</tr>${FORMATS.map((fm) => { const r = range(fm); const q = quant(p.x, fm); return `<tr><td><b>${fm.name}</b></td><td><div class="bitrow">${'<span class="bit-s">s</span>'}${'<span class="bit-e"></span>'.repeat(fm.e)}${'<span class="bit-m"></span>'.repeat(Math.min(fm.m, 23))}</div></td><td>${r.max >= 1e6 ? r.max.toExponential(1) : fmt(r.max, 0)}</td><td>${2 ** -fm.m < 1e-4 ? (2 ** -fm.m).toExponential(1) : 2 ** -fm.m}</td>${st.v === "round" ? `<td class="mono">${q}</td><td>${p.x ? ((Math.abs(q - p.x) / p.x) * 100).toFixed(3) : 0}%</td>` : ""}</tr>`; }).join("")}</table><div class="legend-inline" style="margin-top:8px"><span><i class="bit-s"></i>sign</span><span><i class="bit-e"></i>exponent (range)</span><span><i class="bit-m"></i>mantissa (precision)</span></div><div class="note">FP8 E4M3 has no infinity and saturates at 448 (OCP spec); FP4 E2M1 represents only ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} and relies on a shared scale per small block.</div>`;
      } else if (st.v === "mem") {
        const z = st.zero;
        const m = mem({ ...p, zero: z, tp: st.final ? p.tp : 1, pp: st.final ? p.pp : 1 });
        const tot = m.weights + m.grads + m.optimizer + m.activations;
        el.innerHTML = `<div class="sub-cap">${st.final ? "your configuration" : `${p.G} GPUs, ZeRO stage ${z}, no tensor/pipeline parallelism`}</div><div class="big-num">${LLM.fmtBytes(tot)} per GPU</div>` + LLM.stack([{ label: "weights", value: m.weights / 1e9, color: "var(--series-5)" }, { label: "gradients", value: m.grads / 1e9, color: "var(--series-1)" }, { label: "optimizer", value: m.optimizer / 1e9, color: "var(--series-7)" }, { label: "activations", value: m.activations / 1e9, color: "var(--series-3)" }], 80, { unit: "GB" }) + `<div class="g4" style="margin-top:12px">${[0, 1, 2, 3].map((zz) => { const mm = mem({ ...p, zero: zz, tp: 1, pp: 1 }); const t = mm.weights + mm.grads + mm.optimizer + mm.activations; return `<div class="box${zz === z && !st.final ? " on" : ""}"><h5>ZeRO ${zz}</h5><div class="mono">${LLM.fmtBytes(t)}</div></div>`; }).join("")}</div>`;
        gpuBar(z);
      } else if (st.v === "grid") {
        const n = 8;
        const cell = (i) => st.mode === "dp" ? `full model<br><span class="dimtxt">batch ${i + 1}</span>` : `layer slice<br><span class="dimtxt">heads ${i * 4 + 1}-${i * 4 + 4}</span>`;
        el.innerHTML = `<div class="sub-cap">${st.mode === "dp" ? "8 GPUs, each with a full replica; gradients all-reduced" : "one layer's matrices split across 8 GPUs in a server (NVLink)"}</div><div class="g4">${Array.from({ length: n }, (_, i) => `<div class="box" style="text-align:center;border-color:${col(i)}"><h5>GPU ${i}</h5><div style="font-size:12px">${cell(i)}</div></div>`).join("")}</div><div class="note" style="margin-top:10px">${st.mode === "dp" ? "Communication: one all-reduce of all gradients per step (overlapped with backward)." : "Communication: all-reduce after attention and after the MLP in every layer: latency-sensitive."}</div>`;
      } else if (st.v === "pipe") {
        const S = 4, M = 8;
        let html = `<div class="sub-cap">4 pipeline stages × 8 micro-batches (forward then backward, GPipe-style)</div><div style="display:grid;grid-template-columns:60px repeat(${2 * (M + S - 1)},1fr);gap:2px;font-size:9px;font-family:var(--mono)">`;
        for (let s = 0; s < S; s++) {
          html += `<div style="align-self:center">stage ${s + 1}</div>`;
          for (let t = 0; t < 2 * (M + S - 1); t++) {
            let txt = "", c = "var(--bg-inset)";
            if (t < M + S - 1) { const mb = t - s; if (mb >= 0 && mb < M) { txt = "F" + (mb + 1); c = `color-mix(in srgb, var(--series-1) 55%, transparent)`; } }
            else { const tb = t - (M + S - 1); const mb = tb - (S - 1 - s); if (mb >= 0 && mb < M) { txt = "B" + (mb + 1); c = `color-mix(in srgb, var(--series-6) 55%, transparent)`; } }
            html += `<div style="background:${c};height:22px;border-radius:2px;display:flex;align-items:center;justify-content:center">${txt}</div>`;
          }
        }
        html += `</div><div class="note" style="margin-top:8px">Grey cells are the bubble: ${(((S - 1) / (M + S - 1)) * 100).toFixed(0)}% idle here. 1F1B and interleaved schedules (and DeepSeek's DualPipe) reduce it further.</div>`;
        el.innerHTML = html;
      }
      if (st.v !== "mem") gpuBar(p.zero);
      lab.readout(`<div class="kv"><span>model</span><b>${p.N}B params</b><span>training state (16 B/param)</span><b>${LLM.fmtBytes(16 * p.N * 1e9)}</b><span>GPUs</span><b>${p.G}</b><span>DP × TP × PP</span><b>${Math.max(1, Math.floor(p.G / (p.tp * p.pp)))} × ${p.tp} × ${p.pp}</b></div>`);
    }
    lab.watch(["x", "N", "G", "zero", "tp", "pp", "act", "ckpt"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("distributed-training", {
    traits: { stage: "training", year: "2019", level: 3, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Mixed-precision memory (Adam)", tex: "M\\approx(2+2+12)\\,N\\ \\text{bytes}" },
      { name: "ZeRO-3 / FSDP", tex: "M_{\\text{GPU}}\\approx\\frac{16N}{G}+M_{\\text{act}}" },
      { name: "Pipeline bubble", tex: "\\frac{p-1}{m+p-1}" },
      { name: "Model FLOPs utilisation", tex: "\\mathrm{MFU}=\\frac{6N\\cdot\\text{tokens/s}}{\\text{peak FLOP/s}}" },
    ],
    complexity: { train: "C/(G\\cdot\\text{peak}\\cdot\\text{MFU})\\ \\text{seconds}", predict: "-", memory: "16N/G + \\text{activations}", note: "Well-tuned large runs reach roughly 35–55% MFU; communication, pipeline bubbles and stragglers eat the rest." },
    history: [
      { year: "2017", text: "<b>Micikevicius et al.</b>: mixed-precision training with loss scaling (FP16)." },
      { year: "2018", text: "<b>Huang et al.</b>: GPipe pipeline parallelism." },
      { year: "2019", text: "<b>Shoeybi et al.</b>: Megatron-LM tensor parallelism; <b>Rajbhandari et al.</b>: ZeRO; BF16 introduced on TPUs (Kalamkar et al.)." },
      { year: "2021", text: "<b>Narayanan et al.</b>: 3D parallelism at scale (interleaved 1F1B); PyTorch FSDP follows." },
      { year: "2022", text: "<b>Micikevicius et al.</b>: FP8 formats for deep learning (E4M3/E5M2)." },
      { year: "2024", text: "<b>DeepSeek-V3</b>: FP8 mixed-precision pre-training at 671B scale and DualPipe; OCP Microscaling (MX) formats." },
      { year: "2025-26", text: "FP4 (MXFP4/NVFP4) on Blackwell: gpt-oss ships MXFP4 MoE weights; DeepSeek V4 releases FP4 experts + FP8 elsewhere." },
    ],
    libraries: [["PyTorch FSDP2", "fully_shard(model); torch.autocast('cuda', dtype=torch.bfloat16)"], ["DeepSpeed", "\"zero_optimization\": {\"stage\": 3}"], ["Megatron-Core", "--tensor-model-parallel-size 8 --pipeline-model-parallel-size 4"], ["Transformer Engine", "te.fp8_autocast(enabled=True)", "FP8/FP4 on NVIDIA GPUs"]],
    related: [{ id: "gradient-descent", why: "Adam's state is the memory" }, { id: "quantization", why: "low precision at inference" }, { id: "flash-attention", why: "activation memory savings" }, { id: "scaling-laws", why: "the compute being parallelised" }],
  });

  MLApp.register({
    id: "distributed-training",
    name: "Mixed Precision & Distributed Training",
    category: "Modern Architecture & Training",
    tagline: "FP32 → BF16 → FP8 → FP4; DP, ZeRO, TP, PP",
    description: "See the bit layouts of FP32, BF16, FP16, FP8 and FP4 and what rounding does to a number, then size the memory of training a model with Adam (≈16 bytes per parameter) and watch it shrink with ZeRO/FSDP sharding, tensor parallelism and pipeline parallelism (including the pipeline bubble).",
    info: {
      type: "Systems - how training fits huge models into GPU memory and spreads the compute over thousands of GPUs.",
      scenario: "Every pre-training and large fine-tuning run; choosing GPU counts, parallelism layout and precision.",
      inputs: "Model size, optimizer, cluster size and interconnect, sequence length and batch size.",
      output: "A parallelism plan and per-GPU memory and throughput.",
      intuition: {
        definition: "A 70B-parameter model needs over a terabyte of training state, and its training needs ~10²⁴ FLOPs. Lower-precision numbers make each FLOP cheaper and each value smaller; sharding spreads state across GPUs; tensor and pipeline parallelism split the model itself; data parallelism splits the batch.",
        steps: ["Train in BF16 (or FP8) with an FP32 master copy.", "Replicate the model for data parallelism; average gradients.", "Shard optimizer states, gradients and weights (ZeRO/FSDP).", "Split layers' matrices across GPUs in a node (TP).", "Split layers across nodes (PP); add expert/context parallelism as needed."],
        applications: ["Pre-training frontier models", "Full fine-tuning of large models", "MoE training with expert parallelism", "Long-context training with context parallelism"],
      },
      math: [
        { title: "Bytes per parameter (Adam, mixed precision)", formula: "2 + 2 + 4 + 4 + 4 = 16", note: "Weights, grads, FP32 master, m, v." },
        { title: "ZeRO stages", formula: "1: optimizer/G · 2: + grads/G · 3: + weights/G", note: "Memory falls to ≈ 16N/G." },
        { title: "Tensor parallel matmul", formula: "XW = [XW₁ XW₂]", note: "Column then row splits; all-reduce per sublayer." },
        { title: "Pipeline bubble", formula: "(p − 1)/(m + p − 1)", note: "More micro-batches m → smaller bubble." },
        { title: "Training time", formula: "6ND / (G · peak · MFU)", note: "E.g. 2.788M H800-hours for DeepSeek-V3." },
      ],
      pipeline: [{ label: "precision" }, { label: "data parallel" }, { label: "ZeRO/FSDP" }, { label: "tensor parallel" }, { label: "pipeline", accent: "green" }],
      decisionFunction: { text: "G = DP × TP × PP (× EP × CP)", mechanism: "TP inside a node (fast links), PP across nodes, DP/FSDP for the rest; EP for MoE experts; CP for long sequences." },
      assumptions: [{ name: "Fast interconnect for TP", why: "Two all-reduces per layer.", check: "Keep TP within NVLink domains." }, { name: "Numerically safe low precision", why: "FP8/FP4 need scaling.", check: "Monitor loss vs a BF16 baseline." }],
      regularization: [{ name: "Activation checkpointing", formula: "recompute instead of store", note: "~30% extra compute, large memory savings." }, { name: "Loss scaling (FP16)", formula: "scale loss by S before backward", note: "Unnecessary for BF16." }, { name: "Block scaling (MX/NVFP4)", formula: "shared scale per 16–32 values", note: "Makes FP8/FP4 viable." }, { name: "Context parallelism", formula: "split the sequence (ring attention)", note: "For 128k–1M-token training." }],
      hyperparameters: [{ name: "TP size", range: "1 - 8", increasing: "Less memory per GPU, more communication.", strategy: "≤ GPUs per node." }, { name: "PP size", range: "1 - 32", increasing: "Fits deeper models, adds bubble.", strategy: "Use when TP + FSDP are not enough." }, { name: "micro-batches", range: "4 - 64", increasing: "Smaller bubble.", strategy: "≫ pipeline stages." }],
      metrics: ["MFU / HFU", "Memory per GPU", "Step time breakdown (compute vs comms)", "Loss parity vs higher precision"],
      typicalUses: ["Large-scale training"],
      diagnostics: ["OOM → raise ZeRO stage, enable checkpointing, increase TP/PP.", "Low MFU → communication-bound; check overlap and topology.", "FP8 loss divergence → check scaling recipe, keep sensitive ops in BF16."],
      advantages: ["Trains models far larger than one GPU", "Near-linear scaling with good layouts", "Low precision doubles throughput per generation of hardware"],
      limitations: [{ name: "Complexity", note: "many interacting knobs", fix: "frameworks (Megatron, FSDP2, DeepSpeed, torchtitan)." }, { name: "Communication bound at scale", note: "", fix: "overlap, topology-aware layouts." }],
      pitfalls: [{ problem: "FP16 without loss scaling", solution: "Gradients underflow; use BF16 or dynamic loss scaling." }, { problem: "Pipeline with too few micro-batches", solution: "Bubble dominates; raise m." }],
      workedExample: {
        setup: "70B model, Adam, 64 GPUs, ZeRO-3.",
        steps: ["Training state: 16 × 70B = 1.12 TB.", "Per GPU with ZeRO-3: 1.12 TB / 64 = 17.5 GB.", "Plus activations (with checkpointing, a few GB to tens of GB).", "Without sharding: 1.12 TB per GPU, impossible on 80 GB cards."],
        result: "≈ 17.5 GB of state per GPU",
      },
      quickRef: [{ name: "Adam state", formula: "16 B/param" }, { name: "ZeRO-3", formula: "16N/G" }, { name: "BF16", formula: "1·8·7 bits" }, { name: "FP8 E4M3 max", formula: "448" }],
      code: `# PyTorch FSDP2 + BF16 autocast
from torch.distributed.fsdp import fully_shard
for block in model.layers: fully_shard(block)
fully_shard(model)
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(batch).loss
loss.backward(); opt.step()`,
      whyChain: [
        { q: "Why BF16 rather than FP16 for training?", a: "BF16 has FP32's exponent range, so activations and gradients rarely overflow or underflow; FP16's 5-bit exponent needs loss scaling to avoid underflow." },
        { q: "Why is optimizer state the biggest memory item?", a: "Adam keeps momentum and variance per parameter, and mixed precision keeps an FP32 master copy: 12 of the 16 bytes per parameter. ZeRO-1 shards exactly this." },
      ],
    },
    mount,
  });
})();
