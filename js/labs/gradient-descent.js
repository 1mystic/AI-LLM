(() => {
  const { ui, col, fmt } = Lab;
  const SURF = {
    bowl: { name: "ill-conditioned bowl", f: (x, y) => 0.05 * x * x + 1.2 * y * y, g: (x, y) => [0.1 * x, 2.4 * y], start: [-8.5, 3.2], xd: [-10, 10], yd: [-5, 5] },
    rosen: { name: "Rosenbrock valley", f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2, g: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)], start: [-1.6, 2.4], xd: [-2.2, 2.2], yd: [-1, 3.2] },
    saddle: { name: "saddle + minimum", f: (x, y) => 0.1 * x ** 4 - 0.5 * x * x + 0.5 * y * y + 0.2 * x, g: (x, y) => [0.4 * x ** 3 - x + 0.2, y], start: [0.05, 2.5], xd: [-3, 3], yd: [-3, 3] },
    noisy: { name: "bumpy (local minima)", f: (x, y) => 0.08 * (x * x + y * y) + 0.6 * Math.sin(1.6 * x) * Math.cos(1.6 * y) + 0.6, g: (x, y) => [0.16 * x + 0.96 * Math.cos(1.6 * x) * Math.cos(1.6 * y), 0.16 * y - 0.96 * Math.sin(1.6 * x) * Math.sin(1.6 * y)], start: [-5.2, 4.6], xd: [-7, 7], yd: [-7, 7] },
  };
  const OPTS = [
    { id: "sgd", name: "SGD", c: 0 },
    { id: "mom", name: "momentum", c: 3 },
    { id: "rms", name: "RMSProp", c: 4 },
    { id: "adam", name: "Adam", c: 2 },
  ];
  function lrAt(t, S) {
    const { sched, steps, warm } = S;
    if (sched === "const") return 1;
    if (t < warm) return (t + 1) / warm;
    const p = (t - warm) / Math.max(1, steps - warm);
    if (sched === "cosine") return 0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * p));
    if (sched === "wsd") return p < 0.8 ? 1 : 1 - 0.9 * ((p - 0.8) / 0.2);
    return 1;
  }
  function run(S) {
    const s = SURF[S.surf];
    const R = LLM.rng(S.seed);
    const paths = {}, losses = {};
    for (const o of OPTS) {
      let [x, y] = s.start, v = [0, 0], m = [0, 0], r = [0, 0];
      const p = [[x, y]], L = [s.f(x, y)];
      for (let t = 0; t < S.steps; t++) {
        let g = s.g(x, y);
        if (S.noise > 0) g = [g[0] + R.randn() * S.noise * (1 + Math.abs(g[0])), g[1] + R.randn() * S.noise * (1 + Math.abs(g[1]))];
        const lr = S.lr * lrAt(t, S) * (o.id === "sgd" || o.id === "mom" ? S.sgdScale : 1);
        if (o.id === "sgd") { x -= lr * g[0]; y -= lr * g[1]; }
        else if (o.id === "mom") { v = [0.9 * v[0] + g[0], 0.9 * v[1] + g[1]]; x -= lr * v[0]; y -= lr * v[1]; }
        else if (o.id === "rms") { r = [0.9 * r[0] + 0.1 * g[0] ** 2, 0.9 * r[1] + 0.1 * g[1] ** 2]; x -= lr * g[0] / (Math.sqrt(r[0]) + 1e-8); y -= lr * g[1] / (Math.sqrt(r[1]) + 1e-8); }
        else { m = [0.9 * m[0] + 0.1 * g[0], 0.9 * m[1] + 0.1 * g[1]]; r = [0.999 * r[0] + 0.001 * g[0] ** 2, 0.999 * r[1] + 0.001 * g[1] ** 2]; const mh = m.map((q) => q / (1 - 0.9 ** (t + 1))), rh = r.map((q) => q / (1 - 0.999 ** (t + 1))); x -= lr * mh[0] / (Math.sqrt(rh[0]) + 1e-8); y -= lr * mh[1] / (Math.sqrt(rh[1]) + 1e-8); }
        x = Lab.clamp(x, -50, 50); y = Lab.clamp(y, -50, 50);
        p.push([x, y]); L.push(s.f(x, y));
      }
      paths[o.id] = p; losses[o.id] = L;
    }
    return { paths, losses };
  }
  function buildFrames(S, Rn) {
    const frames = [];
    const ck = new Set(Lab.checkpoints(S.steps, 70));
    for (let t = 0; t <= S.steps; t++) {
      if (!ck.has(t)) continue;
      const m = { lr: S.lr * lrAt(Math.min(t, S.steps - 1), S) };
      for (const o of OPTS) m[o.id] = Rn.losses[o.id][t];
      const best = OPTS.reduce((b, o) => (Rn.losses[o.id][t] < Rn.losses[b.id][t] ? o : b), OPTS[0]);
      const txt = t === 0 ? "All four optimisers start at the same point with the same base learning rate. Each step they read the gradient (the local slope) and move downhill, but they differ in how they use its history." :
        t < S.warm && S.sched !== "const" ? "Warm-up: the learning rate ramps up linearly. Early gradients in a transformer are large and unreliable, and Adam's second-moment estimate is still noisy, so big early steps can blow training up." :
        S.surf === "bowl" ? "On an elongated bowl plain SGD zig-zags across the steep direction while crawling along the shallow one. Momentum averages the zig-zags out; Adam rescales each coordinate by its own gradient size." :
        S.surf === "rosen" ? "The banana-shaped valley punishes methods that cannot build speed along a curved floor. Adaptive methods take near-constant-size steps regardless of gradient scale." :
        S.surf === "saddle" ? "Starting near a saddle point the gradient is almost zero; SGD lingers, while momentum and Adam escape faster. High-dimensional loss surfaces are full of saddles." :
        "Noise and bumps: momentum can roll through small local minima; mini-batch noise does the same job in real training.";
      frames.push({ phase: t === 0 ? "start" : t < S.warm && S.sched !== "const" ? "warmup" : "descent", major: t === 0, title: `Step ${t}: lowest loss so far is ${best.name} (${fmt(Rn.losses[best.id][t], 3)})`, text: txt, tex: t === 0 ? "\\theta_{t+1}=\\theta_t-\\eta_t\\,\\nabla\\mathcal L(\\theta_t)" : best.id === "adam" ? "m_t=\\beta_1m_{t-1}+(1-\\beta_1)g_t,\\;v_t=\\beta_2v_{t-1}+(1-\\beta_2)g_t^2,\\;\\theta\\mathrel{-}=\\eta\\frac{\\hat m_t}{\\sqrt{\\hat v_t}+\\epsilon}" : "v_t=\\mu v_{t-1}+g_t,\\quad\\theta_{t+1}=\\theta_t-\\eta v_t", st: { t }, m });
    }
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "gd", fps: 8,
      legend: ui.legend(OPTS.map((o) => [col(o.c), o.name])),
      tools: ui.btn("replay", "replay", true),
      hint: "Click anywhere on the surface to move the start point.",
      side: [
        { title: "loss surface", html: ui.select("surf", "surface", Object.entries(SURF).map(([k, v]) => [k, v.name]), "bowl") + ui.range("noise", "mini-batch gradient noise", 0, 1, 0.05, 0) + ui.range("seed", "noise seed", 1, 20, 1, 1) },
        { title: "optimiser", html: ui.range("lr", "base learning rate (Adam / RMSProp)", 0.01, 0.6, 0.01, 0.15) + ui.range("sgdScale", "SGD / momentum lr multiplier", 0.05, 6, 0.05, 1.5) + ui.range("steps", "steps", 40, 400, 20, 160) },
        { title: "learning-rate schedule", html: ui.select("sched", "schedule", [["const", "constant"], ["cosine", "warm-up + cosine"], ["wsd", "warm-up-stable-decay (WSD)"]], "cosine") + ui.range("warm", "warm-up steps", 0, 60, 5, 15) },
      ],
      phases: { start: { label: "start", color: 0 }, warmup: { label: "warm-up", color: 3 }, descent: { label: "descent", color: 2 } },
      charts: [
        { id: "loss", title: "loss per optimiser (log scale)", logY: true, series: OPTS.map((o) => ({ key: o.id, label: o.name, color: col(o.c) })) },
        { id: "lr", title: "learning-rate schedule (Adam)", series: [{ key: "lr", label: "η_t", color: col(5) }] },
      ],
      onFrame: render,
    });
    const pl = lab.plane;
    let Rn = null, start = null;
    const S = () => ({ surf: lab.val("surf"), noise: lab.val("noise"), seed: lab.val("seed"), lr: lab.val("lr"), sgdScale: lab.val("sgdScale"), steps: lab.val("steps"), sched: lab.val("sched"), warm: lab.val("warm") });
    function surface() {
      const s = SURF[lab.val("surf")];
      pl.setDomain(s.xd, s.yd);
      const grid = Lab.sampleGrid(pl, (x, y) => Math.log(1e-3 + s.f(x, y) - Math.min(0, s.f(1, 1))), 90);
      const lo = d3.min(grid.values), hi = d3.max(grid.values);
      Lab.paintGrid(pl.layers.bg, pl, grid, (v) => { const t = (v - lo) / (hi - lo + 1e-9); const c = Lab.palRGB()[4]; return [c[0], c[1], c[2], 0.06 + 0.55 * (1 - t)]; });
      Lab.contour(pl.layers.under, pl, grid, d3.range(lo, hi, (hi - lo) / 14), { stroke: "var(--text-faint)", width: 0.6 });
    }
    function rebuild(at = "start") {
      const cfg = S();
      if (start) SURF[cfg.surf]._start = start;
      const s = SURF[cfg.surf]; const keep = s.start; if (start) s.start = start;
      surface();
      Rn = run(cfg);
      s.start = keep;
      lab.load(buildFrames(cfg, Rn), { at, play: at === "start" });
    }
    function render(f) {
      const t = f.st.t;
      const line = d3.line().x((d) => pl.x(d[0])).y((d) => pl.y(d[1]));
      const g = pl.layers.links; g.selectAll("*").remove();
      const dots = pl.layers.pts; dots.selectAll("*").remove();
      for (const o of OPTS) {
        const p = Rn.paths[o.id].slice(0, t + 1);
        g.append("path").attr("d", line(p)).attr("fill", "none").attr("stroke", col(o.c)).attr("stroke-width", 2).attr("stroke-opacity", 0.9);
        const e = p[p.length - 1];
        dots.append("circle").attr("cx", pl.x(e[0])).attr("cy", pl.y(e[1])).attr("r", 5).attr("fill", col(o.c)).attr("stroke", "var(--bg)").attr("stroke-width", 1.5);
      }
      const s0 = Rn.paths.sgd[0];
      dots.append("circle").attr("cx", pl.x(s0[0])).attr("cy", pl.y(s0[1])).attr("r", 4).attr("fill", "none").attr("stroke", "var(--text)");
      lab.readout(`<div class="kv">${OPTS.map((o) => `<span>${o.name}</span><b>${fmt(Rn.losses[o.id][t], 4)}</b>`).join("")}<span>η at this step</span><b>${fmt(f.m.lr, 4)}</b></div><div class="note">LLMs are trained with AdamW (Adam + decoupled weight decay), warm-up, then cosine or WSD decay. Newer optimisers such as Muon (used for DeepSeek V4) orthogonalise the update matrix.</div>`);
    }
    pl.svg.on("click", (ev) => { const [px, py] = d3.pointer(ev, pl.svg.node()); if (!pl.inside(px, py)) return; start = [pl.x.invert(px), pl.y.invert(py)]; rebuild(); });
    lab.watch(["surf"], () => { start = null; rebuild(); });
    lab.watch(["noise", "seed", "lr", "sgdScale", "steps", "sched", "warm"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("gradient-descent", {
    traits: { stage: "foundations", year: "1847", level: 1, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Gradient descent", tex: "\\theta_{t+1}=\\theta_t-\\eta\\,\\nabla_\\theta\\mathcal L(\\theta_t)" },
      { name: "Momentum", tex: "v_t=\\mu v_{t-1}+g_t,\\ \\theta_{t+1}=\\theta_t-\\eta v_t" },
      { name: "Adam", tex: "\\hat m_t=\\frac{m_t}{1-\\beta_1^t},\\ \\hat v_t=\\frac{v_t}{1-\\beta_2^t},\\ \\theta_{t+1}=\\theta_t-\\eta\\frac{\\hat m_t}{\\sqrt{\\hat v_t}+\\epsilon}" },
      { name: "AdamW (decoupled decay)", tex: "\\theta_{t+1}=\\theta_t-\\eta\\Big(\\frac{\\hat m_t}{\\sqrt{\\hat v_t}+\\epsilon}+\\lambda\\theta_t\\Big)" },
      { name: "Cosine schedule", tex: "\\eta_t=\\eta_{\\min}+\\tfrac12(\\eta_{\\max}-\\eta_{\\min})\\big(1+\\cos\\tfrac{\\pi t}{T}\\big)" },
    ],
    complexity: { train: "O(P)\\text{ per step}", predict: "-", memory: "SGD 0,\\ momentum P,\\ Adam 2P", note: "Adam keeps two extra numbers per parameter (m and v). In mixed precision with an FP32 master copy that is ≈ 16 bytes per parameter before activations, which is why ZeRO shards optimiser state." },
    history: [
      { year: "1847", text: "<b>Cauchy</b> proposes the method of steepest descent." },
      { year: "1951", text: "<b>Robbins & Monro</b>: stochastic approximation, the root of SGD." },
      { year: "1964", text: "<b>Polyak</b>: heavy-ball momentum." },
      { year: "2012", text: "<b>Hinton</b> (Coursera lecture): RMSProp." },
      { year: "2014", text: "<b>Kingma & Ba</b>: Adam." },
      { year: "2017", text: "<b>Loshchilov & Hutter</b>: AdamW and SGDR cosine schedules. The transformer paper uses warm-up + inverse-sqrt decay." },
      { year: "2024", text: "<b>Jordan et al.</b>: Muon (orthogonalised momentum); WSD schedules popularised by MiniCPM. Kimi K2 and DeepSeek V4 train with Muon variants." },
    ],
    libraries: [["PyTorch", "torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)"], ["Transformers", "get_cosine_schedule_with_warmup(opt, num_warmup_steps, num_training_steps)"], ["Optax (JAX)", "optax.adamw(optax.warmup_cosine_decay_schedule(...))"]],
    related: [{ id: "mlp-backprop", why: "where gradients come from" }, { id: "scaling-laws", why: "learning rate scales with model size" }, { id: "distributed-training", why: "optimiser-state memory" }],
  });

  MLApp.register({
    id: "gradient-descent",
    name: "Gradient Descent & Adam",
    category: "Foundations",
    tagline: "SGD, momentum, RMSProp, Adam, LR schedules",
    description: "Race four optimisers across loss surfaces with valleys, saddles and bumps, add mini-batch noise, and switch learning-rate schedules between constant, warm-up + cosine and warm-up-stable-decay, the schedules LLM pre-training actually uses. For more surfaces see ML Explorer Lab's optimiser race.",
    info: {
      type: "Foundation - first-order iterative optimisation; AdamW with warm-up and decay is the default for training transformers.",
      scenario: "Every training run: pre-training, fine-tuning, RLHF, LoRA. The choice of learning rate and schedule is often the single most important setting.",
      inputs: "Parameters θ, a stochastic gradient g = ∇L on a mini-batch, a learning rate η_t.",
      output: "Updated parameters, step by step.",
      intuition: {
        definition: "The gradient points uphill; step the other way. Plain SGD uses only the current gradient. Momentum keeps a running velocity so consistent directions accelerate and oscillations cancel. Adam additionally divides each coordinate by a running estimate of its gradient magnitude, giving every parameter its own effective step size.",
        steps: ["Sample a mini-batch and compute its gradient.", "Update moment estimates (velocity, squared gradient).", "Scale the step by the scheduled learning rate.", "Apply decoupled weight decay (AdamW).", "Repeat for millions of steps."],
        applications: ["LLM pre-training (AdamW, β₂ = 0.95)", "Fine-tuning and LoRA (AdamW, small LR)", "RL fine-tuning (PPO/GRPO use Adam)", "Muon for hidden matrices in recent models"],
      },
      math: [
        { title: "SGD", formula: "θ ← θ − η g", note: "Noisy but cheap; noise acts as implicit regularisation." },
        { title: "Momentum", formula: "v ← μv + g;  θ ← θ − ηv", note: "μ ≈ 0.9: effective step grows up to 1/(1−μ) = 10× along consistent directions." },
        { title: "RMSProp", formula: "r ← ρr + (1−ρ)g²;  θ ← θ − ηg/√r", note: "Per-coordinate normalisation; fixes the zig-zag on ill-conditioned bowls." },
        { title: "Adam", formula: "momentum + RMSProp + bias correction", note: "β₁ = 0.9, β₂ = 0.95–0.999, ε = 1e-8; LLMs use β₂ = 0.95 for stability." },
        { title: "Warm-up", formula: "η_t = η_max · t/T_w", note: "Avoids huge early updates while Adam's v is unreliable." },
        { title: "Decay", formula: "cosine to ~10% or WSD (flat, then fast decay)", note: "WSD lets you branch checkpoints at any time and decay them separately." },
      ],
      pipeline: [{ label: "mini-batch" }, { label: "∇L" }, { label: "moments m, v" }, { label: "η_t schedule" }, { label: "θ update", accent: "green" }],
      decisionFunction: { text: "Δθ = −η_t · m̂ / (√v̂ + ε) − η_t λ θ", mechanism: "The ratio m̂/√v̂ is roughly ±1 when gradients are consistent and shrinks when they are noisy, so Adam takes sign-like steps of size ≈ η." },
      assumptions: [{ name: "Smooth enough locally", why: "The gradient must predict the nearby loss.", check: "Clip gradients (norm 1.0) to survive spikes." }, { name: "Learning rate in a stable range", why: "Too high diverges, too low wastes compute.", check: "Run a short LR sweep; watch for loss spikes." }],
      regularization: [{ name: "Weight decay (AdamW)", formula: "θ ← θ(1 − ηλ)", note: "Decoupled from the adaptive scaling; λ ≈ 0.1 for LLMs." }, { name: "Gradient clipping", formula: "g ← g · min(1, c/‖g‖)", note: "c = 1.0 is standard; prevents rare spikes from wrecking training." }, { name: "Muon", formula: "update ← NewtonSchulz(momentum)", note: "Orthogonalised updates for 2-D weight matrices; ~2× token-efficiency claims." }],
      hyperparameters: [{ name: "peak learning rate", range: "1e-4 - 3e-3 (pre-training)", increasing: "Faster progress, risk of spikes.", strategy: "Smaller for bigger models; μP lets you tune on a small proxy." }, { name: "β₂", range: "0.95 - 0.999", increasing: "Smoother v, slower to react to spikes.", strategy: "0.95 for large transformers." }, { name: "warm-up steps", range: "0.1 - 2% of training", increasing: "Safer start.", strategy: "A few thousand steps." }, { name: "batch size", range: "0.5M - 60M tokens", increasing: "Less gradient noise, more parallelism.", strategy: "Grow batch size during training (common)." }],
      metrics: ["Training loss vs tokens", "Gradient norm", "Loss spikes count", "Update-to-weight ratio (~1e-3 is healthy)"],
      typicalUses: ["Any neural network training"],
      diagnostics: ["Loss plateaus immediately → LR too small or warm-up too long.", "Sudden spikes → lower LR, clip gradients, check data for bad batches.", "Adam diverging late → lower β₂ or add z-loss / QK-norm."],
      advantages: ["Adam works with little tuning across architectures", "Schedules give smooth, predictable loss curves", "Cheap per step"],
      limitations: [{ name: "Memory", note: "Adam's 2 extra states per parameter", fix: "8-bit Adam, Adafactor, ZeRO sharding." }, { name: "Sensitive to LR", note: "the most important knob", fix: "μP transfer, LR sweeps on small models." }],
      pitfalls: [{ problem: "Using Adam's L2 penalty instead of AdamW", solution: "Coupled L2 is distorted by the adaptive denominator; use decoupled weight decay." }, { problem: "Applying weight decay to norms and biases", solution: "Exclude LayerNorm/RMSNorm gains and biases from decay." }, { problem: "No warm-up with large LR", solution: "Add a few thousand warm-up steps." }],
      workedExample: {
        setup: "One parameter θ = 2, loss θ², Adam with η = 0.1, β₁ = 0.9, β₂ = 0.999, first step.",
        steps: ["g = 2θ = 4.", "m = 0.1·4 = 0.4, v = 0.001·16 = 0.016.", "Bias-corrected: m̂ = 0.4/0.1 = 4, v̂ = 0.016/0.001 = 16.", "Step = 0.1 · 4/√16 = 0.1.", "θ = 1.9: Adam's first step has size ≈ η regardless of gradient scale."],
        result: "θ₁ = 1.9",
      },
      quickRef: [{ name: "SGD", formula: "θ −= ηg" }, { name: "Adam", formula: "θ −= η m̂/(√v̂+ε)" }, { name: "AdamW", formula: "+ ηλθ decay" }, { name: "LLM default", formula: "AdamW β=(0.9,0.95), wd 0.1, clip 1.0" }],
      code: `opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
sched = transformers.get_cosine_schedule_with_warmup(opt, 2000, total_steps)
for batch in loader:
    loss = model(**batch).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()`,
      whyChain: [
        { q: "Why do transformers need warm-up?", a: "At initialisation gradients can be large and Adam's second-moment estimate is based on very few samples, so normalised steps are erratic. Ramping η up over the first thousands of steps avoids early divergence (post-LN transformers especially)." },
        { q: "Why β₂ = 0.95 for LLMs rather than 0.999?", a: "A shorter memory lets v react quickly when gradient scale changes, which reduces loss spikes in very large models." },
        { q: "Why decay the learning rate at the end?", a: "With a constant LR, SGD noise keeps parameters bouncing around a basin; annealing shrinks the noise and settles into a lower point, which is why loss drops sharply during the decay phase of WSD." },
      ],
    },
    mount,
  });
})();
