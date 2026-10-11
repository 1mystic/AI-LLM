(() => {
  const { ui, col, fmt, esc } = Lab;
  // Chinchilla parametric fit as re-estimated by Besiroglu et al. (Epoch AI, 2024),
  // which corrects the original approach-3 constants and recovers ~20 tokens/param.
  const E = 1.8172, A = 482.01, B = 2085.43, alpha = 0.3478, beta = 0.3658;
  const L = (N, D) => E + A / Math.pow(N, alpha) + B / Math.pow(D, beta);
  const MODELS = [
    { name: "GPT-3", N: 175e9, D: 300e9 },
    { name: "Chinchilla", N: 70e9, D: 1.4e12 },
    { name: "Llama 2 70B", N: 70e9, D: 2e12 },
    { name: "Llama 3 8B", N: 8e9, D: 15e12 },
    { name: "Llama 3 70B", N: 70e9, D: 15e12 },
    { name: "DeepSeek-V3 (37B active)", N: 37e9, D: 14.8e12 },
  ];
  function optimal(C) {
    // minimise L(N, C/6N) over N on a log grid
    let best = null;
    for (let e = 7; e <= 13; e += 0.01) { const N = 10 ** e, D = C / (6 * N); const l = L(N, D); if (!best || l < best.l) best = { N, D, l }; }
    return best;
  }
  function buildFrames(P) {
    const frames = [];
    const C = 10 ** P.logC;
    const opt = optimal(C);
    frames.push({ phase: "power", major: true, title: "Loss falls as a power law in parameters, data and compute", text: "Kaplan et al. (2020) found that test loss follows smooth power laws over many orders of magnitude when the other factors are not the bottleneck. This predictability is why labs can plan a $100M run from small experiments.", tex: "L(N)\\approx\\Big(\\frac{N_c}{N}\\Big)^{\\alpha_N},\\quad L(D)\\approx\\Big(\\frac{D_c}{D}\\Big)^{\\alpha_D}", st: { v: "power" } });
    frames.push({ phase: "form", title: "Chinchilla's parametric fit: an irreducible term plus two power laws", text: `Hoffmann et al. (2022) model loss as L(N, D) = E + A/N^α + B/D^β. Using the constants re-estimated from their data by Besiroglu et al. (2024): E = ${E}, A = ${A}, B = ${B}, α = ${alpha}, β = ${beta}. E is the entropy of natural text that no model can remove; the other terms are what finite model size and finite data cost you.`, tex: "L(N,D)=E+\\frac{A}{N^{\\alpha}}+\\frac{B}{D^{\\beta}}", st: { v: "heat" } });
    frames.push({ phase: "budget", major: true, title: `Fix a compute budget C = 10^${P.logC.toFixed(1)} FLOPs`, text: "Training costs about 6 FLOPs per parameter per token (2 forward, 4 backward). With C fixed, every choice of model size N implies a token count D = C / 6N. Bigger model → fewer tokens.", tex: "C\\approx 6\\,N\\,D", st: { v: "iso", C } });
    frames.push({ phase: "budget", title: `IsoFLOP curve: the best model for this budget has ≈ ${LLM.fmtNum(opt.N)} parameters trained on ${LLM.fmtNum(opt.D)} tokens`, text: `Too small and the model under-fits despite lots of data; too big and it never sees enough tokens. The minimum gives ≈ ${fmt(opt.D / opt.N, 0)} tokens per parameter (Chinchilla's rule of thumb: ~20).`, tex: "N^*(C)\\propto C^{a},\\ D^*(C)\\propto C^{b},\\ a\\approx b\\approx 0.5", st: { v: "iso", C, opt } });
    frames.push({ phase: "real", major: true, title: "Where real models sit: compute-optimal vs over-trained", text: "GPT-3 (2020) was large and under-trained. Chinchilla matched Gopher (280B) with 70B parameters and 4× the data. Since then models are deliberately trained far past compute-optimal (Llama 3 8B: ~1,900 tokens per parameter) because a smaller model is cheaper to serve for its whole lifetime.", tex: "\\text{tokens per parameter}=D/N", st: { v: "map", C, opt } });
    frames.push({ phase: "real", title: "Beyond pre-training: data limits and test-time scaling", text: "High-quality web text is finite (estimated at tens of trillions of tokens), so recent scaling leans on synthetic data, multiple epochs, RL post-training and test-time compute (reasoning tokens), each with its own scaling curve.", tex: "\\text{accuracy}\\uparrow\\ \\text{with}\\ \\log(\\text{train compute})\\ \\text{and}\\ \\log(\\text{test-time compute})", st: { v: "map", C, opt } });
    return { frames, opt };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "scaling", fps: 0.6, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 360" role="img" aria-label="scaling law plots"></svg>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "compute budget", html: ui.range("logC", "log₁₀ training FLOPs", 19, 26, 0.1, 23.5) + `<div class="note">GPT-3 ≈ 3×10²³; Llama 3 70B ≈ 6×10²⁴; frontier 2025–26 runs ≈ 10²⁵–10²⁶+.</div>` },
        { title: "your model", html: ui.range("logN", "log₁₀ parameters", 8, 12.5, 0.1, 10) + ui.range("logD", "log₁₀ tokens", 9, 14, 0.1, 12) },
      ],
      phases: { power: { label: "power laws", color: 0 }, form: { label: "fit", color: 4 }, budget: { label: "compute-optimal", color: 2 }, real: { label: "practice", color: 3 } },
      panels: [{ id: "you", title: "your model on the Chinchilla fit", html: `<div data-r="you"></div>` }, { id: "tbl", title: "published training budgets", html: `<table class="mini-table"><tr><th>model</th><th>params</th><th>tokens</th><th>tokens/param</th><th>6ND</th></tr>${MODELS.map((m) => `<tr><td>${m.name}</td><td>${LLM.fmtNum(m.N)}</td><td>${LLM.fmtNum(m.D)}</td><td>${fmt(m.D / m.N, 0)}</td><td>${(6 * m.N * m.D).toExponential(1)}</td></tr>`).join("")}</table><div class="note">MoE models count active parameters for compute.</div>` }],
      onFrame: render,
    });
    let R = null;
    function rebuild(at = "start") { R = buildFrames({ logC: lab.val("logC") }); lab.load(R.frames, { at, play: at === "start" }); you(); }
    function you() {
      const N = 10 ** lab.val("logN"), D = 10 ** lab.val("logD"), C = 6 * N * D, opt = optimal(C);
      lab.R("you").innerHTML = `<div class="kv"><span>predicted loss</span><b>${fmt(L(N, D), 3)}</b><span>compute 6ND</span><b>${C.toExponential(2)}</b><span>tokens / param</span><b>${fmt(D / N, 1)}</b><span>compute-optimal at this C</span><b>${LLM.fmtNum(opt.N)} on ${LLM.fmtNum(opt.D)}</b><span>optimal loss</span><b>${fmt(opt.l, 3)}</b><span>A100-days (312 TFLOP/s, 40% MFU)</span><b>${LLM.fmtNum(C / (312e12 * 0.4 * 86400))}</b></div>`;
    }
    function render(f) {
      const st = f.st;
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      const axis = (x, y, xl, yl) => { svg.append("g").attr("transform", "translate(0,310)").call(d3.axisBottom(x).ticks(6, "~e")).attr("class", "lab-axes").selectAll("text").attr("class", "ax-tick"); svg.append("g").attr("transform", "translate(70,0)").call(d3.axisLeft(y).ticks(5)).selectAll("text").attr("class", "ax-tick"); svg.append("text").attr("x", 690).attr("y", 300).attr("text-anchor", "end").attr("class", "lbl").text(xl); svg.append("text").attr("x", 78).attr("y", 30).attr("class", "lbl").text(yl); svg.selectAll(".domain, .tick line").attr("stroke", "var(--border)"); };
      if (st.v === "power") {
        const x = d3.scaleLog().domain([1e7, 1e13]).range([70, 690]), y = d3.scaleLinear().domain([1.7, 5]).range([310, 30]).clamp(true);
        axis(x, y, "parameters N (D = ∞) · tokens D (N = ∞)", "loss");
        const xs = d3.range(7, 13.01, 0.05).map((e) => 10 ** e);
        svg.append("path").attr("d", d3.line().x((n) => x(n)).y((n) => y(E + A / n ** alpha))(xs)).attr("fill", "none").attr("stroke", col(0)).attr("stroke-width", 2.4);
        svg.append("path").attr("d", d3.line().x((n) => x(n)).y((n) => y(E + B / n ** beta))(xs)).attr("fill", "none").attr("stroke", col(2)).attr("stroke-width", 2.4);
        svg.append("line").attr("x1", 70).attr("x2", 690).attr("y1", y(E)).attr("y2", y(E)).attr("stroke", "var(--series-4)").attr("stroke-dasharray", "5 4");
        svg.append("text").attr("x", 688).attr("y", y(E) - 5).attr("text-anchor", "end").attr("class", "lbl").text("irreducible E = " + E.toFixed(2));
        svg.append("text").attr("x", x(3e7)).attr("y", y(E + A / (3e7) ** alpha) - 8).attr("fill", col(0)).style("font-size", "11px").style("font-family", "var(--mono)").text("vs parameters");
        svg.append("text").attr("x", x(2e9)).attr("y", y(E + B / (2e9) ** beta) - 8).attr("fill", col(2)).style("font-size", "11px").style("font-family", "var(--mono)").text("vs tokens");
      } else if (st.v === "heat") {
        const nx = 60, ny = 40;
        const x = d3.scaleLog().domain([1e8, 1e12]).range([70, 690]), y = d3.scaleLog().domain([1e9, 1e14]).range([310, 30]);
        for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
          const N = 10 ** (8 + (4 * (i + 0.5)) / nx), D = 10 ** (9 + (5 * (j + 0.5)) / ny), l = L(N, D);
          const t = Lab.clamp((l - 1.8) / 1.6, 0, 1), c = Lab.palRGB()[4];
          svg.append("rect").attr("x", x(10 ** (8 + (4 * i) / nx))).attr("y", y(10 ** (9 + (5 * (j + 1)) / ny))).attr("width", 620 / nx + 0.5).attr("height", 280 / ny + 0.5).attr("fill", `rgba(${c.join(",")},${0.9 - 0.85 * t})`);
        }
        axis(x, y, "parameters N", "tokens D");
        svg.append("text").attr("x", 600).attr("y", 50).attr("class", "lbl-strong").text("darker = lower loss");
      } else {
        const C = st.C;
        if (st.v === "iso") {
          const x = d3.scaleLog().domain([1e8, 1e13]).range([70, 690]), y = d3.scaleLinear().domain([1.8, 3.2]).range([310, 30]).clamp(true);
          axis(x, y, "parameters N", "loss");
          [-1, 0, 1].forEach((k) => {
            const Ck = C * 10 ** k, xs = d3.range(8, 13.01, 0.02).map((e) => 10 ** e).filter((N) => Ck / (6 * N) > 1e8);
            svg.append("path").attr("d", d3.line().x((N) => x(N)).y((N) => y(Math.min(3.5, L(N, Ck / (6 * N)))))(xs)).attr("fill", "none").attr("stroke", col(k + 1)).attr("stroke-width", k === 0 ? 2.6 : 1.4).attr("opacity", k === 0 ? 1 : 0.6);
            const o = optimal(Ck);
            svg.append("circle").attr("cx", x(o.N)).attr("cy", y(o.l)).attr("r", k === 0 ? 6 : 4).attr("fill", col(k + 1));
            svg.append("text").attr("x", x(o.N) + 8).attr("y", y(o.l) + 16).attr("class", "lbl").text(`C=10^${(Math.log10(Ck)).toFixed(1)}`);
          });
          if (st.opt) svg.append("text").attr("x", x(st.opt.N)).attr("y", y(st.opt.l) - 12).attr("text-anchor", "middle").attr("class", "lbl-strong").text(`N* ≈ ${LLM.fmtNum(st.opt.N)}, D* ≈ ${LLM.fmtNum(st.opt.D)}`);
        } else {
          const x = d3.scaleLog().domain([1e9, 1e12]).range([70, 690]), y = d3.scaleLog().domain([1e10, 1e14]).range([310, 30]);
          axis(x, y, "parameters N (active)", "tokens D");
          [21, 23, 25, 27].forEach((lc) => { const Cc = 10 ** lc; const xs = [1e9, 1e12]; svg.append("line").attr("x1", x(xs[0])).attr("y1", y(Lab.clamp(Cc / (6 * xs[0]), 1e10, 1e14))).attr("x2", x(xs[1])).attr("y2", y(Lab.clamp(Cc / (6 * xs[1]), 1e10, 1e14))).attr("stroke", "var(--border)").attr("stroke-dasharray", "3 4"); });
          svg.append("line").attr("x1", x(1e9)).attr("y1", y(20e9)).attr("x2", x(1e12)).attr("y2", y(20e12)).attr("stroke", "var(--series-3)").attr("stroke-width", 2);
          svg.append("text").attr("x", x(4e11)).attr("y", y(8e12) + 18).attr("class", "lbl").style("fill", "var(--series-3)").text("20 tokens / param");
          MODELS.forEach((m, i) => { svg.append("circle").attr("cx", x(m.N)).attr("cy", y(m.D)).attr("r", 6).attr("fill", col(i)); svg.append("text").attr("x", x(m.N) + 9).attr("y", y(m.D) + 4).attr("class", "lbl").text(m.name); });
          svg.append("text").attr("x", 76).attr("y", 46).attr("class", "lbl").text("↑ over-trained (cheaper to serve)");
          svg.append("text").attr("x", 600).attr("y", 296).attr("text-anchor", "end").attr("class", "lbl").text("under-trained ↓");
        }
      }
      lab.readout(`<div class="kv"><span>budget C</span><b>${(10 ** lab.val("logC")).toExponential(1)}</b><span>N*</span><b>${LLM.fmtNum(R.opt.N)}</b><span>D*</span><b>${LLM.fmtNum(R.opt.D)}</b><span>L*</span><b>${fmt(R.opt.l, 3)}</b></div><div class="note">Loss values are on Chinchilla's MassiveText data and tokenizer; only trends transfer to other setups.</div>`);
    }
    lab.watch(["logC"], () => rebuild("end"));
    lab.watch(["logN", "logD"], you);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("scaling-laws", {
    traits: { stage: "training", year: "2020", level: 2, math: 2, prod: 2, trend: false },
    tex: [
      { name: "Chinchilla form (Epoch re-fit constants)", tex: "L(N,D)=1.82+\\frac{482}{N^{0.348}}+\\frac{2085}{D^{0.366}}" },
      { name: "Compute", tex: "C\\approx 6ND" },
      { name: "Optimal allocation", tex: "N^*\\propto C^{\\beta/(\\alpha+\\beta)},\\quad D^*\\propto C^{\\alpha/(\\alpha+\\beta)}" },
      { name: "Kaplan (2020)", tex: "L(C)\\approx(C_c/C)^{0.050}" },
    ],
    complexity: { train: "C=6ND\\ \\text{FLOPs}", predict: "2N\\ \\text{FLOPs per token}", memory: "-", note: "Lifetime cost = training (6ND) + inference (2N per generated token × tokens served). Heavy inference use favours smaller, longer-trained models." },
    history: [
      { year: "2017", text: "<b>Hestness et al.</b> (Baidu): deep learning scaling is predictable, empirically." },
      { year: "2020", text: "<b>Kaplan et al.</b> (OpenAI): scaling laws for neural language models; GPT-3 follows." },
      { year: "2022", text: "<b>Hoffmann et al.</b> (DeepMind): Chinchilla, compute-optimal ≈ 20 tokens per parameter." },
      { year: "2023", text: "<b>Muennighoff et al.</b>: scaling data-constrained models (repeating data up to ~4 epochs is nearly as good as new data); Llama trains small models far past Chinchilla-optimal." },
      { year: "2024", text: "<b>Besiroglu et al.</b> (Epoch AI) replicate Chinchilla's parametric fit and correct its constants; <b>Sardana & Frankle</b>: inference-aware scaling laws; test-time compute scaling (OpenAI o1)." },
    ],
    libraries: [["Epoch AI", "public datasets of training compute for notable models"], ["μP / mup", "hyperparameter transfer across widths for scaling experiments"]],
    related: [{ id: "pretraining-data", why: "where the D comes from" }, { id: "moe", why: "active vs total parameters" }, { id: "grpo", why: "test-time compute scaling" }, { id: "distributed-training", why: "how C is actually spent" }],
  });

  MLApp.register({
    id: "scaling-laws",
    name: "Scaling Laws & Compute-Optimal Training",
    category: "Modern Architecture & Training",
    tagline: "L(N, D) = E + A/N^α + B/D^β",
    description: "Explore the power laws behind LLM planning with the published Chinchilla fit: loss versus parameters and tokens, isoFLOP curves for any compute budget, the ~20 tokens-per-parameter rule, and why GPT-3, Chinchilla, Llama 3 and DeepSeek-V3 sit where they do.",
    info: {
      type: "Empirical law - predicts training loss from model size, dataset size and compute.",
      scenario: "Planning training runs (how big, how many tokens), forecasting capabilities, deciding between a larger model and longer training.",
      inputs: "Parameter count N, training tokens D (and compute C ≈ 6ND).",
      output: "Predicted loss, and the compute-optimal N and D for a budget.",
      intuition: {
        definition: "Loss improves smoothly and predictably as you add parameters, data or compute, each following a power law until another factor limits it. For a fixed compute budget there is a sweet spot between a big model trained briefly and a small model trained long.",
        steps: ["Train many small models at different N and D.", "Fit L(N, D) = E + A/N^α + B/D^β.", "For a budget C, minimise L subject to 6ND = C.", "Optionally shift toward smaller N for cheaper inference.", "Train the big model once with confidence."],
        applications: ["Choosing model size for a GPU budget", "Forecasting loss of the final run", "Deciding on over-training for deployment", "Comparing architectures by their scaling exponents"],
      },
      math: [
        { title: "Training FLOPs", formula: "C ≈ 6ND", note: "2ND forward + 4ND backward." },
        { title: "Parametric loss", formula: "E + A/N^α + B/D^β", note: "Epoch re-fit of Chinchilla data: α ≈ 0.35, β ≈ 0.37." },
        { title: "Lagrangian optimum", formula: "αA/N^α = βB/D^β at the optimum", note: "Balance the marginal benefit of parameters and data." },
        { title: "Rule of thumb", formula: "D* ≈ 20 N*", note: "Compute-optimal (for this fit and data)." },
      ],
      pipeline: [{ label: "small runs" }, { label: "fit law" }, { label: "pick N, D for C" }, { label: "big run", accent: "green" }],
      decisionFunction: { text: "N*(C) = argmin_N L(N, C/6N)", mechanism: "Minimising along an isoFLOP curve." },
      assumptions: [{ name: "Same architecture, data and recipe", why: "Constants change with all of them.", check: "Re-fit for your setup." }, { name: "Loss ≈ capability", why: "Downstream skills can emerge non-smoothly.", check: "Track task evals too." }, { name: "Data is not repeated much", why: "Repetition gives diminishing returns.", check: "Data-constrained laws for > 4 epochs." }],
      regularization: [{ name: "Kaplan allocation", formula: "N ∝ C^0.73", note: "Favoured bigger models; revised by Chinchilla." }, { name: "Inference-aware", formula: "add 2N × tokens served", note: "Pushes toward smaller N, more D." }, { name: "MoE scaling", formula: "separate laws for total vs active", note: "Sparsity is its own axis." }],
      hyperparameters: [{ name: "compute budget", range: "1e19 - 1e26+", increasing: "Lower loss.", strategy: "Set by money and time." }, { name: "tokens per parameter", range: "20 - 2000", increasing: "Smaller, cheaper-to-serve model.", strategy: "≈ 20 for research; 100s–1000s for deployed models." }],
      metrics: ["Validation loss vs compute", "Fit residuals", "Downstream benchmark trends"],
      typicalUses: ["Planning and forecasting"],
      diagnostics: ["Final run off the predicted curve → bug, data issue, or LR not transferred (use μP)."],
      advantages: ["Predictability", "Cheap planning from small runs", "Principled size/data trade-off"],
      limitations: [{ name: "Setup-specific constants", note: "do not transfer blindly", fix: "re-fit." }, { name: "Loss ≠ usefulness", note: "post-training and evaluation matter", fix: "measure downstream." }, { name: "Data wall", note: "quality text is finite", fix: "synthetic data, multimodal data, RL." }],
      pitfalls: [{ problem: "Treating 20 tokens/param as a law of nature", solution: "It depends on data and fit; deployed models deliberately exceed it." }],
      workedExample: {
        setup: "Budget C = 5.76 × 10²³ FLOPs (Chinchilla's).",
        steps: ["Minimise L(N, C/6N) along N.", "With the re-fit constants the optimum is N ≈ 72B, D ≈ 1.3T (≈ 18 tokens/param).", "Gopher used 280B params × 300B tokens at similar compute: predicted loss 2.00.", "Chinchilla (70B, 1.4T): predicted 1.97, and it did beat Gopher on most benchmarks."],
        result: "70B on 1.4T beats 280B on 300B at equal compute",
      },
      quickRef: [{ name: "C", formula: "6ND" }, { name: "Chinchilla", formula: "D ≈ 20N" }, { name: "Inference", formula: "2N / token" }],
      code: `import numpy as np
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658   # Besiroglu et al. 2024
L = lambda N, D: E + A / N**a + B / D**b
C = 5.76e23
Ns = np.logspace(9, 12, 400)
best = min(Ns, key=lambda N: L(N, C / (6 * N)))
print(f"N*={best:.2e}, D*={C/(6*best):.2e}")`,
      whyChain: [
        { q: "Why 6 FLOPs per parameter per token?", a: "Forward: one multiply and one add per parameter (2). Backward: gradients with respect to activations and to weights, each about the same cost as forward (4)." },
        { q: "Why do companies over-train small models?", a: "Inference dominates lifetime cost for popular models. A 8B model trained on 15T tokens is slightly worse than compute-optimal for its training budget but far cheaper per answer than a larger compute-optimal model of similar quality." },
      ],
    },
    mount,
  });
})();
