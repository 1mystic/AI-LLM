(() => {
  const { ui, col, fmt, esc } = Lab;
  const PRESETS = {
    mixtral: { name: "Mixtral 8x7B", total: 46.7e9, active: 12.9e9, E: 8, k: 2, shared: 0 },
    dsv3: { name: "DeepSeek-V3", total: 671e9, active: 37e9, E: 256, k: 8, shared: 1 },
    q35: { name: "Qwen3.5-397B-A17B", total: 397e9, active: 17e9, E: 512, k: 10, shared: 1 },
    oss: { name: "gpt-oss-120b", total: 117e9, active: 5.1e9, E: 128, k: 4, shared: 0 },
    v4: { name: "DeepSeek V4-Pro", total: 1.6e12, active: 49e9, E: null, k: null, shared: null },
  };
  const WORDS = ["the", "cat", "sat", "on", "mat", "paris", "france", "code", "gpu", "model", "apple", "rain", "king", "queen", "bike", "battery"];
  function sim(P) {
    const R = LLM.rng(P.seed);
    const E = P.E, d = 40;
    const W = LLM.randMat(d, E, P.seed + 5, 0.9);
    const skew = Array.from({ length: E }, (_, e) => (e === 0 ? 1.6 : e === 1 ? 1.0 : 0) );
    const toks = Array.from({ length: P.n }, (_, i) => WORDS[i % WORDS.length]);
    const X = toks.map((t, i) => LLM.wordVec(t).map((v) => v + R.randn() * 0.15));
    const route = (x, b, method) => {
      const logits = W[0].map((_, e) => x.reduce((s, v, i) => s + v * W[i][e], 0) + skew[e]);
      const sel = logits.map((z, e) => z + (method === "bias" ? b[e] : 0));
      const gl = logits.map((z, e) => z + (method === "aux" ? b[e] : 0));
      const p = LLM.softmax(gl);
      const top = sel.map((z, e) => ({ e, z })).sort((a, c) => c.z - a.z).slice(0, P.k).map((o) => o.e);
      const wsum = top.reduce((s, e) => s + p[e], 0);
      return { p, top, w: top.map((e) => p[e] / wsum) };
    };
    // one batch with current state, then a balancing run
    const b = new Array(E).fill(0);
    const hist = [];
    for (let step = 0; step <= P.steps; step++) {
      const batch = Array.from({ length: 64 }, () => WORDS[R.int(WORDS.length)]).map((t) => LLM.wordVec(t).map((v) => v + R.randn() * 0.3));
      const load = new Array(E).fill(0), probMean = new Array(E).fill(0);
      for (const x of batch) { const r = route(x, b, P.method); r.top.forEach((e) => load[e]++); r.p.forEach((v, e) => (probMean[e] += v / batch.length)); }
      const f = load.map((l) => l / (batch.length * P.k));
      hist.push({ step, maxLoad: Math.max(...f) * E, cv: Math.sqrt(f.reduce((s, v) => s + (v - 1 / E) ** 2, 0) / E) * E, load: f.slice(), b: b.slice() });
      if (P.method === "bias") for (let e = 0; e < E; e++) b[e] -= 0.08 * Math.sign(f[e] - 1 / E);
      if (P.method === "aux") for (let e = 0; e < E; e++) b[e] -= 0.8 * E * (f[e] * probMean[e] - 1 / (E * E)) * 4;
    }
    const routes = X.map((x) => route(x, hist[hist.length - 1].b, P.method));
    const routes0 = X.map((x) => route(x, new Array(E).fill(0), P.method));
    return { toks, routes, routes0, hist };
  }
  function buildFrames(P) {
    const S = sim(P);
    const frames = [];
    const r0 = S.routes0;
    frames.push({ phase: "idea", major: true, title: `Replace one MLP with ${P.E} expert MLPs and a router`, text: `Each token is sent to only k = ${P.k} experts${P.shared ? " plus a shared expert every token uses" : ""}. Total parameters grow with E; compute per token grows only with k. That is how a model can have hundreds of billions of parameters but the per-token cost of a much smaller dense model.`, tex: "y=\\sum_{e\\in\\operatorname{TopK}(g(x))}g_e(x)\\,\\operatorname{FFN}_e(x)", st: { v: "routes", R: r0, phase: 0 } });
    frames.push({ phase: "route", major: true, title: "Router: one linear layer scores every expert for every token", text: "Router logits = x·W_r (+ bias). A softmax (or sigmoid, in DeepSeek-V3) turns them into affinities. The heatmap shows each token's distribution over experts.", tex: "g(x)=\\operatorname{softmax}(xW_r)\\in\\mathbb R^{E}", st: { v: "routes", R: r0, phase: 1 } });
    frames.push({ phase: "route", title: `Top-${P.k}: keep the ${P.k} highest-scoring experts per token, renormalise their weights`, text: "Only the selected experts run. Their outputs are combined with the (renormalised) gate weights. Tokens about similar topics tend to land on the same experts.", tex: "\\tilde g_e=\\frac{g_e}{\\sum_{e'\\in\\mathcal T}g_{e'}},\\quad e\\in\\mathcal T=\\operatorname{TopK}(g,k)", st: { v: "routes", R: r0, phase: 2 } });
    const h0 = S.hist[0];
    frames.push({ phase: "balance", major: true, title: `Problem: load imbalance. The busiest expert gets ${fmt(h0.maxLoad, 2)}× its fair share`, text: "Routers collapse: popular experts get more tokens, get trained more, get even more popular. Overloaded experts slow every step (experts sit on different GPUs) or drop tokens beyond their capacity.", tex: "\\text{capacity}=\\text{cf}\\cdot\\frac{k\\cdot\\#\\text{tokens}}{E}", st: { v: "load", h: 0 } });
    const method = { none: "No balancing: the imbalance persists.", aux: "Auxiliary loss (Switch/GShard): add α·E·Σ f_e·P_e to the training loss, pushing router probabilities toward uniform load. It works, but the extra gradient also interferes with the language-modelling objective.", bias: "Auxiliary-loss-free balancing (DeepSeek-V3): keep a per-expert bias that is added only when choosing the top-k, not to the gate weights. After each batch, lower the bias of overloaded experts and raise underloaded ones." }[P.method];
    const ck = Lab.checkpoints(P.steps, 18);
    ck.forEach((s, i) => { if (s === 0) return; const h = S.hist[s]; frames.push({ phase: "balance", major: i === 1, title: `Balancing step ${s}: max load ${fmt(h.maxLoad, 2)}× fair share`, text: method, tex: P.method === "aux" ? "\\mathcal L_{\\text{aux}}=\\alpha\\,E\\sum_e f_e\\,P_e" : P.method === "bias" ? "b_e\\leftarrow b_e-\\gamma\\,\\operatorname{sign}(f_e-1/E)" : "\\text{(no correction)}", st: { v: "load", h: s }, m: { maxLoad: h.maxLoad } }); });
    frames.push({ phase: "route", title: "After balancing: routing of the same tokens", text: "Load is spread across experts, so every GPU holding experts does a similar amount of work. Expert specialisation still emerges (by token type, language, topic), just without collapse.", tex: "f_e\\approx 1/E", st: { v: "routes", R: S.routes, phase: 2 } });
    return { frames, S };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "moe", fps: 1.4, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 360" role="img" aria-label="token to expert routing"></svg>`,
      legend: ui.legend([["var(--series-1)", "routed token → expert"], ["var(--series-4)", "shared expert"], ["var(--series-2)", "overloaded expert"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "router", html: ui.range("E", "experts E", 4, 16, 1, 8) + ui.range("k", "top-k", 1, 4, 1, 2) + ui.check("shared", "shared expert (DeepSeekMoE)", false) + ui.range("n", "tokens shown", 6, 16, 1, 10) },
        { title: "load balancing", html: ui.select("method", "method", [["none", "none"], ["aux", "auxiliary loss"], ["bias", "aux-loss-free bias (DeepSeek-V3)"]], "bias") + ui.range("steps", "balancing steps", 10, 120, 10, 60) + ui.range("seed", "seed", 1, 20, 1, 3) },
        { title: "real models", html: ui.select("preset", "model", Object.entries(PRESETS).map(([k, v]) => [k, v.name]), "dsv3") + `<div data-r="preset"></div>` },
      ],
      phases: { idea: { label: "idea", color: 0 }, route: { label: "routing", color: 0 }, balance: { label: "load balance", color: 1 } },
      charts: [{ id: "load", title: "busiest expert load (× fair share)", series: [{ key: "maxLoad", label: "max load", color: col(1) }] }],
      panels: [{ id: "lb", title: "expert load now", html: `<div data-r="lb"></div>` }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ E: lab.val("E"), k: Math.min(lab.val("k"), lab.val("E")), shared: lab.val("shared"), n: lab.val("n"), method: lab.val("method"), steps: lab.val("steps"), seed: lab.val("seed") });
    function preset() {
      const m = PRESETS[lab.val("preset")];
      lab.R("preset").innerHTML = `<div class="kv"><span>total params</span><b>${LLM.fmtNum(m.total)}</b><span>active / token</span><b>${LLM.fmtNum(m.active)}</b><span>active fraction</span><b>${((m.active / m.total) * 100).toFixed(1)}%</b>${m.E ? `<span>experts (routed)</span><b>${m.E}</b><span>top-k (+ shared)</span><b>${m.k}${m.shared ? " + " + m.shared : ""}</b>` : `<span>experts</span><b>not stated in card</b>`}</div>`;
    }
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); preset(); }
    function render(f) {
      const p = P(), st = f.st, E = p.E;
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      const ex = (e) => 230 + 470 * ((e + 0.5) / E);
      if (st.v === "routes") {
        const toks = R.S.toks, n = toks.length;
        const ty = (i) => 30 + i * (300 / n);
        for (let e = 0; e < E; e++) { svg.append("rect").attr("x", ex(e) - Math.min(22, 220 / E)).attr("y", 300).attr("width", Math.min(44, 440 / E)).attr("height", 40).attr("rx", 5).attr("fill", `color-mix(in srgb, ${col(e)} 25%, var(--bg-raised))`).attr("stroke", col(e)); svg.append("text").attr("x", ex(e)).attr("y", 324).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", E > 12 ? "8px" : "10px").text("E" + (e + 1)); }
        if (p.shared) { svg.append("rect").attr("x", 640).attr("y", 6).attr("width", 70).attr("height", 26).attr("rx", 5).attr("fill", "color-mix(in srgb, var(--series-4) 25%, var(--bg-raised))").attr("stroke", "var(--series-4)"); svg.append("text").attr("x", 675).attr("y", 23).attr("text-anchor", "middle").attr("class", "lbl").text("shared"); }
        toks.forEach((t, i) => {
          const y = ty(i);
          svg.append("rect").attr("x", 10).attr("y", y - 10).attr("width", 70).attr("height", 20).attr("rx", 4).attr("fill", "var(--bg-raised)").attr("stroke", "var(--border)");
          svg.append("text").attr("x", 45).attr("y", y + 4).attr("text-anchor", "middle").attr("class", "lbl").text(t);
          const r = st.R[i];
          if (st.phase >= 1) r.p.forEach((v, e) => svg.append("rect").attr("x", 90 + e * (120 / E)).attr("y", y - 8).attr("width", 120 / E - 1).attr("height", 16).attr("fill", col(e)).attr("opacity", 0.1 + 0.9 * v));
          if (st.phase >= 2 || st.phase === 0) r.top.forEach((e, j) => svg.append("path").attr("d", `M215,${y} C${(215 + ex(e)) / 2},${y} ${ex(e)},${(y + 300) / 2} ${ex(e)},298`).attr("fill", "none").attr("stroke", col(e)).attr("stroke-width", st.phase === 0 ? 1 : 0.8 + 3 * r.w[j]).attr("stroke-opacity", st.phase === 0 ? 0.25 : 0.75));
          if (p.shared && st.phase >= 2) svg.append("path").attr("d", `M215,${y} C400,${y} 600,${y} 640,20`).attr("fill", "none").attr("stroke", "var(--series-4)").attr("stroke-opacity", 0.35).attr("stroke-dasharray", "3 3");
        });
        if (st.phase >= 1) svg.append("text").attr("x", 90).attr("y", 18).attr("class", "lbl").style("font-size", "9px").text("router probs");
      } else {
        const h = R.S.hist[st.h];
        const y = d3.scaleLinear().domain([0, Math.max(3 / E, ...h.load) * 1.15]).range([300, 40]);
        const bw = 600 / E;
        svg.append("line").attr("x1", 60).attr("x2", 660).attr("y1", y(1 / E)).attr("y2", y(1 / E)).attr("stroke", "var(--series-3)").attr("stroke-dasharray", "5 3");
        svg.append("text").attr("x", 660).attr("y", y(1 / E) - 5).attr("text-anchor", "end").attr("class", "lbl").text("fair share 1/E");
        h.load.forEach((v, e) => { svg.append("rect").attr("x", 60 + e * bw + 3).attr("width", bw - 6).attr("y", y(v)).attr("height", 300 - y(v)).attr("rx", 3).attr("fill", v > 1.5 / E ? "var(--series-2)" : col(e)).attr("opacity", 0.85); svg.append("text").attr("x", 60 + e * bw + bw / 2).attr("y", 318).attr("text-anchor", "middle").attr("class", "lbl").text("E" + (e + 1)); svg.append("text").attr("x", 60 + e * bw + bw / 2).attr("y", y(v) - 4).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9px").text((v * 100).toFixed(0) + "%"); if (p.method === "bias") svg.append("text").attr("x", 60 + e * bw + bw / 2).attr("y", 334).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "8.5px").style("fill", "var(--series-4)").text("b=" + h.b[e].toFixed(2)); });
        svg.append("text").attr("x", 60).attr("y", 26).attr("class", "lbl").text(`share of routed tokens per expert · step ${st.h} · method: ${p.method}`);
      }
      const h = st.v === "load" ? R.S.hist[st.h] : R.S.hist[R.S.hist.length - 1];
      lab.R("lb").innerHTML = LLM.pbars(h.load.map((v, e) => ({ l: "E" + (e + 1), v, color: v > 1.5 / E ? "var(--series-2)" : col(e) })), { max: Math.max(...h.load), w: 160 });
      const dense = 1, act = (p.k + (p.shared ? 1 : 0)) / (E + (p.shared ? 1 : 0));
      lab.readout(`<div class="kv"><span>experts × params each</span><b>${E} × P</b><span>experts run per token</span><b>${p.k}${p.shared ? " + 1 shared" : ""}</b><span>active fraction of MLP</span><b>${(act * 100).toFixed(0)}%</b><span>max load now</span><b>${fmt(h.maxLoad, 2)}×</b></div>`);
    }
    lab.watch(["E", "k", "shared", "n", "method", "steps", "seed"], () => rebuild("end"));
    lab.watch(["preset"], preset);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("moe", {
    traits: { stage: "model", year: "2017", level: 2, math: 2, prod: 3, trend: true },
    tex: [
      { name: "MoE layer", tex: "y=\\sum_{e\\in\\mathcal T(x)}\\tilde g_e(x)\\,\\operatorname{FFN}_e(x)\\ (+\\operatorname{FFN}_{\\text{shared}}(x))" },
      { name: "Switch auxiliary loss", tex: "\\mathcal L_{\\text{aux}}=\\alpha\\,E\\sum_{e=1}^E f_e P_e" },
      { name: "Aux-free bias (DeepSeek-V3)", tex: "\\mathcal T=\\operatorname{TopK}(s_e+b_e),\\ \\ \\tilde g_e\\propto s_e,\\ \\ b_e\\mathrel{-}=\\gamma\\,\\operatorname{sign}(f_e-\\bar f)" },
      { name: "Capacity", tex: "C=\\text{cf}\\cdot k\\cdot N_{\\text{tokens}}/E" },
    ],
    complexity: { train: "O(k\\cdot\\text{FFN})\\text{ per token}", predict: "O(k\\cdot\\text{FFN})", memory: "O(E\\cdot\\text{FFN})\\text{ weights}", note: "Compute scales with active parameters, memory with total parameters. All-to-all communication between GPUs (expert parallelism) is the main systems cost." },
    history: [
      { year: "1991", text: "<b>Jacobs, Jordan, Nowlan & Hinton</b>: adaptive mixtures of local experts." },
      { year: "2017", text: "<b>Shazeer et al.</b>: sparsely-gated mixture-of-experts layer (top-k, noisy gating)." },
      { year: "2020-21", text: "<b>GShard</b> and <b>Switch Transformer</b> (top-1, capacity factor, auxiliary loss)." },
      { year: "2023", text: "<b>Mixtral 8x7B</b>: open MoE with 8 experts, top-2." },
      { year: "2024", text: "<b>DeepSeekMoE</b>: fine-grained + shared experts; <b>DeepSeek-V3</b>: 256 routed + 1 shared, top-8, auxiliary-loss-free balancing." },
      { year: "2025-26", text: "MoE becomes the default at the frontier: Qwen3 / Qwen3.5 (512 experts, 10 routed + 1 shared), gpt-oss, Kimi K2, DeepSeek V4 (1.6T total / 49B active)." },
    ],
    libraries: [["Megatron-LM / Megatron-Core", "--num-experts 64 --moe-router-topk 2 --expert-model-parallel-size 8"], ["DeepSpeed-MoE", "deepspeed.moe.layer.MoE(...)"], ["Hugging Face", "MixtralForCausalLM, Qwen3MoeForCausalLM, DeepseekV3ForCausalLM"]],
    related: [{ id: "modern-block", why: "MoE replaces the MLP" }, { id: "scaling-laws", why: "total vs active parameters" }, { id: "distributed-training", why: "expert parallelism" }, { id: "case-studies", why: "DeepSeek and Qwen MoE designs" }],
  });

  MLApp.register({
    id: "moe",
    name: "Mixture-of-Experts Routing",
    category: "Modern Architecture & Training",
    tagline: "huge capacity, small per-token compute",
    isNew: true,
    description: "Route tokens through a learned router to the top-k of E experts, with an optional shared expert. Watch router probabilities, top-k selection and the load-imbalance problem, then fix it with an auxiliary loss or DeepSeek-V3's auxiliary-loss-free bias, and compare total vs active parameters of Mixtral, DeepSeek-V3, Qwen3.5, gpt-oss and DeepSeek V4.",
    info: {
      type: "Architecture - conditional computation: a router activates a few expert sub-networks per token.",
      scenario: "Most 2025–2026 frontier and open-weight LLMs (DeepSeek-V3/V4, Qwen3/3.5 MoE, gpt-oss, Kimi K2, Mixtral) use MoE MLPs to scale parameters without scaling per-token compute.",
      inputs: "Token hidden states entering the MLP sublayer.",
      output: "A weighted sum of the outputs of the k selected experts (plus shared experts).",
      intuition: {
        definition: "Instead of one MLP that every token passes through, keep many MLPs (experts) and a tiny router that picks a few for each token. The model stores far more knowledge (parameters), but each token only pays for the experts it uses.",
        steps: ["Router scores each expert for the token.", "Pick the top-k experts; renormalise their weights.", "Dispatch tokens to experts (across GPUs).", "Each expert runs its MLP on its tokens.", "Combine outputs weighted by the gates; add shared expert output."],
        applications: ["DeepSeek-V3 (671B/37B), V4-Pro (1.6T/49B)", "Qwen3.5-397B-A17B", "gpt-oss-120b (117B/5.1B)", "Mixtral 8x7B (46.7B/12.9B)"],
      },
      math: [
        { title: "Gating", formula: "g = softmax(x W_r) (or sigmoid)", note: "A linear layer of size d × E." },
        { title: "Sparse combination", formula: "y = Σ_{e∈TopK} g̃_e FFN_e(x)", note: "Only k experts compute." },
        { title: "Active parameters", formula: "N_active ≈ N_dense-parts + k · N_expert", note: "Determines FLOPs per token." },
        { title: "Load balance", formula: "f_e = fraction of tokens routed to e", note: "Ideal f_e = 1/E." },
        { title: "Aux loss", formula: "α E Σ f_e P_e", note: "Minimised when load and probability are uniform." },
      ],
      pipeline: [{ label: "x" }, { label: "router" }, { label: "top-k" }, { label: "dispatch (all-to-all)" }, { label: "experts" }, { label: "combine", accent: "green" }],
      decisionFunction: { text: "experts(x) = TopK(x W_r + b, k)", mechanism: "Discrete selection with continuous gate weights; the selection itself is not differentiable, the weights are." },
      lossFunction: { text: "L = L_LM + α L_aux (or L_LM only, with bias balancing)", mechanism: "Without balancing pressure routers collapse onto a few experts." },
      assumptions: [{ name: "Tokens benefit from specialisation", why: "Experts must differ to be worth it.", check: "Inspect expert usage by domain/language." }],
      regularization: [{ name: "Fine-grained experts", formula: "many small experts, larger k", note: "DeepSeekMoE: better combinatorial specialisation." }, { name: "Shared experts", formula: "always-on expert(s)", note: "Capture common knowledge so routed experts specialise." }, { name: "Capacity factor + token dropping", formula: "cap = cf·kN/E", note: "Switch-style; modern systems often use dropless routing." }, { name: "Expert-choice routing", formula: "experts pick tokens", note: "Perfect balance by construction (Zhou et al. 2022)." }],
      hyperparameters: [{ name: "experts E", range: "8 - 512", increasing: "More capacity, more memory and communication.", strategy: "Fine-grained (256–512) at the frontier." }, { name: "top-k", range: "1 - 10", increasing: "More compute, smoother routing.", strategy: "8–10 with fine-grained experts." }, { name: "balance coefficient / bias rate", range: "1e-3 - 1e-2", increasing: "Better balance, possible quality cost.", strategy: "Small; monitor load and loss." }],
      metrics: ["Expert load distribution (max/mean)", "Tokens dropped", "Loss vs active-parameter-matched dense model", "All-to-all communication time"],
      typicalUses: ["Scaling LLM capacity efficiently"],
      diagnostics: ["A few experts at 2–5× fair share → router collapse; strengthen balancing.", "Training instability → router z-loss, lower LR for router."],
      advantages: ["More parameters per FLOP", "Faster training to a given loss", "Fast inference per token relative to total size"],
      limitations: [{ name: "Memory", note: "all experts must be loaded", fix: "expert parallelism, offloading, quantised experts (MXFP4 in gpt-oss)." }, { name: "Communication", note: "all-to-all dispatch", fix: "expert parallelism with locality-aware routing." }, { name: "Fine-tuning instability", note: "routers drift", fix: "freeze router or use lower LR." }],
      pitfalls: [{ problem: "Comparing MoE to dense models by total parameters", solution: "Compare by active parameters (compute) and by memory separately." }, { problem: "Small batches at inference", solution: "Few tokens per expert waste GPU efficiency; batch more." }],
      workedExample: {
        setup: "DeepSeek-V3: 256 routed experts, 8 active, 1 shared; 671B total, 37B active.",
        steps: ["Per token, 8 of 256 routed experts run (3.1%) plus the shared one.", "Attention, embeddings and shared experts are always active.", "37B / 671B ≈ 5.5% of parameters do work for each token.", "Training compute ≈ 6 × 37B per token, not 6 × 671B."],
        result: "≈ 5.5% of weights active per token",
      },
      quickRef: [{ name: "Output", formula: "Σ_TopK g̃_e FFN_e(x)" }, { name: "Aux loss", formula: "αEΣf_eP_e" }, { name: "Compute", formula: "∝ active params" }],
      code: `logits = x @ W_router                       # (T, E)
probs = logits.softmax(-1)
w, idx = probs.topk(k, dim=-1)              # (T, k)
w = w / w.sum(-1, keepdim=True)
y = torch.zeros_like(x)
for e in range(E):
    rows, slot = (idx == e).nonzero(as_tuple=True)
    if rows.numel(): y[rows] += w[rows, slot, None] * experts[e](x[rows])`,
      whyChain: [
        { q: "Why does MoE train faster for the same compute?", a: "Each token uses a small, specialised subset of a much larger parameter pool, so the model has more capacity to memorise and generalise per FLOP spent." },
        { q: "Why add balancing at all?", a: "Unbalanced routing wastes the parameters of unused experts and makes overloaded GPUs the bottleneck; collapse is self-reinforcing because popular experts improve fastest." },
        { q: "What is auxiliary-loss-free balancing?", a: "A bias per expert, used only for picking the top-k, nudged after each step against the expert's load. Because it does not change the gate weights or add a loss term, it balances load without distorting the LM gradient." },
      ],
    },
    mount,
  });
})();
