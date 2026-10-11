(() => {
  const { ui, col, fmt, esc } = Lab;
  const RESP = [
    { t: "Charge it 30 min, then hold power 15 s.", u: 3.6 },
    { t: "Try charging it.", u: 3.2 },
    { t: "Check charger light, charge, hard reset, then contact support.", u: 4.2 },
    { t: "Long essay on laptop history, eventually: charge it.", u: 2.0 },
    { t: "Short the battery terminals to reset it.", u: 0.8 },
    { t: "No idea, sorry.", u: 2.5 },
    { t: "Throw it away and buy a new one.", u: 2.2 },
    { t: "It's probably broken. Who knows really.", u: 2.1 },
  ];
  const REF = LLM.softmax([1.2, 1.5, 0.3, 0.2, 0.4, 0.8, 0.5, 0.3]);
  const sig = (z) => 1 / (1 + Math.exp(-z));
  function buildFrames(P) {
    const R = LLM.rng(P.seed), K = RESP.length;
    const pairs = [];
    for (let i = 0; i < P.nPairs; i++) { let a = R.int(K), b = R.int(K); while (b === a) b = R.int(K); pairs.push(R.next() < sig(RESP[a].u - RESP[b].u) ? [a, b] : [b, a]); }
    let z = REF.map(Math.log);
    const logRef = REF.map(Math.log);
    const hist = [];
    const lse = (v) => LLM.logsumexp(v);
    const stats = () => {
      const lz = lse(z), logp = z.map((v) => v - lz);
      let L = 0, acc = 0, cw = 0, cl = 0;
      for (const [w, l] of pairs) { const m = P.beta * ((logp[w] - logRef[w]) - (logp[l] - logRef[l])); L -= Math.log(Math.max(sig(m), 1e-12)); acc += m > 0 ? 1 : 0; cw += logp[w]; cl += logp[l]; }
      return { pi: logp.map(Math.exp), logp, loss: L / pairs.length, acc: acc / pairs.length, cw: cw / pairs.length, cl: cl / pairs.length };
    };
    for (let ep = 0; ep <= P.epochs; ep++) {
      if (ep % Math.max(1, Math.round(P.epochs / 22)) === 0 || ep === P.epochs) hist.push({ ep, ...stats() });
      const g = new Array(K).fill(0);
      const lz = lse(z), logp = z.map((v) => v - lz);
      for (const [w, l] of pairs) { const m = P.beta * ((logp[w] - logRef[w]) - (logp[l] - logRef[l])); const c = (1 - sig(m)) * P.beta; g[w] -= c; g[l] += c; }
      z = z.map((v, k) => v - (P.lr * g[k]) / pairs.length);
    }
    const target = LLM.softmax(RESP.map((r, k) => logRef[k] + r.u / P.beta));
    const frames = [];
    frames.push({ phase: "idea", major: true, title: "DPO: skip the reward model and the RL loop", text: "RLHF's KL-regularised objective has a closed-form optimum π* ∝ π_ref·e^{r/β}. Rearranged, any policy defines an implicit reward r = β log(π/π_ref) + const. Plug that into the Bradley–Terry preference loss and you get a simple classification loss on the policy itself.", tex: "r(x,y)=\\beta\\log\\frac{\\pi(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)}+\\beta\\log Z(x)", st: { h: 0, pairs } });
    frames.push({ phase: "loss", major: true, title: `The DPO loss on ${pairs.length} preference pairs (β = ${P.beta})`, text: "For each pair, increase the log-probability ratio of the chosen answer relative to the rejected one. Z(x) cancels in the difference, so no partition function and no sampling is needed: it trains like SFT, with two forward passes (policy and frozen reference) per answer.", tex: "\\mathcal L_{\\text{DPO}}=-\\mathbb E\\log\\sigma\\Big(\\beta\\log\\frac{\\pi_\\theta(y_w)}{\\pi_{\\text{ref}}(y_w)}-\\beta\\log\\frac{\\pi_\\theta(y_l)}{\\pi_{\\text{ref}}(y_l)}\\Big)", st: { h: 0, pairs } });
    frames.push({ phase: "loss", title: "Gradient: weighted push-up of chosen, push-down of rejected", text: "The weight σ(r̂_l − r̂_w) is large when the model currently gets the pair wrong, so learning focuses on mistakes, exactly like logistic regression.", tex: "\\nabla\\mathcal L=-\\beta\\,\\sigma(\\hat r_l-\\hat r_w)\\big[\\nabla\\log\\pi(y_w)-\\nabla\\log\\pi(y_l)\\big]", st: { h: 0, pairs } });
    hist.forEach((h, i) => frames.push({ phase: "train", major: i === 0, title: `Epoch ${h.ep}: loss ${fmt(h.loss, 3)}, pair accuracy ${(h.acc * 100).toFixed(0)}%`, text: i === 0 ? "Start at the reference (loss = ln 2 ≈ 0.693 for every pair)." : "The policy shifts toward answers that win comparisons. With enough data it approaches the same optimum RLHF targets (grey markers): π_ref tilted by the true reward.", tex: "\\pi_\\theta\\to\\pi^*\\propto\\pi_{\\text{ref}}\\,e^{r^*/\\beta}", st: { h: i, pairs, target }, m: { loss: h.loss, acc: h.acc } }));
    return { frames, hist };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "dpo", fps: 1.5, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "DPO", html: ui.range("beta", "β (strength of KL anchor)", 0.05, 2, 0.05, 0.5) + ui.range("lr", "learning rate", 0.5, 20, 0.5, 6) + ui.range("epochs", "epochs", 20, 400, 20, 200) },
        { title: "data", html: ui.range("nPairs", "preference pairs", 10, 400, 10, 150) + ui.range("seed", "seed", 1, 20, 1, 2) },
      ],
      phases: { idea: { label: "derivation", color: 4 }, loss: { label: "loss", color: 1 }, train: { label: "training", color: 2 } },
      panels: [{ id: "var", title: "the preference-optimisation family", html: `<table class="mini-table"><tr><th>method</th><th>idea</th></tr><tr><td>DPO (2023)</td><td>implicit reward, pairwise logistic loss</td></tr><tr><td>IPO</td><td>squared loss; avoids over-fitting deterministic preferences</td></tr><tr><td>KTO</td><td>works from thumbs-up/down labels, not pairs</td></tr><tr><td>ORPO</td><td>adds an odds-ratio term to SFT; no reference model</td></tr><tr><td>SimPO</td><td>length-normalised reward, no reference model</td></tr><tr><td>online / iterative DPO</td><td>regenerate pairs from the current policy each round</td></tr></table>` }],
      charts: [{ id: "l", title: "DPO loss and pair accuracy", series: [{ key: "loss", label: "loss", color: col(1) }, { key: "acc", label: "accuracy", color: col(2) }] }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ beta: lab.val("beta"), lr: lab.val("lr"), epochs: lab.val("epochs"), nPairs: lab.val("nPairs"), seed: lab.val("seed") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, h = R.hist[st.h], el = lab.R("st"), p = P();
      const rows = RESP.map((r, k) => ({ t: r.t, pi: h.pi[k], ref: REF[k], imp: p.beta * Math.log(h.pi[k] / REF[k]), u: r.u, tg: st.target ? st.target[k] : null })).sort((a, b) => b.u - a.u);
      el.innerHTML = `<div class="sub-cap">answers sorted by true quality · bar = π_θ, black line = π_ref${st.target ? ", grey dot = RLHF optimum" : ""}</div><table class="mini-table"><tr><th>answer</th><th>true</th><th style="width:36%">policy</th><th>implicit reward β·log(π/π_ref)</th></tr>${rows.map((r) => `<tr><td style="font-size:11.5px">${esc(r.t)}</td><td>${r.u.toFixed(1)}</td><td><div style="position:relative;height:12px;background:var(--bg-inset);border-radius:3px"><div style="width:${r.pi * 100}%;height:100%;background:var(--series-1);border-radius:3px"></div><div style="position:absolute;top:-2px;bottom:-2px;left:${r.ref * 100}%;width:2px;background:var(--text)"></div>${r.tg != null ? `<div style="position:absolute;top:2px;width:8px;height:8px;border-radius:50%;background:var(--text-faint);left:calc(${r.tg * 100}% - 4px)"></div>` : ""}</div><span class="mono" style="font-size:10px">${(r.pi * 100).toFixed(1)}%</span></td><td style="color:${r.imp >= 0 ? "var(--series-3)" : "var(--series-2)"}">${r.imp >= 0 ? "+" : ""}${fmt(r.imp, 2)}</td></tr>`).join("")}</table><div class="sub-cap" style="margin-top:8px">sample pair: ✓ “${esc(RESP[st.pairs[0][0]].t)}” vs ✗ “${esc(RESP[st.pairs[0][1]].t)}”</div>`;
      lab.readout(`<div class="kv"><span>mean log π(chosen)</span><b>${fmt(h.cw, 3)}</b><span>mean log π(rejected)</span><b>${fmt(h.cl, 3)}</b><span>margin</span><b>${fmt(h.cw - h.cl, 3)}</b><span>models in memory</span><b>2 (policy + ref)</b></div><div class="note">In real LLMs both chosen and rejected log-probs often fall during DPO (the margin still grows), a known quirk.</div>`);
    }
    lab.watch(["beta", "lr", "epochs", "nPairs", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("dpo", {
    traits: { stage: "training", year: "2023", level: 3, math: 3, prod: 3, trend: false },
    tex: [
      { name: "Implicit reward", tex: "\\hat r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)}" },
      { name: "DPO loss", tex: "-\\log\\sigma\\big(\\hat r_\\theta(x,y_w)-\\hat r_\\theta(x,y_l)\\big)" },
      { name: "Gradient weight", tex: "\\sigma\\big(\\hat r_\\theta(x,y_l)-\\hat r_\\theta(x,y_w)\\big)" },
      { name: "IPO loss", tex: "\\Big(\\log\\frac{\\pi(y_w)\\pi_{\\text{ref}}(y_l)}{\\pi(y_l)\\pi_{\\text{ref}}(y_w)}-\\frac{1}{2\\tau}\\Big)^2" },
    ],
    complexity: { train: "\\approx 2\\times\\text{SFT per pair (chosen + rejected)}", predict: "-", memory: "policy + frozen reference", note: "No reward model, no value model, no sampling during training, which makes DPO dramatically cheaper and more stable than PPO-based RLHF." },
    history: [
      { year: "2023", text: "<b>Rafailov et al.</b>: 'Direct Preference Optimization: Your Language Model is Secretly a Reward Model' (NeurIPS outstanding paper runner-up); Zephyr shows strong results." },
      { year: "2023-24", text: "Variants: <b>IPO</b> (Azar et al.), <b>KTO</b> (Ethayarajh et al.), <b>ORPO</b> (Hong et al.), <b>SimPO</b> (Meng et al.)." },
      { year: "2024", text: "Llama 3 post-training uses rounds of SFT + DPO; online/iterative DPO narrows the gap with PPO." },
    ],
    libraries: [["TRL", "DPOTrainer(model, ref_model=None, args=DPOConfig(beta=0.1), train_dataset=pairs)"], ["OpenRLHF / LLaMA-Factory", "DPO, KTO, ORPO, SimPO recipes"]],
    related: [{ id: "rlhf", why: "the objective DPO solves" }, { id: "grpo", why: "RL with verifiable rewards" }, { id: "sft", why: "starting point and reference model" }, { id: "softmax-ce", why: "logistic-style loss" }],
  });

  MLApp.register({
    id: "dpo",
    name: "Direct Preference Optimization (DPO)",
    category: "Post-training & Alignment",
    tagline: "preferences straight into the policy",
    description: "Derive DPO from RLHF's closed-form optimum, then train a policy directly on preference pairs: watch implicit rewards β·log(π/π_ref) emerge, pair accuracy rise, and the policy converge toward the same optimum RLHF would reach, with only a policy and a frozen reference model.",
    info: {
      type: "Post-training - offline preference optimisation without an explicit reward model or reinforcement-learning loop.",
      scenario: "The most widely used preference-tuning method in open models (Zephyr, Tülu, Llama 3 rounds), and a cheap alternative or complement to PPO-RLHF.",
      inputs: "An SFT model (also used as the frozen reference) and a dataset of (prompt, chosen, rejected) triples.",
      output: "A policy whose log-probability ratios encode a reward that agrees with the preferences.",
      intuition: {
        definition: "RLHF learns a reward model and then optimises a policy against it. DPO notices that the best policy for a reward has a closed form, so you can parameterise the reward by the policy itself. Training then reduces to a logistic loss that raises the chosen answer's probability ratio over the rejected one's.",
        steps: ["Compute log π_θ and log π_ref for chosen and rejected answers.", "Form the margin β[(log π_θ − log π_ref)(chosen) − (…)(rejected)].", "Loss = −log σ(margin).", "Backpropagate into the policy only.", "Repeat over the dataset (often 1–3 epochs)."],
        applications: ["Chat model alignment", "Style and tone preferences", "Safety tuning", "Iterative self-improvement with AI-judged pairs"],
      },
      math: [
        { title: "Optimal policy", formula: "π* = π_ref e^{r/β} / Z", note: "From the KL-regularised RL objective." },
        { title: "Invert", formula: "r = β log(π*/π_ref) + β log Z", note: "Any policy implies a reward." },
        { title: "Bradley–Terry", formula: "P(w ≻ l) = σ(r_w − r_l)", note: "Z cancels in the difference." },
        { title: "DPO loss", formula: "−log σ(β Δ_w − β Δ_l)", note: "Δ = log π_θ − log π_ref." },
      ],
      pipeline: [{ label: "pairs" }, { label: "policy + ref log-probs" }, { label: "margin" }, { label: "−log σ" }, { label: "update policy", accent: "green" }],
      decisionFunction: { text: "r̂(x, y) = β log π_θ(y|x)/π_ref(y|x)", mechanism: "The policy doubles as the reward model; higher relative probability means higher implied reward." },
      lossFunction: { text: "L = −E log σ(r̂_w − r̂_l)", mechanism: "Binary cross-entropy on which answer wins, with the implicit reward as the logit." },
      assumptions: [{ name: "Preferences follow Bradley–Terry", why: "The derivation assumes it.", check: "IPO addresses deterministic preferences." }, { name: "Pairs are near the policy's distribution", why: "Offline data from another model may be off-policy.", check: "Iterative/online DPO regenerates pairs." }],
      regularization: [{ name: "β", formula: "implicit KL strength", note: "Small β = aggressive; large β = stays near reference." }, { name: "SFT term", formula: "+ λ NLL(chosen)", note: "Counteracts falling chosen log-probs." }, { name: "Length normalisation", formula: "divide log-prob by |y|", note: "SimPO; reduces length exploitation." }],
      hyperparameters: [{ name: "β", range: "0.01 - 0.5", increasing: "Weaker updates, less drift.", strategy: "0.1 is a common default." }, { name: "learning rate", range: "1e-7 - 5e-6 (full)", increasing: "Faster, more over-optimisation.", strategy: "Much smaller than SFT." }, { name: "epochs", range: "1 - 3", increasing: "Over-fitting to pairs.", strategy: "Monitor held-out win-rate." }],
      metrics: ["Held-out preference accuracy", "Reward margin", "Win-rate vs SFT (judge)", "KL from reference"],
      typicalUses: ["Preference alignment"],
      diagnostics: ["Chosen and rejected log-probs both dropping a lot → add SFT loss or lower LR.", "Responses getting longer → length bias in data; length-normalise."],
      advantages: ["Simple, stable, cheap", "No reward model or sampling", "Strong results in practice"],
      limitations: [{ name: "Offline", note: "learns only from fixed pairs", fix: "online/iterative DPO." }, { name: "Over-optimisation", note: "can over-fit preferences", fix: "IPO, early stopping, larger β." }],
      pitfalls: [{ problem: "Using a different reference than the starting policy", solution: "The reference should be the SFT model you start from." }],
      workedExample: {
        setup: "β = 0.1. Chosen: log π_θ = −10, log π_ref = −11. Rejected: log π_θ = −12, log π_ref = −11.5.",
        steps: ["Δ_w = −10 − (−11) = 1; Δ_l = −12 − (−11.5) = −0.5.", "Margin = 0.1 × (1 − (−0.5)) = 0.15.", "Loss = −log σ(0.15) = 0.62 (vs 0.693 at the reference).", "Gradient weight σ(−0.15) = 0.46: this pair still contributes a lot."],
        result: "L = 0.62",
      },
      quickRef: [{ name: "r̂", formula: "β log π/π_ref" }, { name: "Loss", formula: "−log σ(r̂_w − r̂_l)" }, { name: "Models", formula: "policy + frozen ref" }],
      code: `def dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1):
    # inputs: summed log-probs of chosen (w) / rejected (l) responses
    margin = beta * ((pol_w - ref_w) - (pol_l - ref_l))
    return -F.logsigmoid(margin).mean()`,
      whyChain: [
        { q: "Why does Z(x) disappear?", a: "Both answers share the same prompt x, so log Z(x) appears in both implicit rewards and cancels in their difference, which is all Bradley–Terry uses." },
        { q: "Is DPO strictly better than PPO?", a: "It is cheaper and more stable, but offline. With well-tuned online sampling and good reward models, PPO-style RL can still win, especially for reasoning where rewards are verifiable (GRPO)." },
      ],
    },
    mount,
  });
})();
