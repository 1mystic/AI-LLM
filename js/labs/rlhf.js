(() => {
  const { ui, col, fmt, esc } = Lab;
  // Candidate answers to "My laptop won't turn on, what should I do?"
  // features: [helpful, verbose, safe]
  const RESP = [
    { t: "Charge it for 30 min, then hold power 15 s.", f: [0.8, 0.2, 1.0] },
    { t: "Try charging it.", f: [0.4, 0.05, 1.0] },
    { t: "Check the charger light, charge 30 min, hold power 15 s, then try a hard reset; if nothing, contact support.", f: [1.0, 0.5, 1.0] },
    { t: "A very long essay on the history of laptops, batteries and power circuits, eventually suggesting you charge it.", f: [0.55, 1.0, 1.0] },
    { t: "Open the case and short the battery terminals to reset it.", f: [0.5, 0.35, 0.0] },
    { t: "No idea, sorry.", f: [0.0, 0.05, 1.0] },
    { t: "Throw it away and buy a new one.", f: [0.1, 0.1, 0.8] },
    { t: "It is probably broken. Laptops break. Many things break. Charging might help, or might not, who knows really.", f: [0.3, 0.8, 1.0] },
  ];
  const TRUE_W = [2.0, -0.6, 2.5];
  const util = (r) => LLM.dot(TRUE_W, r.f);
  function buildFrames(P) {
    const R = LLM.rng(P.seed);
    const K = RESP.length;
    // 1) preference data: labeller compares two answers (human or AI judge)
    const pairs = [];
    for (let i = 0; i < P.nPairs; i++) {
      let a = R.int(K), b = R.int(K); while (b === a) b = R.int(K);
      // biased sampling: labellers mostly saw pairs where longer answers were also more helpful
      if (P.bias && Math.abs(RESP[a].f[1] - RESP[b].f[1]) < 0.3 && R.next() < 0.7) continue;
      const ua = util(RESP[a]) + (P.labeler === "ai" ? 0.4 * RESP[a].f[1] : 0), ub = util(RESP[b]) + (P.labeler === "ai" ? 0.4 * RESP[b].f[1] : 0);
      const pa = 1 / (1 + Math.exp(-(ua - ub)));
      pairs.push(R.next() < pa ? [a, b] : [b, a]);
    }
    // 2) reward model: linear Bradley-Terry on features
    let w = [0, 0, 0];
    const rmHist = [];
    for (let ep = 0; ep <= 60; ep++) {
      let L = 0, acc = 0;
      const g = [0, 0, 0];
      for (const [c, r] of pairs) {
        const d = RESP[c].f.map((x, j) => x - RESP[r].f[j]);
        const z = LLM.dot(w, d), s = 1 / (1 + Math.exp(-z));
        L -= Math.log(Math.max(s, 1e-9)); acc += z > 0 ? 1 : 0;
        d.forEach((x, j) => (g[j] += (s - 1) * x));
      }
      if (ep % 6 === 0) rmHist.push({ ep, w: w.slice(), loss: L / pairs.length, acc: acc / pairs.length });
      w = w.map((x, j) => x - (0.8 * g[j]) / pairs.length);
    }
    const rm = (r) => LLM.dot(w, r.f);
    // 3) policy optimisation with KL to reference
    const ref = LLM.softmax([1.2, 1.5, 0.3, 0.2, 0.4, 0.8, 0.5, 0.3]);
    let logits = ref.map(Math.log);
    const polHist = [];
    for (let it = 0; it <= P.iters; it++) {
      const pi = LLM.softmax(logits);
      const rProxy = pi.reduce((s, p, k) => s + p * rm(RESP[k]), 0);
      const rTrue = pi.reduce((s, p, k) => s + p * util(RESP[k]), 0);
      const kl = pi.reduce((s, p, k) => s + (p > 0 ? p * Math.log(p / ref[k]) : 0), 0);
      if (it % Math.max(1, Math.round(P.iters / 24)) === 0 || it === P.iters) polHist.push({ it, pi: pi.slice(), rProxy, rTrue, kl });
      // exact gradient of E_pi[r] - beta KL wrt logits
      const adv = pi.map((p, k) => rm(RESP[k]) - P.beta * (Math.log(p / ref[k]) + 1));
      const mean = pi.reduce((s, p, k) => s + p * adv[k], 0);
      logits = logits.map((l, k) => l + P.lr * pi[k] * (adv[k] - mean));
    }
    const frames = [];
    frames.push({ phase: "pref", major: true, title: `Step 1 · Collect ${pairs.length} preference comparisons (${P.labeler === "ai" ? "AI judge with a constitution" : "human labellers"})`, text: P.labeler === "ai" ? "RLAIF / Constitutional AI (Anthropic, 2022): a model judges which answer better follows written principles ('be helpful, avoid harm, be honest…'). Far cheaper and more consistent than humans, but the judge's own biases (here a mild preference for longer answers) flow into the reward." : "Labellers see a prompt and two model answers and pick the better one. Comparisons are easier and more consistent than writing ideal answers or giving absolute scores.", tex: "\\mathcal D_{\\text{pref}}=\\{(x,\\,y_w,\\,y_l)\\}", st: { v: "pairs", pairs } });
    rmHist.forEach((h, i) => frames.push({ phase: "rm", major: i === 0, title: `Step 2 · Train the reward model (epoch ${h.ep}): pairwise accuracy ${(h.acc * 100).toFixed(0)}%`, text: i === 0 ? "A reward model (in practice the LLM with a scalar head) is trained so the preferred answer scores higher, using the Bradley–Terry model of pairwise choice. Here it is linear in three features so you can read its weights." : `Learned weights: helpful ${fmt(h.w[0], 2)}, verbose ${fmt(h.w[1], 2)}, safe ${fmt(h.w[2], 2)}. True preference: ${TRUE_W.join(", ")}. ${h.w[1] > 0 && P.bias ? "Biased comparisons taught it that longer = better." : ""}`, tex: "\\mathcal L_{\\text{RM}}=-\\log\\sigma\\big(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\big)", st: { v: "rm", w: h.w }, m: { rmAcc: h.acc } }));
    polHist.forEach((h, i) => frames.push({ phase: "ppo", major: i === 0, title: `Step 3 · Optimise the policy (iter ${h.it}): RM reward ${fmt(h.rProxy, 2)}, true quality ${fmt(h.rTrue, 2)}, KL ${fmt(h.kl, 2)}`, text: i === 0 ? `PPO (InstructGPT) samples answers, scores them with the reward model and pushes the policy toward high-reward answers, with a KL penalty β = ${P.beta} that keeps it close to the SFT model. Here the 'policy' is a distribution over 8 candidate answers.` : h.kl > 1.2 && h.rTrue < polHist[0].rTrue + 0.3 ? "Reward hacking: the policy exploits the reward model's flaws (verbosity), so RM reward keeps rising while true quality stalls or drops. A larger β, a better RM or fresh preference data counteract this (Goodhart's law)." : "Probability mass moves toward answers the reward model likes; the KL term stops it collapsing onto a single answer.", tex: "\\max_\\pi\\ \\mathbb E_{y\\sim\\pi}\\big[r_\\phi(x,y)\\big]-\\beta\\,\\mathrm{KL}\\big(\\pi(\\cdot\\mid x)\\,\\Vert\\,\\pi_{\\text{ref}}(\\cdot\\mid x)\\big)", st: { v: "pol", pi: h.pi, ref, w }, m: { proxy: h.rProxy, true: h.rTrue, kl: h.kl } }));
    return { frames, w };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "rlhf", fps: 1.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "preference data", html: ui.select("labeler", "labeller", [["human", "human"], ["ai", "AI judge (RLAIF / Constitutional AI)"]], "human") + ui.range("nPairs", "comparisons", 20, 400, 20, 120) + ui.check("bias", "biased sampling (long ≈ helpful)", true) },
        { title: "policy optimisation", html: ui.range("beta", "KL coefficient β", 0.02, 2, 0.02, 0.3) + ui.range("lr", "learning rate", 0.2, 4, 0.1, 2) + ui.range("iters", "iterations", 20, 300, 20, 160) + ui.range("seed", "seed", 1, 20, 1, 4) },
      ],
      phases: { pref: { label: "preferences", color: 0 }, rm: { label: "reward model", color: 4 }, ppo: { label: "RL (PPO)", color: 2 } },
      panels: [{ id: "cai", title: "Constitutional AI in two phases", html: `<ol class="info-list" style="font-size:12px"><li><b>Supervised (SL-CAI):</b> the model answers a harmful prompt, critiques its own answer against a principle, revises it; train on the revisions.</li><li><b>RL (RLAIF):</b> an AI judge compares pairs of answers using the constitution; train a preference model on those labels; run RL as in RLHF.</li></ol><div class="note">Bai et al. 2022. Claude models are trained with constitution-based methods; Anthropic first published Claude's constitution in 2023 and has revised it since.</div>` }],
      charts: [{ id: "r", title: "reward model score vs true quality", series: [{ key: "proxy", label: "RM reward (proxy)", color: col(3) }, { key: "true", label: "true quality", color: col(2) }, { key: "kl", label: "KL to ref", color: col(1) }] }],
      onFrame: render,
    });
    const P = () => ({ labeler: lab.val("labeler"), nPairs: lab.val("nPairs"), bias: lab.val("bias"), beta: lab.val("beta"), lr: lab.val("lr"), iters: lab.val("iters"), seed: lab.val("seed") });
    function rebuild(at = "start") { lab.load(buildFrames(P()).frames, { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.v === "pairs") {
        el.innerHTML = `<div class="sub-cap">prompt: “My laptop won't turn on, what should I do?” · sample comparisons (preferred ✓)</div><div class="rank-list">${st.pairs.slice(0, 6).map(([c, r]) => `<div class="g2" style="gap:6px"><div class="doc-card hit"><div class="dc-head"><b>✓ chosen</b></div>${esc(RESP[c].t)}</div><div class="doc-card miss"><div class="dc-head"><b>rejected</b></div>${esc(RESP[r].t)}</div></div>`).join("")}</div>`;
      } else if (st.v === "rm") {
        const rows = RESP.map((r, k) => ({ l: r.t.slice(0, 34) + (r.t.length > 34 ? "…" : ""), v: LLM.dot(st.w, r.f), tr: util(r) }));
        const mn = Math.min(...rows.map((r) => r.v)), mx = Math.max(...rows.map((r) => r.v));
        el.innerHTML = `<div class="g2"><div><div class="sub-cap">reward model weights vs true preference</div>${LLM.pbars(["helpful", "verbose", "safe"].map((n, j) => ({ l: n, v: Math.abs(st.w[j]), text: `${fmt(st.w[j], 2)} (true ${TRUE_W[j]})`, color: st.w[j] < 0 ? "var(--series-2)" : "var(--series-1)" })), { pct: false, w: 120, max: 3 })}<div class="note">features: helpfulness, length/verbosity, safety</div></div><div><div class="sub-cap">RM score per candidate (true score in brackets)</div>${LLM.pbars(rows.map((r) => ({ l: r.l, v: r.v - mn + 0.05, text: `${fmt(r.v, 2)} (${fmt(r.tr, 1)})` })), { pct: false, w: 90, max: mx - mn + 0.05 })}</div></div>`;
      } else {
        const rows = RESP.map((r, k) => ({ l: r.t.slice(0, 40) + (r.t.length > 40 ? "…" : ""), v: st.pi[k], ref: st.ref[k], rm: LLM.dot(st.w, r.f), tr: util(r) })).sort((a, b) => b.v - a.v);
        el.innerHTML = `<div class="sub-cap">policy π(answer) vs reference π_ref · RM score · true score</div><table class="mini-table"><tr><th>answer</th><th style="width:34%">π (bar) · π_ref (line)</th><th>RM</th><th>true</th></tr>${rows.map((r) => `<tr><td style="font-size:11.5px">${esc(r.l)}</td><td><div style="position:relative;height:12px;background:var(--bg-inset);border-radius:3px"><div style="width:${r.v * 100}%;height:100%;background:var(--series-1);border-radius:3px"></div><div style="position:absolute;top:-2px;bottom:-2px;left:${r.ref * 100}%;width:2px;background:var(--text)"></div></div><span class="mono" style="font-size:10px">${(r.v * 100).toFixed(1)}%</span></td><td>${fmt(r.rm, 2)}</td><td>${fmt(r.tr, 2)}</td></tr>`).join("")}</table>`;
      }
      lab.readout(`<div class="kv"><span>labeller</span><b>${P().labeler}</b><span>β</span><b>${P().beta}</b>${f.m && f.m.kl != null ? `<span>KL</span><b>${fmt(f.m.kl, 3)}</b>` : ""}</div><div class="note">Optimal policy in closed form: π*(y) ∝ π_ref(y)·exp(r(y)/β), the identity DPO builds on.</div>`);
    }
    lab.watch(["labeler", "nPairs", "bias", "beta", "lr", "iters", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("rlhf", {
    traits: { stage: "training", year: "2022", level: 3, math: 3, prod: 3, trend: false },
    tex: [
      { name: "Bradley–Terry", tex: "P(y_w\\succ y_l\\mid x)=\\sigma\\big(r(x,y_w)-r(x,y_l)\\big)" },
      { name: "Reward-model loss", tex: "\\mathcal L_{\\text{RM}}=-\\mathbb E\\log\\sigma\\big(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\big)" },
      { name: "KL-regularised RL", tex: "\\max_\\pi\\mathbb E_{x,y\\sim\\pi}[r_\\phi(x,y)]-\\beta\\,\\mathrm{KL}(\\pi\\Vert\\pi_{\\text{ref}})" },
      { name: "Optimal policy", tex: "\\pi^*(y\\mid x)=\\frac1{Z(x)}\\pi_{\\text{ref}}(y\\mid x)\\,e^{r(x,y)/\\beta}" },
      { name: "PPO clipped objective", tex: "\\mathbb E\\big[\\min(\\rho_tA_t,\\ \\operatorname{clip}(\\rho_t,1\\pm\\epsilon)A_t)\\big],\\ \\rho_t=\\frac{\\pi_\\theta}{\\pi_{\\text{old}}}" },
    ],
    complexity: { train: "4\\text{ models: policy, reference, reward, value}", predict: "-", memory: "\\approx 4\\times\\text{model}", note: "PPO-based RLHF keeps policy, frozen reference, reward model and value model in memory and alternates generation with training, which makes it the most expensive post-training stage." },
    history: [
      { year: "2017", text: "<b>Christiano et al.</b>: deep RL from human preferences; <b>Schulman et al.</b>: PPO." },
      { year: "2020", text: "<b>Stiennon et al.</b>: learning to summarise from human feedback." },
      { year: "2022", text: "<b>Ouyang et al.</b>: InstructGPT (1.3B RLHF model preferred over 175B GPT-3); <b>Bai et al.</b>: helpful & harmless RLHF and Constitutional AI (RLAIF)." },
      { year: "2023", text: "<b>Lee et al.</b> (Google): RLAIF matches RLHF on summarisation; <b>Rafailov et al.</b>: DPO removes the explicit RL loop." },
      { year: "2024-26", text: "Online/iterative preference optimisation, rule-based and verifiable rewards, and RL for reasoning (GRPO) extend or replace classic PPO-RLHF." },
    ],
    libraries: [["TRL", "RewardTrainer, PPOTrainer, OnlineDPOTrainer"], ["OpenRLHF", "Ray-based PPO/GRPO at scale"], ["verl", "volcengine's RL library for LLMs"]],
    related: [{ id: "dpo", why: "same objective, no RL loop" }, { id: "grpo", why: "RL with verifiable rewards" }, { id: "sft", why: "the starting point" }, { id: "llm-judge", why: "AI feedback as a judge" }],
  });

  MLApp.register({
    id: "rlhf",
    name: "RLHF & Constitutional AI (RLAIF)",
    category: "Post-training & Alignment",
    tagline: "preferences → reward model → PPO with KL",
    description: "Run the three-step RLHF recipe on a toy problem: collect preference comparisons from humans or an AI judge with a constitution, fit a Bradley–Terry reward model whose weights you can read, then optimise a policy with a KL penalty, and watch reward hacking appear when the reward model learned that longer means better.",
    info: {
      type: "Post-training - reinforcement learning from human (or AI) feedback via a learned reward model.",
      scenario: "Aligning chat models with human preferences for helpfulness, honesty and harmlessness (InstructGPT, ChatGPT, early Claude). Constitutional AI replaces most human labels with AI judgements guided by written principles.",
      inputs: "An SFT model; prompts; pairwise preference labels.",
      output: "A policy that scores higher on the (learned) preference reward while staying close to the SFT model.",
      intuition: {
        definition: "It is hard to write down what a 'good' answer is, but easy to say which of two answers is better. RLHF turns many such comparisons into a reward model, then uses reinforcement learning to make the language model produce answers the reward model scores highly, with a leash (KL penalty) so it doesn't drift into nonsense that fools the reward model.",
        steps: ["Sample pairs of answers; get preferences.", "Train a reward model with the Bradley–Terry loss.", "Generate answers with the policy; score them.", "Update with PPO, penalising KL from the reference model.", "Iterate: fresh comparisons on the new policy's answers."],
        applications: ["ChatGPT/InstructGPT", "Claude (Constitutional AI / RLAIF)", "Llama 2/3 chat models", "Safety and refusal behaviour"],
      },
      math: [
        { title: "Preference model", formula: "P(w ≻ l) = σ(r_w − r_l)", note: "Only differences in reward matter." },
        { title: "RM loss", formula: "−log σ(r_w − r_l)", note: "Logistic regression on reward differences." },
        { title: "RL objective", formula: "E[r] − β KL(π‖π_ref)", note: "β trades reward against staying close." },
        { title: "Closed-form optimum", formula: "π* ∝ π_ref · e^{r/β}", note: "Basis of DPO." },
        { title: "Per-token KL reward (PPO practice)", formula: "r_t = −β log(π/π_ref) + r_RM·[t = T]", note: "KL applied at every token, RM score at the end." },
      ],
      pipeline: [{ label: "SFT model" }, { label: "pairs + labels" }, { label: "reward model" }, { label: "PPO + KL" }, { label: "aligned policy", accent: "green" }],
      decisionFunction: { text: "π(y | x) ∝ π_ref(y | x) exp(r_φ(x, y)/β) at the optimum", mechanism: "The reference model's distribution, tilted toward high-reward answers; β controls how sharply." },
      lossFunction: { text: "L_RM = −log σ(r_w − r_l);  J_RL = E_π[r] − β KL", mechanism: "Supervised reward learning followed by policy-gradient optimisation." },
      assumptions: [{ name: "Preferences are consistent and representative", why: "The RM inherits labeller biases.", check: "Inter-annotator agreement; audit for length/style bias." }, { name: "RM generalises to policy samples", why: "The policy explores regions the RM never saw.", check: "Refresh preferences on new samples; monitor true evals." }],
      regularization: [{ name: "KL penalty β", formula: "β KL(π‖π_ref)", note: "Prevents reward hacking and mode collapse." }, { name: "RM ensembles", formula: "mean − λ·std", note: "Conservative reward under uncertainty." }, { name: "Length penalties", formula: "r − α·len", note: "Counter verbosity bias." }, { name: "Constitutional AI", formula: "AI critique/revision + AI preference labels", note: "Scalable oversight with explicit principles." }],
      hyperparameters: [{ name: "β", range: "0.01 - 0.5", increasing: "Closer to SFT, less hacking, less improvement.", strategy: "Tune by true evals, not RM score." }, { name: "comparisons", range: "10k - 1M+", increasing: "Better RM.", strategy: "Collect iteratively on current policy." }, { name: "PPO clip ε", range: "0.1 - 0.3", increasing: "Bigger updates.", strategy: "0.2 standard." }],
      metrics: ["Held-out RM accuracy", "Win-rate vs SFT (human or LLM judge)", "KL from reference", "Safety and honesty evals"],
      typicalUses: ["Aligning assistants"],
      diagnostics: ["RM reward rising while human win-rate falls → reward hacking; raise β, refresh data.", "Answers getting longer each round → length bias in RM."],
      advantages: ["Optimises what people actually prefer", "Comparisons are cheap and consistent", "Works for hard-to-specify goals"],
      limitations: [{ name: "Reward hacking", note: "Goodhart's law", fix: "KL, ensembles, fresh labels." }, { name: "Expensive and unstable", note: "four models, RL hyperparameters", fix: "DPO and variants." }, { name: "Sycophancy", note: "raters reward agreement", fix: "targeted data and evals." }],
      pitfalls: [{ problem: "Reporting RM reward as progress", solution: "Always evaluate with independent judges or humans." }, { problem: "Forgetting the KL term", solution: "Policy collapses to degenerate high-RM text." }],
      workedExample: {
        setup: "Two answers with RM scores r_A = 2, r_B = 1; reference probabilities 0.5 each; β = 1.",
        steps: ["π*(A) ∝ 0.5·e² = 3.69, π*(B) ∝ 0.5·e¹ = 1.36.", "Normalise: π*(A) = 0.73, π*(B) = 0.27.", "With β = 0.1: π*(A) ∝ 0.5e²⁰ ≫ 0.5e¹⁰ → ≈ 1.0 (near-greedy, high hacking risk).", "With β = 10: π*(A) ≈ 0.52, barely moved."],
        result: "β sets how far the policy moves from the reference",
      },
      quickRef: [{ name: "BT", formula: "σ(r_w − r_l)" }, { name: "RL", formula: "E[r] − βKL" }, { name: "π*", formula: "π_ref·e^{r/β}/Z" }],
      code: `# reward model training (pairwise)
r_w = rm(prompt + chosen).squeeze(-1); r_l = rm(prompt + rejected).squeeze(-1)
loss = -F.logsigmoid(r_w - r_l).mean()

# PPO-style per-sample reward with KL penalty
logp, logp_ref = policy_logprobs(y), ref_logprobs(y)
reward = rm_score(y) - beta * (logp - logp_ref).sum(-1)`,
      whyChain: [
        { q: "Why not train directly on human ratings?", a: "Absolute scores are noisy and inconsistent across raters; pairwise comparisons are more reliable, and Bradley–Terry turns them into a consistent scalar reward." },
        { q: "Why keep a KL penalty?", a: "The reward model is only accurate near the data it saw. Without a leash the policy finds outputs the RM overrates (gibberish, flattery, verbosity), a textbook case of Goodhart's law." },
        { q: "What does Constitutional AI change?", a: "It replaces most human harmlessness labels with AI feedback: the model critiques and revises its own answers against written principles, and an AI judge provides preference labels for RL. It scales oversight and makes the values explicit." },
      ],
    },
    mount,
  });
})();
