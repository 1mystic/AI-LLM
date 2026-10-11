(() => {
  const { ui, col, fmt, esc } = Lab;
  // Reasoning "strategies" a policy can use on a maths problem.
  const STRATS = [
    { id: "guess", name: "answer immediately", p: 0.22, len: 12 },
    { id: "short", name: "short chain of thought", p: 0.5, len: 180 },
    { id: "long", name: "long CoT", p: 0.7, len: 900 },
    { id: "verify", name: "long CoT + self-check (\"wait…\")", p: 0.86, len: 1600 },
  ];
  function buildFrames(P) {
    const R = LLM.rng(P.seed);
    let z = [1.6, 0.9, 0.0, -1.2]; // base model prefers answering fast
    const frames = [];
    const hist = [];
    for (let step = 0; step <= P.steps; step++) {
      const pi = LLM.softmax(z);
      const acc = pi.reduce((s, p, k) => s + p * STRATS[k].p, 0);
      const len = pi.reduce((s, p, k) => s + p * STRATS[k].len, 0);
      // sample a group
      const group = Array.from({ length: P.G }, () => { let u = R.next(), k = 0; for (; k < 3; k++) { u -= pi[k]; if (u <= 0) break; } const correct = R.next() < STRATS[k].p; const fmtOk = R.next() > 0.03; return { k, correct, r: (correct ? 1 : 0) + (P.fmtReward && fmtOk ? 0.1 : 0) - P.lenPen * STRATS[k].len / 1000 }; });
      const mean = group.reduce((s, g) => s + g.r, 0) / P.G;
      const sd = Math.sqrt(group.reduce((s, g) => s + (g.r - mean) ** 2, 0) / P.G) || 1;
      group.forEach((g) => (g.adv = (g.r - mean) / (sd + 1e-6)));
      hist.push({ step, pi, acc, len, group, mean, sd });
      // policy-gradient update with group-relative advantages (no critic)
      const grad = new Array(4).fill(0);
      for (const g of group) for (let k = 0; k < 4; k++) grad[k] += g.adv * ((k === g.k ? 1 : 0) - pi[k]);
      const refPi = LLM.softmax([1.6, 0.9, 0.0, -1.2]);
      z = z.map((v, k) => v + (P.lr * grad[k]) / P.G - P.lr * P.kl * (Math.log(pi[k] / refPi[k])));
    }
    const h0 = hist[0];
    frames.push({ phase: "setup", major: true, title: "Reasoning RL: reward the final answer, not the steps", text: "For maths and code, correctness can be checked automatically (compare to the known answer, run unit tests). These verifiable rewards need no human labels or reward model, so RL can run at huge scale. The policy here can pick among four reasoning styles; the base model prefers answering immediately.", tex: "r(y)=\\mathbb 1[\\text{final answer}(y)=\\text{ground truth}]", st: { h: 0, v: "strat" }, m: { acc: h0.acc, len: h0.len / 1000 } });
    frames.push({ phase: "group", major: true, title: `GRPO: sample a group of G = ${P.G} answers to the same problem`, text: "Group Relative Policy Optimization (DeepSeekMath, 2024; DeepSeek-R1, 2025) samples several answers per prompt and scores each one.", tex: "\\{y_1,\\dots,y_G\\}\\sim\\pi_{\\theta_{\\text{old}}}(\\cdot\\mid x)", st: { h: 0, v: "group", show: "samples" }, m: { acc: h0.acc, len: h0.len / 1000 } });
    frames.push({ phase: "group", title: `Advantage = reward relative to the group: mean ${fmt(h0.mean, 2)}, std ${fmt(h0.sd, 2)}`, text: "Instead of training a value network (critic) like PPO, GRPO uses the group's mean reward as the baseline. Answers better than their siblings get positive advantage; worse ones negative. Groups where all answers are right (or all wrong) give zero signal.", tex: "A_i=\\frac{r_i-\\operatorname{mean}(r_{1:G})}{\\operatorname{std}(r_{1:G})}", st: { h: 0, v: "group", show: "adv" }, m: { acc: h0.acc, len: h0.len / 1000 } });
    frames.push({ phase: "group", title: "Update: raise the probability of above-average answers (clipped, with a KL penalty)", text: "The same clipped importance-ratio objective as PPO, applied to every token of each answer with that answer's advantage, plus a KL term to the reference model.", tex: "\\mathcal J=\\mathbb E\\Big[\\tfrac1G\\sum_i\\min\\big(\\rho_iA_i,\\operatorname{clip}(\\rho_i,1\\pm\\epsilon)A_i\\big)\\Big]-\\beta\\,\\mathrm{KL}(\\pi_\\theta\\Vert\\pi_{\\text{ref}})", st: { h: 0, v: "group", show: "adv" }, m: { acc: h0.acc, len: h0.len / 1000 } });
    const ck = Lab.checkpoints(P.steps, 22);
    ck.forEach((s, i) => { if (s === 0) return; const h = hist[s]; frames.push({ phase: "train", major: i === 1, title: `RL step ${s}: accuracy ${(h.acc * 100).toFixed(0)}%, mean response ${Math.round(h.len)} tokens`, text: h.len > 900 ? "Responses grow longer as the policy discovers that thinking more and re-checking pays off. DeepSeek-R1-Zero showed this from pure RL on a base model, including spontaneous 'wait, let me re-check' behaviour (the 'aha moment')." : "Probability shifts toward strategies that win their groups more often.", tex: "\\pi(\\text{strategy})\\uparrow\\ \\text{if}\\ \\mathbb E[A]>0", st: { h: s, v: "group", show: "adv" }, m: { acc: h.acc, len: h.len / 1000 } }); });
    frames.push({ phase: "ttc", major: true, title: "Test-time compute: more samples or more thinking at inference", text: `With per-sample accuracy p = ${fmt(hist[hist.length - 1].acc, 2)}, pass@k (any of k correct, needs a verifier) and majority voting (self-consistency, no verifier) both rise with k. Reasoning models instead spend tokens within one long chain. Accuracy grows roughly with the log of test-time compute.`, tex: "\\text{pass@}k=1-(1-p)^k,\\quad \\text{maj@}k=\\Pr[\\text{Bin}(k,p)>k/2]", st: { h: hist.length - 1, v: "ttc" }, m: { acc: hist[hist.length - 1].acc, len: hist[hist.length - 1].len / 1000 } });
    return { frames, hist };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "grpo", fps: 1.4, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "GRPO", html: ui.range("G", "group size G", 2, 16, 1, 8) + ui.range("lr", "learning rate", 0.05, 1.5, 0.05, 0.5) + ui.range("kl", "KL coefficient β", 0, 0.2, 0.01, 0.02) + ui.range("steps", "RL steps", 20, 300, 20, 160) },
        { title: "reward", html: ui.check("fmtReward", "+0.1 format reward (answer in a box)", true) + ui.range("lenPen", "length penalty per 1k tokens", 0, 0.5, 0.05, 0) + ui.range("seed", "seed", 1, 20, 1, 1) },
      ],
      phases: { setup: { label: "verifiable reward", color: 0 }, group: { label: "group advantage", color: 4 }, train: { label: "RL training", color: 2 }, ttc: { label: "test-time compute", color: 3 } },
      panels: [{ id: "r1", title: "DeepSeek-R1 recipe (Jan 2025)", html: `<ol class="info-list" style="font-size:12px"><li><b>R1-Zero:</b> GRPO directly on the V3 base model with accuracy + format rewards; reasoning emerges but readability is poor.</li><li><b>Cold start:</b> small SFT set of long, readable chain-of-thought.</li><li><b>Reasoning RL</b> with GRPO (plus a language-consistency reward).</li><li><b>Rejection sampling + SFT</b> on ~800k samples, then a final RL stage for helpfulness/harmlessness.</li><li><b>Distillation</b> of R1 traces into smaller Qwen and Llama models.</li></ol>` }],
      charts: [{ id: "a", title: "accuracy and response length (k tokens)", series: [{ key: "acc", label: "accuracy", color: col(2) }, { key: "len", label: "length (k tok)", color: col(3) }] }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ G: lab.val("G"), lr: lab.val("lr"), kl: lab.val("kl"), steps: lab.val("steps"), fmtReward: lab.val("fmtReward"), lenPen: lab.val("lenPen"), seed: lab.val("seed") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, h = R.hist[st.h], el = lab.R("st");
      const strat = `<div class="sub-cap">policy over reasoning strategies</div>${LLM.pbars(STRATS.map((s, k) => ({ l: s.name, v: h.pi[k], text: `${(h.pi[k] * 100).toFixed(0)}%  · acc ${s.p} · ~${s.len} tok` })), { w: 140, max: 1 })}`;
      if (st.v === "strat") el.innerHTML = strat;
      else if (st.v === "group") {
        el.innerHTML = `<div class="g2"><div>${strat}</div><div><div class="sub-cap">group of ${h.group.length} samples for one problem${st.show === "adv" ? " · advantage" : ""}</div><table class="mini-table"><tr><th>#</th><th>strategy</th><th>correct</th><th>reward</th>${st.show === "adv" ? "<th>advantage</th>" : ""}</tr>${h.group.map((g, i) => `<tr><td>${i + 1}</td><td style="font-size:11px">${STRATS[g.k].name}</td><td>${g.correct ? '<span class="pill good">✓</span>' : '<span class="pill bad">✗</span>'}</td><td>${fmt(g.r, 2)}</td>${st.show === "adv" ? `<td style="color:${g.adv >= 0 ? "var(--series-3)" : "var(--series-2)"}">${g.adv >= 0 ? "+" : ""}${fmt(g.adv, 2)}</td>` : ""}</tr>`).join("")}</table></div></div>`;
      } else {
        const p = h.acc, ks = d3.range(1, 65);
        const pass = ks.map((k) => 1 - (1 - p) ** k);
        const binom = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return r; };
        const maj = ks.map((k) => { let s = 0; for (let j = Math.floor(k / 2) + 1; j <= k; j++) s += binom(k, j) * p ** j * (1 - p) ** (k - j); if (k % 2 === 0) s += 0.5 * binom(k, k / 2) * p ** (k / 2) * (1 - p) ** (k / 2); return s; });
        el.innerHTML = `<div class="sub-cap">accuracy vs number of samples k (log scale) · per-sample p = ${fmt(p, 2)}</div><div data-r="ttc"></div>`;
        const plt = Lab.xy(el.querySelector('[data-r="ttc"]'), { w: 640, h: 260, xd: [0, 6], yd: [0, 1], xLabel: "log₂ k", yLabel: "accuracy" });
        plt.line("pass", ks.map((k, i) => [Math.log2(k), pass[i]]), { color: col(2) });
        plt.line("maj", ks.map((k, i) => [Math.log2(k), maj[i]]), { color: col(4) });
        plt.line("one", [[0, p], [6, p]], { color: "var(--text-faint)", dash: "4 3", width: 1 });
        el.insertAdjacentHTML("beforeend", `<div class="legend-inline"><span><i style="background:${col(2)}"></i>pass@k (oracle verifier)</span><span><i style="background:${col(4)}"></i>majority vote (self-consistency)</span><span><i style="background:var(--text-faint)"></i>single sample</span></div>`);
      }
      lab.readout(`<div class="kv"><span>accuracy</span><b>${(h.acc * 100).toFixed(1)}%</b><span>mean length</span><b>${Math.round(h.len)} tok</b><span>group mean reward</span><b>${fmt(h.mean, 2)}</b><span>critic network</span><b>none</b></div><div class="note">Toy: four discrete strategies stand in for the space of reasoning traces.</div>`);
    }
    lab.watch(["G", "lr", "kl", "steps", "fmtReward", "lenPen", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("grpo", {
    traits: { stage: "training", year: "2024", level: 3, math: 3, prod: 3, trend: true },
    tex: [
      { name: "Group-relative advantage", tex: "\\hat A_{i}=\\frac{r_i-\\operatorname{mean}(\\{r_j\\}_{j=1}^G)}{\\operatorname{std}(\\{r_j\\}_{j=1}^G)}" },
      { name: "GRPO objective", tex: "\\frac1G\\sum_{i}\\frac1{|y_i|}\\sum_t\\min\\big(\\rho_{i,t}\\hat A_i,\\operatorname{clip}(\\rho_{i,t},1\\pm\\epsilon)\\hat A_i\\big)-\\beta\\,\\mathbb D_{\\text{KL}}" },
      { name: "pass@k (unbiased estimator)", tex: "\\text{pass@}k=1-\\binom{n-c}{k}\\Big/\\binom{n}{k}" },
      { name: "Verifiable reward", tex: "r=\\mathbb 1[\\text{answer correct}]+\\lambda\\,\\mathbb 1[\\text{format ok}]" },
    ],
    complexity: { train: "G\\ \\text{rollouts per prompt}", predict: "\\propto\\text{reasoning tokens}", memory: "policy + reference (no critic)", note: "Rollout generation dominates RL cost; long reasoning traces (10k+ tokens) make inference-heavy training the new bottleneck." },
    history: [
      { year: "2022", text: "<b>Wei et al.</b>: chain-of-thought prompting; <b>Wang et al.</b>: self-consistency; <b>Zelikman et al.</b>: STaR (bootstrapping reasoning)." },
      { year: "2023", text: "<b>Lightman et al.</b>: 'Let's Verify Step by Step' (process reward models)." },
      { year: "2024", text: "<b>Shao et al.</b>: DeepSeekMath introduces GRPO; OpenAI o1 shows test-time compute scaling (September)." },
      { year: "2025", text: "<b>DeepSeek-R1</b> (January): open reasoning model trained with GRPO; R1-Zero shows reasoning emerging from pure RL. Variants DAPO, Dr. GRPO, GSPO follow; Qwen3, Claude and others ship hybrid thinking models." },
      { year: "2026", text: "RL with verifiable rewards is a standard stage of frontier post-training, extended to agentic tasks (tool use, coding environments)." },
    ],
    libraries: [["TRL", "GRPOTrainer(model, reward_funcs=[accuracy_reward, format_reward], args=GRPOConfig(num_generations=8))"], ["verl", "PPO/GRPO with vLLM rollouts"], ["OpenRLHF", "REINFORCE++, GRPO"]],
    related: [{ id: "rlhf", why: "PPO with a learned reward" }, { id: "system1-system2", why: "when to think long" }, { id: "prompting", why: "chain-of-thought and self-consistency" }, { id: "benchmarks", why: "pass@k" }],
  });

  MLApp.register({
    id: "grpo",
    name: "Reasoning RL: GRPO & Test-Time Compute",
    category: "Post-training & Alignment",
    tagline: "verifiable rewards, group baselines, longer thinking",
    isNew: true,
    description: "Train a toy reasoning policy with GRPO: sample a group of answers, reward only correct final answers, normalise rewards within the group (no critic), and watch the policy learn to think longer and self-check, like DeepSeek-R1. Then see how pass@k and majority voting turn test-time compute into accuracy.",
    info: {
      type: "Post-training - reinforcement learning with verifiable rewards (RLVR) using a critic-free, group-relative policy-gradient method.",
      scenario: "Training reasoning models (DeepSeek-R1, Qwen3 thinking, o-series-style models) on maths, code and other checkable tasks; increasingly agentic tasks with automatic success checks.",
      inputs: "A model, prompts with checkable answers (or tests), a reward function.",
      output: "A policy that produces longer, more reliable reasoning chains and higher accuracy.",
      intuition: {
        definition: "If you can automatically check an answer, you can let the model try many times and reinforce whatever worked. GRPO compares each attempt only with other attempts at the same problem: better-than-average attempts are made more likely, worse ones less likely. No reward model, no value network.",
        steps: ["Sample G answers per prompt.", "Score each with a verifier (correct? well-formatted?).", "Advantage = (reward − group mean) / group std.", "PPO-style clipped update on every token of each answer.", "KL penalty to the reference; repeat on new prompts."],
        applications: ["Maths and competition programming", "Code with unit tests", "Agentic tasks with success signals", "Teaching models when to think longer"],
      },
      math: [
        { title: "Advantage", formula: "Â_i = (r_i − mean r) / std r", note: "Group baseline replaces the critic." },
        { title: "Objective", formula: "min(ρÂ, clip(ρ, 1±ε)Â) − β KL", note: "Same clipping as PPO." },
        { title: "Zero-signal groups", formula: "all r equal ⇒ Â = 0", note: "Curriculum: keep problems the model sometimes solves." },
        { title: "pass@k", formula: "1 − (1 − p)^k", note: "Needs a verifier at test time." },
        { title: "Majority vote", formula: "P[Bin(k, p) > k/2]", note: "Works when the right answer is the most common one." },
      ],
      pipeline: [{ label: "prompt" }, { label: "G rollouts" }, { label: "verify" }, { label: "group-normalise" }, { label: "clipped PG + KL", accent: "green" }],
      decisionFunction: { text: "π(y | x) ↑ for answers that beat their group", mechanism: "Relative comparison within a prompt removes the need to know how hard the prompt is." },
      lossFunction: { text: "J = E[(1/G) Σ_i min(ρ_i Â_i, clip(ρ_i) Â_i)] − β KL(π‖π_ref)", mechanism: "Policy gradient with a group baseline and trust-region clipping." },
      assumptions: [{ name: "Rewards are verifiable and hard to game", why: "RL exploits any loophole.", check: "Guard against answer-format hacks; test the verifier." }, { name: "Base model sometimes succeeds", why: "No success, no signal.", check: "Filter prompts by pass rate (e.g. 10–90%)." }],
      regularization: [{ name: "DAPO", formula: "clip-higher, dynamic sampling, token-level loss", note: "Fixes entropy collapse and length bias." }, { name: "Dr. GRPO", formula: "remove std and length normalisation", note: "Reduces bias toward long wrong answers." }, { name: "GSPO", formula: "sequence-level importance ratios", note: "Stabilises MoE RL (Qwen3)." }, { name: "Process rewards", formula: "score intermediate steps", note: "Denser signal; harder to build." }],
      hyperparameters: [{ name: "group size G", range: "4 - 64", increasing: "Better baselines, more compute.", strategy: "8–16 common." }, { name: "β (KL)", range: "0 - 0.1", increasing: "Stays near reference.", strategy: "Small or zero in many reasoning recipes." }, { name: "max response length", range: "4k - 64k tokens", increasing: "Room to think, costlier rollouts.", strategy: "Grow over training." }],
      metrics: ["pass@1 on held-out problems", "pass@k / maj@k", "Mean response length", "Policy entropy"],
      typicalUses: ["Reasoning model training"],
      diagnostics: ["Entropy collapsing to zero → exploration dies; raise clip-high or temperature.", "Length exploding without accuracy gains → length penalty or Dr. GRPO normalisation.", "Reward rising but held-out flat → verifier being gamed."],
      advantages: ["No reward model or critic", "Scales with automatic checks", "Produces emergent reasoning behaviours"],
      limitations: [{ name: "Needs verifiable tasks", note: "hard for open-ended writing", fix: "rubric/LLM-judge rewards (with care)." }, { name: "Rollout cost", note: "long generations dominate", fix: "efficient inference engines, async RL." }, { name: "Over-thinking", note: "long answers to easy questions", fix: "adaptive thinking budgets (System 1 vs 2 lab)." }],
      pitfalls: [{ problem: "Reward only on final answer with a lenient parser", solution: "The model learns to output multiple answers; parse strictly." }, { problem: "Training only on too-easy or too-hard problems", solution: "Zero-variance groups give no gradient." }],
      workedExample: {
        setup: "G = 4 answers with rewards (1, 0, 0, 1).",
        steps: ["Mean = 0.5, std = 0.5.", "Advantages: (+1, −1, −1, +1).", "Correct answers' tokens get pushed up, wrong ones down, equally.", "If all four were correct: mean 1, std 0 → no update from this prompt."],
        result: "Â = (+1, −1, −1, +1)",
      },
      quickRef: [{ name: "Â", formula: "(r − mean)/std" }, { name: "pass@k", formula: "1 − (1−p)^k" }, { name: "Critic", formula: "none" }],
      code: `from trl import GRPOTrainer, GRPOConfig
def accuracy(completions, answer, **kw):
    return [1.0 if extract_boxed(c) == a else 0.0 for c, a in zip(completions, answer)]
trainer = GRPOTrainer(model="Qwen/Qwen3-1.7B", reward_funcs=[accuracy],
                      args=GRPOConfig(num_generations=8, max_completion_length=4096, beta=0.0),
                      train_dataset=math_ds)
trainer.train()`,
      whyChain: [
        { q: "Why does GRPO not need a value network?", a: "PPO's critic estimates the expected reward of a state to form an advantage. GRPO estimates the expected reward of the prompt empirically from G samples and uses the group mean as the baseline, saving a whole model's memory and training." },
        { q: "Why do responses get longer during RL?", a: "Longer reasoning with checking raises the chance of a correct final answer, and only correctness is rewarded, so the policy learns to spend more tokens, sometimes too many." },
        { q: "How is test-time compute different from training compute?", a: "It is spent per query at inference (more samples, longer chains, search). Accuracy improves roughly log-linearly with it, so models can trade latency and cost for quality per request." },
      ],
    },
    mount,
  });
})();
