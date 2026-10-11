(() => {
  const { ui, col, fmt, esc } = Lab;
  const VOC = ["mat", "rug", "floor", "sofa", "bed", "roof", "car", "moon"];
  const TEACH = [4.1, 3.3, 2.9, 2.2, 1.9, 0.1, -1.2, -2.5];
  const sig = (z) => 1 / (1 + Math.exp(-z));
  function data(task, n, R) {
    return Array.from({ length: n }, () => { const x = task === "A" ? -0.3 - R.next() * 2.2 : 0.3 + R.next() * 2.2; const y = (R.next() - 0.5) * 4; return { x: [x, y], t: task === "A" ? (y > 0 ? 1 : 0) : (y < 0 ? 1 : 0) }; });
  }
  function mlp(seed) { const R = LLM.rng(seed); const H = 16; return { W1: Array.from({ length: H }, () => [R.randn(), R.randn()]), b1: Array.from({ length: H }, () => R.randn() * 0.3), w2: Array.from({ length: H }, () => R.randn() * 0.3), b2: 0 }; }
  const clone = (M) => JSON.parse(JSON.stringify(M));
  const fwd = (M, x) => { const h = M.W1.map((w, j) => Math.tanh(w[0] * x[0] + w[1] * x[1] + M.b1[j])); return { h, p: sig(h.reduce((s, v, j) => s + v * M.w2[j], M.b2)) }; };
  const accOf = (M, D) => D.reduce((s, d) => s + ((fwd(M, d.x).p > 0.5) === (d.t === 1) ? 1 : 0), 0) / D.length;
  function sgd(M, batch, lr, anchor, lam) {
    const H = M.w2.length;
    const g = { W1: M.W1.map(() => [0, 0]), b1: new Array(H).fill(0), w2: new Array(H).fill(0), b2: 0 };
    for (const d of batch) { const f = fwd(M, d.x); const dz = f.p - d.t; for (let j = 0; j < H; j++) { g.w2[j] += dz * f.h[j]; const dh = dz * M.w2[j] * (1 - f.h[j] ** 2); g.W1[j][0] += dh * d.x[0]; g.W1[j][1] += dh * d.x[1]; g.b1[j] += dh; } g.b2 += dz; }
    const n = batch.length;
    for (let j = 0; j < H; j++) {
      const pen = (a, b) => (anchor ? lam * (a - b) : 0);
      M.w2[j] -= lr * (g.w2[j] / n + pen(M.w2[j], anchor && anchor.w2[j]));
      M.b1[j] -= lr * (g.b1[j] / n + pen(M.b1[j], anchor && anchor.b1[j]));
      for (let k = 0; k < 2; k++) M.W1[j][k] -= lr * (g.W1[j][k] / n + pen(M.W1[j][k], anchor && anchor.W1[j][k]));
    }
    M.b2 -= lr * g.b2 / n;
  }
  function buildFrames(P) {
    const frames = [];
    const pT1 = LLM.softmax(TEACH, 1), pT = LLM.softmax(TEACH, P.T);
    frames.push({ phase: "kd", major: true, title: "Knowledge distillation: train a small student on a big teacher's probabilities", text: "A one-hot label says only “mat”. The teacher's full distribution also says rug and floor are plausible and moon is absurd. These soft targets ('dark knowledge', Hinton et al. 2015) carry far more information per example than hard labels.", tex: "\\mathcal L=\\alpha\\,\\mathrm{CE}(y,\\,p_S)+(1-\\alpha)\\,T^2\\,\\mathrm{KL}\\big(p_T^{(T)}\\,\\Vert\\,p_S^{(T)}\\big)", st: { v: "kd", T: 1, pT: pT1 } });
    frames.push({ phase: "kd", title: `Soften with temperature T = ${P.T}`, text: "Dividing logits by T > 1 flattens both distributions so the small probabilities become visible to the loss; the T² factor keeps gradient scale comparable. LLM distillation today usually means training on teacher-generated text (sequence-level distillation), sometimes with teacher logits (on-policy distillation).", tex: "p^{(T)}_i=\\frac{e^{z_i/T}}{\\sum_je^{z_j/T}}", st: { v: "kd", T: P.T, pT } });
    frames.push({ phase: "kd", title: "LLM-era distillation", text: "DeepSeek distilled R1's reasoning traces into Qwen and Llama students via SFT on 800k samples; Llama 3.2 1B/3B and Gemma used logits from larger models; DeepSeek V4 consolidates domain experts by on-policy distillation. Small models trained this way can beat same-size models trained from scratch.", tex: "\\mathcal L_{\\text{seq-KD}}=-\\sum_t\\log p_S(\\hat y_t\\mid \\hat y_{<t},x),\\ \\hat y\\sim p_T", st: { v: "kd", T: P.T, pT } });
    // forgetting experiment
    const R = LLM.rng(P.seed);
    const A = data("A", 200, R), B = data("B", 200, R), Ate = data("A", 200, R), Bte = data("B", 200, R);
    const M = mlp(P.seed + 3);
    const hist = [];
    const total = P.steps * 2;
    let anchor = null;
    for (let s = 0; s <= total; s++) {
      if (s % Math.max(1, Math.round(total / 50)) === 0 || s === P.steps || s === total) hist.push({ s, M: clone(M), a: accOf(M, Ate), b: accOf(M, Bte), phase: s <= P.steps ? "A" : "B" });
      if (s === total) break;
      if (s === P.steps) anchor = clone(M);
      const onA = s < P.steps;
      let batch = Array.from({ length: 16 }, () => (onA ? A : B)[R.int(200)]);
      if (!onA && P.method === "replay") batch = batch.slice(0, 12).concat(Array.from({ length: 4 }, () => A[R.int(200)]));
      sgd(M, batch, P.lr, !onA && P.method === "l2" ? anchor : null, P.method === "l2" ? 0.05 : 0);
    }
    hist.forEach((h, i) => frames.push({ phase: h.phase === "A" ? "taskA" : "taskB", major: i === 0 || (h.s === P.steps + Math.max(1, Math.round(total / 50))), title: `${h.phase === "A" ? "Train on task A" : "Now train on task B"} (step ${h.s}): accuracy A ${(h.a * 100).toFixed(0)}% · B ${(h.b * 100).toFixed(0)}%`, text: h.phase === "A" ? "Catastrophic forgetting demo: a small network first learns task A (left half of the plane)." : P.method === "none" ? "Fine-tuning only on task B rewrites shared weights, and task A collapses: catastrophic forgetting, the reason fine-tuned LLMs can lose general skills." : P.method === "replay" ? "Replay: mixing 25% task-A data into every batch keeps A alive while learning B. LLM fine-tuning recipes mix in general data for the same reason." : "Anchoring: penalise moving away from the task-A weights (an L2 / EWC-style penalty). Forgetting slows, at some cost to learning B. LoRA achieves a similar effect by constraining the update.", tex: h.phase === "A" ? "\\theta_A=\\arg\\min\\mathcal L_A" : P.method === "l2" ? "\\min\\ \\mathcal L_B+\\tfrac\\lambda2\\lVert\\theta-\\theta_A\\rVert^2" : P.method === "replay" ? "\\min\\ \\mathcal L_B+\\mathcal L_{A,\\text{replay}}" : "\\min\\ \\mathcal L_B", st: { v: "forget", h: i, hist, A: Ate, B: Bte }, m: { accA: h.a, accB: h.b } }));
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "distill", fps: 3, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "distillation", html: ui.range("T", "temperature T", 1, 8, 0.5, 4) },
        { title: "forgetting experiment", html: ui.select("method", "mitigation while training on B", [["none", "none (plain fine-tune)"], ["replay", "replay 25% of task A"], ["l2", "anchor to old weights (L2 / EWC-style)"]], "none") + ui.range("steps", "steps per task", 100, 800, 50, 400) + ui.range("lr", "learning rate", 0.05, 1, 0.05, 0.3) + ui.range("seed", "seed", 1, 20, 1, 2) },
      ],
      phases: { kd: { label: "distillation", color: 4 }, taskA: { label: "task A", color: 0 }, taskB: { label: "task B", color: 1 } },
      charts: [{ id: "acc", title: "test accuracy on each task", series: [{ key: "accA", label: "task A", color: col(0) }, { key: "accB", label: "task B", color: col(1) }] }],
      onFrame: render,
    });
    const P = () => ({ T: lab.val("T"), method: lab.val("method"), steps: lab.val("steps"), lr: lab.val("lr"), seed: lab.val("seed") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.v === "kd") {
        const hard = VOC.map((_, i) => (i === 0 ? 1 : 0));
        el.innerHTML = `<div class="sub-cap">context: “the cat sat on the …”</div><div class="g3"><div><div class="sub-cap">hard label</div>${LLM.pbars(VOC.map((v, i) => ({ l: v, v: hard[i], on: i === 0 })), { w: 90, max: 1 })}</div><div><div class="sub-cap">teacher, T = 1</div>${LLM.pbars(VOC.map((v, i) => ({ l: v, v: LLM.softmax(TEACH, 1)[i] })), { w: 90, max: 1 })}</div><div><div class="sub-cap">teacher, T = ${st.T}</div>${LLM.pbars(VOC.map((v, i) => ({ l: v, v: st.pT[i] })), { w: 90, max: 1 })}</div></div><div class="note" style="margin-top:8px">Entropy: hard 0 · T=1 ${fmt(LLM.entropy(LLM.softmax(TEACH, 1)), 2)} · T=${st.T} ${fmt(LLM.entropy(st.pT), 2)} nats. Higher entropy = more information about how wrong answers relate.</div>`;
      } else {
        const h = st.hist[st.h];
        el.innerHTML = `<div class="g2" style="grid-template-columns:minmax(0,1.2fr) minmax(0,1fr)"><div><div class="sub-cap">decision surface (left half = task A, right half = task B)</div><svg data-r="pl" class="lab-svg" style="max-height:290px"></svg></div><div><div class="box"><h5>task A</h5><div class="big-num">${(h.a * 100).toFixed(0)}%</div><div class="dimtxt">label = upper half</div></div><div class="box" style="margin-top:8px"><h5>task B</h5><div class="big-num">${(h.b * 100).toFixed(0)}%</div><div class="dimtxt">label = lower half</div></div><div class="note">Currently training on task ${h.phase}.</div></div></div>`;
        const pl = Lab.plane(el.querySelector('[data-r="pl"]'), { w: 400, h: 290, xd: [-2.8, 2.8], yd: [-2.2, 2.2], pad: 18 });
        Lab.field(pl.layers.bg, pl, (x, y) => fwd(h.M, [x, y]).p, (p) => Lab.probColor(p, 0.7), { res: 50 });
        pl.layers.mid.append("line").attr("x1", pl.x(0)).attr("x2", pl.x(0)).attr("y1", pl.y(2.2)).attr("y2", pl.y(-2.2)).attr("stroke", "var(--text-faint)").attr("stroke-dasharray", "4 3");
        const pts = st.A.slice(0, 60).concat(st.B.slice(0, 60));
        pl.layers.pts.selectAll("circle").data(pts).enter().append("circle").attr("cx", (d) => pl.x(d.x[0])).attr("cy", (d) => pl.y(d.x[1])).attr("r", 2.8).attr("fill", (d) => col(d.t)).attr("stroke", "var(--bg)").attr("stroke-width", 0.8);
      }
      lab.readout(`<div class="kv"><span>temperature</span><b>${P().T}</b><span>mitigation</span><b>${P().method}</b></div>`);
    }
    lab.watch(["T", "method", "steps", "lr", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("distillation", {
    traits: { stage: "training", year: "2015", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Distillation loss", tex: "\\alpha\\,\\mathrm{CE}(y,p_S)+(1-\\alpha)T^2\\,\\mathrm{KL}(p_T^{(T)}\\Vert p_S^{(T)})" },
      { name: "Sequence-level KD", tex: "\\min_\\theta-\\mathbb E_{\\hat y\\sim p_T}\\log p_\\theta(\\hat y\\mid x)" },
      { name: "EWC penalty", tex: "\\frac\\lambda2\\sum_iF_i(\\theta_i-\\theta^*_{A,i})^2" },
    ],
    complexity: { train: "teacher inference + student training", predict: "student cost only", memory: "teacher logits can be cached", note: "The teacher's cost is paid once (generating data or logits); the student is what you serve." },
    history: [
      { year: "1989", text: "<b>McCloskey & Cohen</b>: catastrophic interference in connectionist networks." },
      { year: "2006", text: "<b>Buciluă, Caruana & Niculescu-Mizil</b>: model compression." },
      { year: "2015", text: "<b>Hinton, Vinyals & Dean</b>: 'Distilling the Knowledge in a Neural Network'." },
      { year: "2016-17", text: "<b>Kim & Rush</b>: sequence-level KD; <b>Kirkpatrick et al.</b>: elastic weight consolidation." },
      { year: "2019", text: "<b>DistilBERT</b>: 40% smaller, ~97% of BERT's performance." },
      { year: "2024-26", text: "Distillation from frontier models drives small models (Llama 3.2, Gemma 2/3, DeepSeek-R1-Distill, Qwen3 small models, Qwen3.8-27B from the 2.4T model)." },
    ],
    libraries: [["TRL", "GKDTrainer (generalised knowledge distillation, on-policy)"], ["Hugging Face", "generate synthetic SFT data with a teacher, then SFTTrainer"], ["torch", "F.kl_div(F.log_softmax(s/T), F.softmax(t/T), reduction='batchmean') * T*T"]],
    related: [{ id: "softmax-ce", why: "temperature and KL" }, { id: "sft", why: "sequence-level distillation is SFT" }, { id: "lora", why: "less forgetting" }, { id: "grpo", why: "distilling reasoning models" }],
  });

  MLApp.register({
    id: "distillation",
    name: "Distillation & Catastrophic Forgetting",
    category: "Fine-tuning",
    tagline: "soft targets in, old skills out (unless you replay)",
    description: "See why a teacher's softened probabilities teach a student more than hard labels, and how LLM-era distillation works. Then train a small network on task A and fine-tune it on task B, watch task A collapse (catastrophic forgetting), and fix it with replay or an anchoring penalty.",
    info: {
      type: "Training techniques - transferring capability from a large model to a small one, and the failure mode of sequential fine-tuning.",
      scenario: "Building small, cheap models from frontier ones; fine-tuning without destroying general skills.",
      inputs: "A teacher model and student; data for old and new tasks.",
      output: "A compact student; a fine-tuned model that keeps prior abilities.",
      intuition: {
        definition: "A teacher's output distribution encodes how it relates answers to each other; matching it gives the student a richer signal than labels. Separately, gradient descent on a new task happily overwrites weights that old tasks relied on, so fine-tuning needs mixing, anchoring or constrained updates to avoid forgetting.",
        steps: ["Distil: generate teacher outputs (text or logits).", "Train the student to match them (KL or SFT).", "Fine-tune carefully: mix in replay data.", "Or anchor weights (L2/EWC) or use LoRA.", "Evaluate both new and old skills."],
        applications: ["Small on-device models", "Reasoning distillation (R1 → Qwen/Llama)", "Domain fine-tuning without regressions", "Continual learning"],
      },
      math: [
        { title: "Soft targets", formula: "p_T^{(T)} = softmax(z_T / T)", note: "T = 2–5 common in classic KD." },
        { title: "Gradient scale", formula: "multiply KL by T²", note: "Softened gradients shrink by 1/T²." },
        { title: "Replay", formula: "batch = (1 − ρ) new + ρ old", note: "ρ ≈ 5–25%." },
        { title: "EWC", formula: "λ Σ F_i (θ_i − θ*_i)²", note: "F = Fisher information (importance)." },
      ],
      pipeline: [{ label: "teacher" }, { label: "soft targets / samples" }, { label: "student training" }, { label: "eval old + new", accent: "green" }],
      assumptions: [{ name: "Teacher outputs are good", why: "Students inherit mistakes.", check: "Filter teacher samples (rejection sampling)." }, { name: "Old data available for replay", why: "Otherwise use generated or general data.", check: "Self-replay with model-generated samples." }],
      regularization: [{ name: "On-policy distillation", formula: "student samples, teacher scores per token", note: "Fixes exposure bias (GKD)." }, { name: "LoRA fine-tuning", formula: "constrained update", note: "Forgets less." }, { name: "Model merging", formula: "average task-tuned weights", note: "Combine skills without joint training." }],
      hyperparameters: [{ name: "temperature T", range: "1 - 8", increasing: "Softer targets.", strategy: "2–5." }, { name: "α (hard vs soft)", range: "0 - 1", increasing: "More label weight.", strategy: "0.1–0.5." }, { name: "replay ratio", range: "0 - 0.5", increasing: "Less forgetting, slower new learning.", strategy: "Start at 10–25%." }],
      metrics: ["Student vs teacher quality", "Old-task retention", "New-task accuracy"],
      typicalUses: ["Model compression", "Safe fine-tuning"],
      diagnostics: ["General benchmarks drop after fine-tune → forgetting; add replay or use LoRA.", "Student copies teacher's verbosity → filter or shorten teacher outputs."],
      advantages: ["Small models with big-model behaviour", "Cheap inference", "Replay is simple and effective"],
      limitations: [{ name: "Teacher ceiling", note: "students rarely exceed teachers", fix: "RL after distillation." }, { name: "Licence/terms", note: "some providers forbid training on outputs", fix: "check model licences." }],
      pitfalls: [{ problem: "Forgetting the T² factor", solution: "Soft-loss gradients become negligible at high T." }, { problem: "Evaluating only the new task", solution: "Always keep an old-capability regression suite." }],
      workedExample: {
        setup: "Teacher logits (4, 3, 0); T = 1 vs T = 4.",
        steps: ["T = 1: p ≈ (0.72, 0.26, 0.01).", "T = 4: logits/4 = (1, 0.75, 0) → p ≈ (0.47, 0.36, 0.17).", "At T = 4 the third option's 0.17 is visible to the loss, teaching that it is plausible but unlikely.", "Student matching both temperatures learns the teacher's ranking, not just its argmax."],
        result: "T = 4 exposes 'dark knowledge'",
      },
      quickRef: [{ name: "KD loss", formula: "αCE + (1−α)T²KL" }, { name: "Replay", formula: "mix old data" }, { name: "EWC", formula: "λΣF(θ−θ*)²" }],
      code: `T, alpha = 4.0, 0.3
loss_soft = F.kl_div(F.log_softmax(student_logits / T, -1),
                     F.softmax(teacher_logits / T, -1), reduction="batchmean") * T * T
loss_hard = F.cross_entropy(student_logits, labels)
loss = alpha * loss_hard + (1 - alpha) * loss_soft`,
      whyChain: [
        { q: "Why do soft targets help?", a: "They provide graded similarity information among wrong answers (rug is closer to mat than moon), a much richer gradient per example, which regularises the student and speeds learning." },
        { q: "Why does fine-tuning cause forgetting?", a: "Nothing in the new-task loss asks the model to preserve old behaviour, and shared weights get repurposed. Replay, penalties or restricted updates add that constraint." },
      ],
    },
    mount,
  });
})();
