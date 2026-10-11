(() => {
  const { ui, col, fmt, esc } = Lab;
  const VOCAB = ["mat", "rug", "floor", "sofa", "roof", "moon", "idea", "banana"];
  const LOGITS0 = [2.6, 1.9, 1.5, 1.1, 0.2, -0.6, -1.4, -2.2];

  function buildFrames(P) {
    const { temp, target, lr, steps, smooth } = P;
    const V = VOCAB.length;
    let z = LOGITS0.slice();
    const frames = [];
    const calc = (zz) => {
      const m = Math.max(...zz);
      const sh = zz.map((v) => (v - m) / temp);
      const ex = sh.map(Math.exp);
      const Z = ex.reduce((a, b) => a + b, 0);
      const p = ex.map((v) => v / Z);
      const q = VOCAB.map((_, i) => (i === target ? 1 - smooth : 0) + smooth / V);
      const loss = -q.reduce((s, qi, i) => s + qi * Math.log(Math.max(p[i], 1e-12)), 0);
      const grad = p.map((pi, i) => (pi - q[i]) / temp);
      return { z: zz.slice(), m, sh, ex, Z, p, q, loss, grad };
    };
    const c0 = calc(z);
    const tgt = VOCAB[target];
    frames.push({ phase: "logits", major: true, title: "The model's last layer outputs one logit per vocabulary entry", text: "Context: <i>“the cat sat on the …”</i>. Logits are unnormalised scores: any real number, higher means more likely. A real LM has ~50k–250k of them per position.", tex: "z=W_{U}\\,h_T\\in\\mathbb R^{|V|}", st: { c: c0, show: 1 }, m: { loss: c0.loss, pt: c0.p[target] } });
    frames.push({ phase: "softmax", arch: [], title: "Subtract the max for numerical stability", text: `Softmax is unchanged by adding a constant to every logit, so we subtract max z = ${fmt(c0.m, 2)}. Now the largest exponent is e⁰ = 1 and nothing overflows.`, tex: "\\operatorname{softmax}(z)=\\operatorname{softmax}(z-\\max_j z_j)", st: { c: c0, show: 2 }, m: { loss: c0.loss, pt: c0.p[target] } });
    frames.push({ phase: "softmax", title: `Exponentiate (divided by temperature T = ${temp})`, text: "Exponentiation makes every score positive and exaggerates gaps: a logit 1 higher becomes e ≈ 2.7× more likely. Temperature rescales the gaps before exponentiating.", tex: "e_i=\\exp\\!\\big((z_i-\\max z)/T\\big)", st: { c: c0, show: 3 }, m: { loss: c0.loss, pt: c0.p[target] } });
    frames.push({ phase: "softmax", major: true, title: `Normalise: divide by the sum Z = ${fmt(c0.Z, 3)}`, text: `Now the scores are a probability distribution that sums to 1. The model puts ${(c0.p[0] * 100).toFixed(1)}% on “${VOCAB[0]}”. Entropy ${fmt(LLM.entropy(c0.p), 2)} nats measures how spread out it is.`, tex: "p_i=\\frac{e_i}{\\sum_j e_j}", st: { c: c0, show: 4 }, m: { loss: c0.loss, pt: c0.p[target] } });
    frames.push({ phase: "loss", major: true, title: `Cross-entropy against the true next token “${tgt}”: L = ${fmt(c0.loss, 3)}`, text: smooth > 0 ? `With label smoothing ε = ${smooth}, the target is ${((1 - smooth + smooth / V) * 100).toFixed(1)}% on “${esc(tgt)}” and ${((smooth / V) * 100).toFixed(1)}% on every other token.` : `Cross-entropy with a one-hot target is just −log p(target) = −log ${fmt(c0.p[target], 3)}. Average it over tokens and exponentiate and you get perplexity.`, tex: "\\mathcal L=-\\sum_i q_i\\log p_i\\;\\overset{\\text{one-hot}}{=}\\;-\\log p_{y}", st: { c: c0, show: 5 }, m: { loss: c0.loss, pt: c0.p[target] } });
    frames.push({ phase: "grad", major: true, title: "The gradient with respect to the logits is p − q", text: "Raise the target logit, lower every other logit in proportion to the probability it stole. Tokens the model already ignores barely move. This is the signal that trains an entire LLM.", tex: "\\frac{\\partial\\mathcal L}{\\partial z_i}=\\frac{1}{T}\\,(p_i-q_i)", st: { c: c0, show: 6 }, m: { loss: c0.loss, pt: c0.p[target] } });
    for (let s = 1; s <= steps; s++) {
      const c = calc(z);
      z = z.map((v, i) => v - lr * c.grad[i]);
      const c2 = calc(z);
      if (s <= 3 || s % Math.max(1, Math.round(steps / 14)) === 0 || s === steps)
        frames.push({ phase: "train", major: s === 1, title: `Gradient step ${s}: p(“${tgt}”) = ${(c2.p[target] * 100).toFixed(1)}%`, text: s === 1 ? `Update the logits directly with learning rate ${lr} (in a real model the gradient flows on into the weights). The loss falls as probability mass moves to “${esc(tgt)}”.` : smooth > 0 ? "Label smoothing stops the loss reaching zero: the optimum keeps some mass on every token, which discourages over-confident logits." : "With a one-hot target the loss only approaches 0 as the target logit races ahead of the rest: cross-entropy never stops pushing.", tex: "z\\leftarrow z-\\eta\\,(p-q)/T", st: { c: c2, show: 6, train: true }, m: { loss: c2.loss, pt: c2.p[target] } });
    }
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "softmax", fps: 2.5, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 330" role="img" aria-label="logits, exponentials and probabilities"></svg>`,
      legend: ui.legend([["var(--series-1)", "logit / probability"], ["var(--series-3)", "target token"], ["var(--series-2)", "gradient p − q"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "softmax", html: ui.range("temp", "temperature T", 0.2, 3, 0.1, 1) + ui.select("target", "true next token", VOCAB.map((v, i) => [i, v]), 1) },
        { title: "training", html: ui.range("lr", "learning rate η", 0.2, 3, 0.1, 1) + ui.range("steps", "gradient steps", 5, 60, 5, 30) + ui.range("smooth", "label smoothing ε", 0, 0.3, 0.05, 0) },
      ],
      phases: { logits: { label: "logits", color: 0 }, softmax: { label: "softmax", color: 0 }, loss: { label: "loss", color: 1 }, grad: { label: "gradient", color: 1 }, train: { label: "training", color: 2 } },
      panels: [{ id: "temp", title: "temperature sweep", sub: "p(token) as T varies · cursor = current T", html: `<div data-r="tsweep"></div>` }],
      charts: [{ id: "loss", title: "loss and p(target)", series: [{ key: "loss", label: "cross-entropy", color: col(1) }, { key: "pt", label: "p(target)", color: col(2) }] }],
      onFrame: render,
    });
    const P = () => ({ temp: lab.val("temp"), target: +lab.val("target"), lr: lab.val("lr"), steps: lab.val("steps"), smooth: lab.val("smooth") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); sweep(); }
    let sweepPlot = null;
    function sweep() {
      const el = lab.R("tsweep"); el.innerHTML = "";
      const Ts = d3.range(0.1, 3.01, 0.05);
      sweepPlot = Lab.xy(el, { w: 360, h: 170, xd: [0.1, 3], yd: [0, 1], xLabel: "temperature T", yLabel: "probability" });
      VOCAB.slice(0, 5).forEach((v, i) => sweepPlot.line("t" + i, Ts.map((T) => [T, LLM.softmax(LOGITS0, T)[i]]), { color: col(i === +lab.val("target") ? 2 : [0, 3, 4, 5, 6][i] ?? 0), width: i === +lab.val("target") ? 2.4 : 1.4 }));
      sweepPlot.vline(lab.val("temp"));
      el.insertAdjacentHTML("beforeend", `<div class="lab-card-note">${VOCAB.slice(0, 5).map((v, i) => `<span class="legend-item"><span class="swatch" style="background:${col(i === +lab.val("target") ? 2 : [0, 3, 4, 5, 6][i])}"></span>${v}</span>`).join(" ")} · T → 0 is greedy (argmax), T → ∞ is uniform.</div>`);
    }
    function render(f) {
      const c = f.st.c, show = f.st.show, tgt = +lab.val("target");
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      const V = VOCAB.length, top = 46, rowH = 33;
      const cols = [
        { x: 92, w: 150, title: "logits z", vals: c.z, lo: -3, hi: 6, on: show >= 1, signed: true },
        { x: 300, w: 120, title: show >= 3 ? `exp((z − max)/T)` : "z − max", vals: show >= 3 ? c.ex : c.sh, lo: show >= 3 ? 0 : -6, hi: show >= 3 ? 1 : 0, on: show >= 2, signed: show < 3 },
        { x: 470, w: 120, title: "p = e / Σe", vals: c.p, lo: 0, hi: 1, on: show >= 4 },
        { x: 640, w: 70, title: "∂L/∂z", vals: c.grad, lo: -1, hi: 1, on: show >= 6, signed: true, grad: true },
      ];
      VOCAB.forEach((v, i) => {
        const y = top + i * rowH;
        svg.append("text").attr("x", 82).attr("y", y + 15).attr("text-anchor", "end").attr("class", i === tgt && show >= 5 ? "lbl-strong" : "lbl").text(v);
        if (i === tgt && show >= 5) svg.append("rect").attr("x", 4).attr("y", y + 1).attr("width", 712).attr("height", rowH - 4).attr("rx", 5).attr("fill", "var(--series-3)").attr("opacity", 0.08);
      });
      for (const cc of cols) {
        svg.append("text").attr("x", cc.x + (cc.signed ? cc.w / 2 : 0)).attr("y", 28).attr("text-anchor", cc.signed ? "middle" : "start").attr("class", "lbl").attr("opacity", cc.on ? 1 : 0.35).text(cc.title);
        if (!cc.on) continue;
        const sc = d3.scaleLinear().domain([cc.lo, cc.hi]).range([0, cc.w]).clamp(true);
        const zero = cc.signed ? sc(0) : 0;
        if (cc.signed) svg.append("line").attr("x1", cc.x + zero).attr("x2", cc.x + zero).attr("y1", top - 4).attr("y2", top + V * rowH - 6).attr("stroke", "var(--border)");
        cc.vals.forEach((v, i) => {
          const y = top + i * rowH + 5, x0 = cc.x + Math.min(zero, sc(v)), w = Math.abs(sc(v) - zero);
          svg.append("rect").attr("x", x0).attr("y", y).attr("width", Math.max(0.5, w)).attr("height", rowH - 14).attr("rx", 2)
            .attr("fill", cc.grad ? "var(--series-2)" : i === tgt && show >= 5 ? "var(--series-3)" : "var(--series-1)").attr("opacity", 0.85);
          svg.append("text").attr("x", cc.signed && v < 0 ? cc.x + zero + 4 : x0 + w + 4).attr("y", y + 12).attr("text-anchor", "start").attr("class", "lbl").style("font-size", "9.5px").text(cc.title.startsWith("p") ? (v * 100).toFixed(1) + "%" : fmt(v, 2));
        });
      }
      if (show >= 5) svg.append("text").attr("x", 360).attr("y", 322).attr("text-anchor", "middle").attr("class", "lbl-strong").text(`L = −log p(“${VOCAB[tgt]}”) = ${fmt(c.loss, 3)}   ·   perplexity e^L = ${fmt(Math.exp(c.loss), 2)}`);
      if (sweepPlot) sweepPlot.vline(lab.val("temp"));
      lab.readout(`<div class="kv"><span>sum of p</span><b>${fmt(c.p.reduce((a, b) => a + b, 0), 3)}</b><span>entropy H(p)</span><b>${fmt(LLM.entropy(c.p), 3)} nats</b><span>p(target)</span><b>${(c.p[tgt] * 100).toFixed(1)}%</b><span>loss</span><b>${fmt(c.loss, 3)}</b><span>max entropy ln |V|</span><b>${fmt(Math.log(VOCAB.length), 3)}</b></div>`);
    }
    lab.watch(["temp", "target", "lr", "steps", "smooth"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("softmax-ce", {
    traits: { stage: "foundations", year: "1959", level: 1, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Softmax with temperature", tex: "p_i=\\frac{\\exp(z_i/T)}{\\sum_{j}\\exp(z_j/T)}" },
      { name: "Cross-entropy", tex: "H(q,p)=-\\sum_i q_i\\log p_i" },
      { name: "Gradient", tex: "\\nabla_z\\mathcal L=\\tfrac1T(p-q)" },
      { name: "Perplexity", tex: "\\mathrm{PPL}=\\exp\\!\\Big(-\\tfrac1N\\sum_{t=1}^N\\log p(x_t\\mid x_{<t})\\Big)" },
      { name: "Log-sum-exp trick", tex: "\\log\\sum_j e^{z_j}=m+\\log\\sum_j e^{z_j-m},\\ m=\\max_j z_j" },
    ],
    complexity: { train: "O(|V|\\,d)\\text{ per token}", predict: "O(|V|\\,d)", memory: "O(|V|)\\text{ logits per token}", note: "The unembedding matmul and softmax over a 100k-plus vocabulary is a large share of a small model's compute; fused cross-entropy kernels avoid materialising the full B×T×|V| probability tensor." },
    history: [
      { year: "1868", text: "<b>Boltzmann</b>: the distribution e^{−E/kT}/Z, the physics ancestor of softmax with temperature." },
      { year: "1948", text: "<b>Shannon</b> defines entropy and cross-entropy; he also estimates the entropy of English by next-letter prediction." },
      { year: "1989", text: "<b>Bridle</b> names the 'softmax' and uses it as a neural network output layer." },
      { year: "2015", text: "<b>Hinton, Vinyals & Dean</b> use temperature-softened softmax for knowledge distillation." },
      { year: "2016", text: "<b>Szegedy et al.</b> introduce label smoothing (Inception-v3); later used in the original transformer." },
    ],
    libraries: [["PyTorch", "F.cross_entropy(logits.view(-1, V), targets.view(-1))", "takes raw logits; fuses log-softmax + NLL"], ["PyTorch", "F.cross_entropy(..., label_smoothing=0.1)"], ["Liger / Apple CCE", "fused linear + cross-entropy kernels", "skip materialising full logits for huge vocabularies"]],
    related: [{ id: "mlp-backprop", why: "same ŷ − y gradient" }, { id: "decoding", why: "temperature at inference" }, { id: "ngram", why: "perplexity in practice" }, { id: "distillation", why: "soft targets" }],
  });

  MLApp.register({
    id: "softmax-ce",
    name: "Softmax & Cross-Entropy",
    category: "Foundations",
    tagline: "logits → probabilities → loss → p − q",
    description: "Every language model ends the same way: a vector of logits over the vocabulary, a softmax, and a cross-entropy loss against the true next token. Step through each operation, change the temperature, and watch gradient steps move probability onto the target.",
    info: {
      type: "Foundation - output layer and training objective of every language model (and classifier).",
      scenario: "The final step of each forward pass in an LLM (next-token distribution), knowledge distillation (soft targets), sampling temperature at inference, and contrastive losses like CLIP's InfoNCE.",
      inputs: "A logit vector z ∈ ℝ^{|V|} from the unembedding layer; the index (or distribution) of the target token.",
      output: "Probabilities p that sum to 1, a scalar loss −log p(target), and the gradient p − q.",
      intuition: {
        definition: "Softmax turns arbitrary scores into probabilities by exponentiating and normalising. Cross-entropy measures how surprised the model is by the true token: −log of the probability it assigned. Its gradient with respect to the logits is beautifully simple: predicted minus true.",
        steps: ["Subtract the max logit (stability).", "Exponentiate (optionally after dividing by temperature).", "Normalise by the sum.", "Loss = −log p(target).", "Gradient = p − one-hot(target)."],
        applications: ["Next-token prediction in every GPT-style model", "Masked-token prediction in BERT", "Temperature sampling at inference", "InfoNCE in CLIP and embedding models", "Attention weights (softmax over keys)"],
      },
      math: [
        { title: "Softmax", formula: "pᵢ = exp(zᵢ/T) / Σⱼ exp(zⱼ/T)", note: "Shift-invariant: adding c to all logits changes nothing." },
        { title: "Temperature", formula: "T → 0: argmax,   T → ∞: uniform", note: "Training uses T = 1; sampling and distillation change it." },
        { title: "Cross-entropy", formula: "L = −Σ qᵢ log pᵢ = −log p_y (one-hot)", note: "Equivalently the negative log-likelihood of the data." },
        { title: "Gradient", formula: "∂L/∂zᵢ = pᵢ − qᵢ", note: "Bounded in [−1, 1]: well-behaved even for terrible predictions." },
        { title: "Perplexity", formula: "PPL = exp(mean token loss)", note: "\"The model is as confused as if choosing uniformly among PPL tokens.\"" },
        { title: "Label smoothing", formula: "q = (1 − ε)·onehot + ε/|V|", note: "Caps confidence; the loss floor becomes the entropy of q." },
      ],
      pipeline: [{ label: "logits z" }, { label: "− max" }, { label: "exp(·/T)" }, { label: "÷ Σ" }, { label: "−log p_y", accent: "red" }, { label: "p − q", accent: "green" }],
      decisionFunction: { text: "p = softmax(W_U h_T / T)", mechanism: "The final hidden state is compared (dot product) with each token's unembedding vector; softmax converts the similarities into a distribution over the next token." },
      lossFunction: { text: "L = −(1/N) Σₜ log p(xₜ | x_{<t})", mechanism: "Pre-training minimises the average next-token cross-entropy over trillions of tokens; this is maximum likelihood estimation of the data distribution." },
      assumptions: [{ name: "Classes are mutually exclusive", why: "Softmax forces probabilities to compete.", check: "For multi-label problems use independent sigmoids instead." }, { name: "Target is a valid token id", why: "Padding tokens must be excluded.", check: "Use ignore_index=-100 for masked positions." }],
      regularization: [{ name: "Label smoothing", formula: "q = (1−ε)y + ε/|V|", note: "Better calibration, slightly worse perplexity; common in translation." }, { name: "z-loss", formula: "λ (log Z)²", note: "PaLM's auxiliary loss keeps the log-partition near 0, stabilising large-scale training." }, { name: "Logit soft-capping", formula: "c · tanh(z / c)", note: "Gemma 2 caps logits to avoid extreme values." }],
      hyperparameters: [{ name: "temperature T", range: "0 - 2", increasing: "Flatter distribution, more diverse samples.", strategy: "1 for training; 0–1 for factual answers, ~1 for creative." }, { name: "label smoothing ε", range: "0 - 0.2", increasing: "Less over-confidence.", strategy: "0 for LM pre-training; 0.1 in the 2017 transformer." }, { name: "vocabulary size |V|", range: "32k - 256k", increasing: "Shorter sequences, bigger output layer.", strategy: "See Tokenisation." }],
      metrics: ["Cross-entropy (nats or bits per token)", "Perplexity", "Bits per byte (tokenizer-independent)", "Calibration (expected calibration error)"],
      typicalUses: ["LM training objective", "Classification heads", "Sampling"],
      diagnostics: ["Initial loss should be ≈ ln |V| (uniform guess); if far higher, the initialisation is broken.", "Loss going to NaN → you exponentiated without subtracting the max, or took log(0).", "Compare perplexities only between models with the same tokenizer; otherwise use bits per byte."],
      advantages: ["Smooth, convex in the logits", "Gradient p − q is simple and bounded", "Probabilistic interpretation (maximum likelihood)"],
      limitations: [{ name: "Over-confidence", note: "pushes logits apart forever on separable data", fix: "label smoothing, temperature scaling post-hoc." }, { name: "Cost for huge vocabularies", note: "O(|V|) per token", fix: "fused kernels; sampled softmax for retrieval." }],
      pitfalls: [{ problem: "Applying softmax before F.cross_entropy", solution: "PyTorch's cross_entropy expects raw logits; a double softmax silently trains badly." }, { problem: "Comparing perplexity across tokenizers", solution: "Normalise by bytes or words instead of tokens." }, { problem: "Temperature 0 division", solution: "Implement T = 0 as argmax rather than dividing by zero." }],
      workedExample: {
        setup: "Logits z = (2, 1, 0) for tokens (A, B, C); target = B; T = 1.",
        steps: ["Subtract max: (0, −1, −2).", "Exponentiate: (1, 0.368, 0.135); sum = 1.503.", "p = (0.665, 0.245, 0.090).", "Loss = −log 0.245 = 1.41 nats (perplexity 4.1).", "Gradient p − q = (0.665, −0.755, 0.090): push A down, B up, C slightly down."],
        result: "L = 1.41, ∇z = (0.665, −0.755, 0.090)",
      },
      quickRef: [{ name: "softmax", formula: "eᶻⁱ/Σeᶻʲ" }, { name: "loss", formula: "−log p_y" }, { name: "grad", formula: "p − q" }, { name: "uniform loss", formula: "ln |V|" }],
      code: `import torch, torch.nn.functional as F
logits = model(input_ids).logits            # (B, T, V)
loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                       input_ids[:, 1:].reshape(-1))   # shift by one: predict next token
ppl = loss.exp()`,
      whyChain: [
        { q: "Why exponentiate instead of just normalising the logits?", a: "Logits can be negative, and exponentiation gives a smooth, always-positive map whose log is linear in the logits, which makes the log-likelihood and its gradient simple." },
        { q: "Why is the gradient p − q?", a: "d/dz of −log softmax(z)_y is softmax(z) − onehot(y): the log cancels the exp. Intuitively you push up the right answer and push down each wrong one by exactly the probability it took." },
        { q: "Why is the initial LM loss ln |V|?", a: "A randomly initialised model outputs near-equal logits, i.e. a uniform distribution; −log(1/|V|) = ln |V| ≈ 10.8 for a 50k vocabulary." },
        { q: "Is temperature used during training?", a: "Usually not (T = 1). It is a decoding knob, and in distillation both teacher and student are softened with T > 1 to expose the teacher's 'dark knowledge' about wrong answers." },
      ],
    },
    mount,
  });
})();
