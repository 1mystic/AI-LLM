(() => {
  const { ui, col, fmt, esc } = Lab;
  const M = 2;
  function adamState(shape) { return { m: shape.map((r) => (Array.isArray(r) ? r.map(() => 0) : 0)), v: shape.map((r) => (Array.isArray(r) ? r.map(() => 0) : 0)) }; }
  function adamStep(P, G, A, t, lr) { const b1 = 0.9, b2 = 0.999; for (let i = 0; i < P.length; i++) { if (Array.isArray(P[i])) { for (let j = 0; j < P[i].length; j++) { A.m[i][j] = b1 * A.m[i][j] + (1 - b1) * G[i][j]; A.v[i][j] = b2 * A.v[i][j] + (1 - b2) * G[i][j] ** 2; P[i][j] -= (lr * A.m[i][j] / (1 - b1 ** t)) / (Math.sqrt(A.v[i][j] / (1 - b2 ** t)) + 1e-8); } } else { A.m[i] = b1 * A.m[i] + (1 - b1) * G[i]; A.v[i] = b2 * A.v[i] + (1 - b2) * G[i] ** 2; P[i] -= (lr * A.m[i] / (1 - b1 ** t)) / (Math.sqrt(A.v[i] / (1 - b2 ** t)) + 1e-8); } } }
  // Toy model of superposition (Elhage et al., 2022): n sparse features squeezed through m = 2 dims.
  function trainToy(P) {
    const R = LLM.rng(3), n = P.n, I = Array.from({ length: n }, (_, i) => Math.pow(0.85, i));
    const W = Array.from({ length: M }, () => Array.from({ length: n }, () => R.randn() * 0.3)), b = new Array(n).fill(0);
    const AW = adamState(W), Ab = adamState(b), snaps = [], steps = 2500, B = 128;
    const sample = () => Array.from({ length: n }, () => (R.next() < 1 - P.S ? R.next() : 0));
    for (let t = 1; t <= steps; t++) {
      const gW = W.map((r) => r.map(() => 0)), gb = new Array(n).fill(0); let loss = 0;
      for (let s = 0; s < B; s++) {
        const x = sample(); const h = W.map((r) => r.reduce((a, w, j) => a + w * x[j], 0));
        const pre = b.map((bi, i) => bi + W[0][i] * h[0] + W[1][i] * h[1]);
        const gp = pre.map((p, i) => { const o = Math.max(0, p), e = o - x[i]; loss += I[i] * e * e / B; return p > 0 ? 2 * I[i] * e / B : 0; });
        const Wg = [0, 1].map((k) => W[k].reduce((a, w, i) => a + w * gp[i], 0));
        for (let k = 0; k < M; k++) for (let i = 0; i < n; i++) gW[k][i] += h[k] * gp[i] + Wg[k] * x[i];
        gp.forEach((g, i) => (gb[i] += g));
      }
      adamStep(W, gW, AW, t, 0.02); adamStep(b, gb, Ab, t, 0.02);
      if (t === 1 || t % 500 === 0) snaps.push({ t, W: W.map((r) => r.slice()), b: b.slice(), loss });
    }
    return { snaps, W, b, I, sample };
  }
  function trainSAE(toy, P) {
    const R = LLM.rng(11), K = P.k, n = P.n;
    const We = Array.from({ length: K }, () => [R.randn() * 0.5, R.randn() * 0.5]), be = new Array(K).fill(0);
    const Wd = [Array.from({ length: K }, () => R.randn()), Array.from({ length: K }, () => R.randn())];
    const norm = () => { for (let j = 0; j < K; j++) { const L = Math.hypot(Wd[0][j], Wd[1][j]) || 1; Wd[0][j] /= L; Wd[1][j] /= L; } };
    norm();
    const A1 = adamState(We), A2 = adamState(be), A3 = adamState(Wd), snaps = [], steps = 2000, B = 128;
    const H = () => { const x = toy.sample(); return [0, 1].map((k) => toy.W[k].reduce((a, w, j) => a + w * x[j], 0)); };
    for (let t = 1; t <= steps; t++) {
      const g1 = We.map((r) => r.map(() => 0)), g2 = new Array(K).fill(0), g3 = Wd.map((r) => r.map(() => 0)); let mse = 0, l0 = 0;
      for (let s = 0; s < B; s++) {
        const h = H(); const pre = We.map((r, j) => r[0] * h[0] + r[1] * h[1] + be[j]); const z = pre.map((p) => Math.max(0, p));
        const hh = [0, 1].map((k) => Wd[k].reduce((a, w, j) => a + w * z[j], 0)); const e = [hh[0] - h[0], hh[1] - h[1]];
        mse += (e[0] ** 2 + e[1] ** 2) / B; l0 += z.filter((v) => v > 1e-6).length / B;
        for (let k = 0; k < M; k++) for (let j = 0; j < K; j++) g3[k][j] += 2 * e[k] * z[j] / B;
        const gz = z.map((zj, j) => 2 * (e[0] * Wd[0][j] + e[1] * Wd[1][j]) / B + (zj > 0 ? P.lambda / B : 0));
        pre.forEach((p, j) => { if (p > 0) { g1[j][0] += gz[j] * h[0]; g1[j][1] += gz[j] * h[1]; g2[j] += gz[j]; } });
      }
      adamStep(We, g1, A1, t, 0.02); adamStep(be, g2, A2, t, 0.02); adamStep(Wd, g3, A3, t, 0.02); norm();
      if (t === 1 || t % 400 === 0) snaps.push({ t, Wd: Wd.map((r) => r.slice()), mse, l0 });
    }
    const feats = Array.from({ length: n }, (_, i) => [toy.W[0][i], toy.W[1][i]]);
    const rec = feats.map((f) => { const L = Math.hypot(f[0], f[1]); if (L < 0.4) return null; let best = -1; for (let j = 0; j < K; j++) best = Math.max(best, (f[0] * Wd[0][j] + f[1] * Wd[1][j]) / L); return best; });
    return { snaps, rec };
  }
  function buildFrames(P) {
    const toy = trainToy(P), sae = trainSAE(toy, P), F = [];
    const represented = (W) => W[0].map((_, i) => Math.hypot(W[0][i], W[1][i])).filter((L) => L > 0.5).length;
    F.push({ phase: "setup", major: true, title: `${P.n} features, only ${M} dimensions`, text: `Toy model of superposition (Elhage et al., 2022): sparse input features (each active with probability ${(1 - P.S).toFixed(2)}) are compressed into 2 dimensions and reconstructed with a ReLU. More important features (darker) cost more to lose. Can 2 dimensions hold more than 2 features?`, tex: "h=Wx,\\quad x'=\\text{ReLU}(W^\\top h+b),\\quad \\mathcal L=\\sum_i I_i(x_i-x_i')^2", st: { v: "toy", snap: toy.snaps[0] }, m: { loss: toy.snaps[0].loss } });
    toy.snaps.slice(1).forEach((s, i) => F.push({ phase: "toy", major: i === 0, title: `Training step ${s.t}: ${represented(s.W)} of ${P.n} features represented`, text: P.S >= 0.85 ? "With sparse features, the model packs more features than dimensions as almost-orthogonal directions (often a regular polygon), tolerating occasional interference because features rarely co-occur." : "With dense features, interference is costly: the model keeps only about as many features as dimensions (the most important ones) and drops the rest.", tex: "", st: { v: "toy", snap: s }, m: { loss: s.loss } }));
    F.push({ phase: "poly", major: true, title: represented(toy.W) > M ? `Superposition: ${represented(toy.W)} features in 2 dimensions` : `No superposition: ${represented(toy.W)} features kept`, text: "This is why individual neurons are often polysemantic: a neuron basis doesn't line up with the features. Raise sparsity to see superposition appear; lower it to see it vanish.", tex: "", st: { v: "toy", snap: toy.snaps[toy.snaps.length - 1] }, m: { loss: toy.snaps[toy.snaps.length - 1].loss } });
    sae.snaps.forEach((s, i) => F.push({ phase: "sae", major: i === 0, title: `Sparse autoencoder step ${s.t}: reconstruction ${fmt(s.mse, 4)}, ${fmt(s.l0, 2)} active latents per input`, text: `To recover the features from the 2-D activations, train an overcomplete dictionary (${P.k} latents) with an L1 penalty (λ = ${P.lambda}) so each activation is explained by few latents. Dashed arrows: decoder directions.`, tex: "z=\\text{ReLU}(W_eh+b_e),\\ \\hat h=W_dz,\\ \\mathcal L=\\lVert h-\\hat h\\rVert^2+\\lambda\\lVert z\\rVert_1", st: { v: "sae", snap: toy.snaps[toy.snaps.length - 1], sae: s }, m: { loss: s.mse } }));
    const ok = sae.rec.filter((r) => r != null && r > 0.95).length, tot = sae.rec.filter((r) => r != null).length;
    F.push({ phase: "sae", major: true, title: `${ok} of ${tot} represented features recovered by an SAE latent (cos > 0.95)`, text: "Scaled up to millions of latents on real model activations, SAEs find interpretable, monosemantic features (Anthropic's “Towards Monosemanticity”, 2023; “Scaling Monosemanticity”, 2024) that can be inspected and steered. Caveats: dead latents, feature splitting, and reconstructions that miss part of the model's behaviour.", tex: "", st: { v: "sae", snap: toy.snaps[toy.snaps.length - 1], sae: sae.snaps[sae.snaps.length - 1], rec: sae.rec }, m: { loss: sae.snaps[sae.snaps.length - 1].mse } });
    return F;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "sae", fps: 0.7,
      plane: { w: 640, h: 400, xd: [-2.4, 2.4], yd: [-1.5, 1.5], ticks: false },
      legend: ui.legend([["var(--series-1)", "feature directions (columns of W)"], ["var(--series-4)", "SAE decoder directions"]]),
      tools: ui.btn("retrain", "retrain", true),
      side: [
        { title: "toy model", html: ui.range("n", "features n", 3, 8, 1, 5) + ui.select("S", "feature sparsity S", [[0, "0 (dense)"], [0.7, "0.7"], [0.9, "0.9"], [0.97, "0.97 (very sparse)"]], 0.9) },
        { title: "sparse autoencoder", html: ui.range("k", "dictionary size", 2, 12, 1, 6) + ui.range("lambda", "L1 coefficient λ", 0, 0.3, 0.01, 0.05) },
      ],
      phases: { setup: { label: "setup", color: 6 }, toy: { label: "superposition", color: 0 }, poly: { label: "result", color: 2 }, sae: { label: "sparse autoencoder", color: 4 } },
      charts: [{ id: "l", title: "loss (toy model, then SAE reconstruction)", series: [{ key: "loss", label: "loss", color: col(1) }] }],
      onFrame: render,
    });
    const pl = lab.plane;
    const P = () => ({ n: lab.val("n"), S: +lab.val("S"), k: lab.val("k"), lambda: lab.val("lambda") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function arrow(x, y, color, w, dash, label) {
      const defs = pl.svg.select("defs"); const id = "sae-a" + color.replace(/[^a-z0-9]/gi, "");
      if (defs.select("#" + id).empty()) defs.append("marker").attr("id", id).attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5).attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto").append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", color);
      pl.layers.top.append("line").attr("x1", pl.x(0)).attr("y1", pl.y(0)).attr("x2", pl.x(x)).attr("y2", pl.y(y)).attr("stroke", color).attr("stroke-width", w).attr("stroke-dasharray", dash).attr("marker-end", `url(#${id})`);
      if (label) pl.layers.top.append("text").attr("x", pl.x(x * 1.12)).attr("y", pl.y(y * 1.12) + 4).attr("text-anchor", "middle").attr("class", "lbl-strong").text(label);
    }
    function render(f) {
      const st = f.st, p = P(), W = st.snap.W;
      for (const k of ["bg", "under", "mid", "links", "pts", "top"]) pl.layers[k].selectAll("*").remove();
      pl.layers.under.append("circle").attr("cx", pl.x(0)).attr("cy", pl.y(0)).attr("r", pl.x(1) - pl.x(0)).attr("fill", "none").attr("stroke", "var(--border-soft)");
      if (st.v === "sae") { const R = LLM.rng(5); for (let s = 0; s < 120; s++) { const x = Array.from({ length: p.n }, () => (R.next() < 1 - p.S ? R.next() : 0)); const h = [0, 1].map((k) => W[k].reduce((a, w, j) => a + w * x[j], 0)); pl.layers.pts.append("circle").attr("cx", pl.x(h[0])).attr("cy", pl.y(h[1])).attr("r", 2).attr("fill", "var(--text-faint)").attr("opacity", 0.6); } }
      W[0].forEach((_, i) => { const L = Math.hypot(W[0][i], W[1][i]); arrow(W[0][i], W[1][i], col(0), 1 + 2.5 * Math.pow(0.85, i), null, L > 0.2 ? `f${i + 1}` : null); });
      if (st.sae) st.sae.Wd[0].forEach((_, j) => arrow(st.sae.Wd[0][j] * 1.25, st.sae.Wd[1][j] * 1.25, "var(--series-4)", 1.5, "5 3", null));
      const reps = W[0].map((_, i) => Math.hypot(W[0][i], W[1][i]));
      lab.readout(`<div class="kv"><span>features / dims</span><b>${p.n} / 2</b><span>represented (‖Wᵢ‖ > 0.5)</span><b>${reps.filter((L) => L > 0.5).length}</b>${st.rec ? `<span>recovered by SAE</span><b>${st.rec.filter((r) => r != null && r > 0.95).length}/${st.rec.filter((r) => r != null).length}</b>` : ""}${st.sae ? `<span>active latents (L0)</span><b>${fmt(st.sae.l0, 2)}</b>` : ""}</div><div class="note">Both models are really trained in your browser.</div>`);
    }
    lab.watch(["n", "S", "k", "lambda"], () => rebuild("end"));
    lab.q('[data-b="retrain"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }
  LLM.extras("sae-features", {
    traits: { stage: "evaluation", year: "2022", level: 3, math: 3, prod: 1, trend: true },
    tex: [{ name: "Toy model", tex: "x'=\\text{ReLU}(W^\\top Wx+b)" }, { name: "SAE", tex: "z=\\text{ReLU}(W_e(h-b_d)+b_e),\\ \\hat h=W_dz+b_d" }, { name: "SAE loss", tex: "\\lVert h-\\hat h\\rVert_2^2+\\lambda\\sum_j\\lVert W_{d,j}\\rVert\\,z_j" }, { name: "TopK SAE", tex: "z=\\text{TopK}(W_eh+b_e)" }],
    complexity: { train: "O(\\text{tokens}\\times d\\times K)", predict: "encode/decode per activation", memory: "2dK\\ \\text{params (K up to millions)}", note: "Production SAEs train on billions of activations with dictionaries of 10^5–10^7 latents; TopK/JumpReLU variants control sparsity directly." },
    history: [{ year: "2016-18", text: "Linear algebraic structure of word senses (Arora et al.): sparse coding of embeddings." }, { year: "2022", text: "<b>Elhage et al.</b>: Toy Models of Superposition." }, { year: "2023", text: "<b>Bricken et al.</b> (Anthropic): Towards Monosemanticity; <b>Cunningham et al.</b>: SAEs find interpretable features." }, { year: "2024", text: "<b>Scaling Monosemanticity</b> (Claude 3 Sonnet features, e.g. the Golden Gate Bridge feature); OpenAI TopK SAEs; Gemma Scope (DeepMind)." }, { year: "2025-26", text: "Transcoders and attribution graphs (circuit tracing) build on SAE-style features to map computations; debates about SAE limitations continue." }],
    libraries: [["SAELens", "SAE.from_pretrained(release='gemma-scope-2b-pt-res', sae_id=...)"], ["TransformerLens", "hook activations for SAE training"], ["Neuronpedia", "browse and search SAE features"]],
    related: [{ id: "logit-lens", why: "reading the residual stream" }, { id: "embeddings", why: "directions as concepts" }, { id: "mlp-backprop", why: "training by gradient descent" }, { id: "prompt-injection", why: "interpretability for safety" }],
  });
  MLApp.register({
    id: "sae-features", name: "Superposition & Sparse Autoencoders", category: "Interpretability & Safety", tagline: "more features than neurons, and how to untangle them", isNew: true,
    description: "Train the toy model of superposition in your browser and watch sparse features pack into 2 dimensions as a polygon, then train a sparse autoencoder on those activations and see its decoder directions line up with the hidden features.",
    info: {
      type: "Interpretability method - dictionary learning on activations to find sparse, interpretable features.", scenario: "Understanding what concepts a model represents; finding features to monitor or steer.", inputs: "Cached activations from a model layer.", output: "A dictionary of feature directions and sparse codes.",
      intuition: { definition: "Models represent more concepts than they have neurons by overlapping them as nearly orthogonal directions, which works because most concepts are rarely active at once. A sparse autoencoder learns an overcomplete set of directions so every activation is explained by a few of them, ideally one concept each.", steps: ["Collect activations.", "Train an SAE: wide ReLU encoder, linear decoder, L1/TopK sparsity.", "Inspect top-activating examples per latent.", "Validate by steering or ablating features."], applications: ["Feature discovery", "Safety monitoring (deception, refusal features)", "Steering", "Circuit analysis"] },
      math: [{ title: "Superposition", formula: "n features in m < n dims", note: "Possible when features are sparse." }, { title: "Sparsity", formula: "λ‖z‖₁ or TopK", note: "Few active latents per input." }],
      pipeline: [{ label: "activations" }, { label: "SAE training" }, { label: "label latents" }, { label: "validate causally", accent: "green" }],
      assumptions: [{ name: "Linear representation hypothesis", why: "Features as directions.", check: "Steering/ablation effects." }],
      metrics: ["Reconstruction MSE / explained variance", "L0 (active latents)", "Downstream loss when substituting the SAE", "Interpretability ratings"], typicalUses: ["Mech interp research"], diagnostics: ["Dead latents → resampling, lower λ.", "Feature splitting → expected with larger dictionaries."],
      advantages: ["Unsupervised", "Monosemantic-ish features at scale"], limitations: [{ name: "Incomplete reconstruction", note: "", fix: "bigger SAEs, transcoders" }],
      pitfalls: [{ problem: "Trusting labels from top examples alone", solution: "Test with interventions." }],
      workedExample: { setup: "5 features, 2 dims, sparsity 0.9.", steps: ["Training arranges 5 directions roughly as a pentagon.", "An SAE with 6 latents learns decoder directions near those 5.", "Each activation is reconstructed from ~1 active latent."], result: "Hidden features recovered" },
      quickRef: [{ name: "Toy", formula: "ReLU(WᵀWx + b)" }, { name: "SAE", formula: "ReLU encoder + linear decoder" }, { name: "Sparsity", formula: "L1 / TopK" }],
      code: `import torch, torch.nn as nn
class SAE(nn.Module):
    def __init__(s, d, K): super().__init__(); s.enc = nn.Linear(d, K); s.dec = nn.Linear(K, d)
    def forward(s, h):
        z = torch.relu(s.enc(h - s.dec.bias)); return s.dec(z), z
h_hat, z = sae(acts)
loss = ((h_hat - acts) ** 2).sum(-1).mean() + lam * z.abs().sum(-1).mean()`,
      whyChain: [{ q: "Why are neurons polysemantic?", a: "With superposition, features are directions not aligned to the neuron basis, so each neuron responds to bits of several features." }],
    },
    mount,
  });
})();
