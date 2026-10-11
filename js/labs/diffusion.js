(() => {
  const { ui, col, fmt, esc } = Lab;
  const T = 1000;
  function makeData(kind, n = 240) {
    const R = LLM.rng(5), pts = [];
    for (let i = 0; i < n; i++) {
      if (kind === "moons") { const c = i % 2, a = Math.PI * R.next(); const x = c ? 1 - Math.cos(a) : Math.cos(a), y = c ? 0.5 - Math.sin(a) : Math.sin(a); pts.push({ x: (x - 0.5) * 1.6 + R.randn() * 0.06, y: (y - 0.25) * 1.6 + R.randn() * 0.06, c }); }
      else if (kind === "rings") { const c = i % 2, a = 2 * Math.PI * R.next(), r = c ? 1.5 : 0.55; pts.push({ x: r * Math.cos(a) + R.randn() * 0.05, y: r * Math.sin(a) * 0.9 + R.randn() * 0.05, c }); }
      else { const c = i % 4, cx = [-1.2, 1.2, -1.2, 1.2][c], cy = [0.9, 0.9, -0.9, -0.9][c]; pts.push({ x: cx + R.randn() * 0.22, y: cy + R.randn() * 0.22, c }); }
    }
    return pts;
  }
  const SCHED = {
    linear: (t) => { let a = 1; const n = Math.round(t); for (let i = 1; i <= n; i++) a *= 1 - (1e-4 + ((0.02 - 1e-4) * (i - 1)) / (T - 1)); return a; },
    cosine: (t) => { const s = 0.008, f = (u) => Math.cos(((u / T + s) / (1 + s)) * Math.PI / 2) ** 2; return Math.max(1e-5, f(t) / f(0)); },
  };
  // Ideal (Bayes-optimal) denoiser for the training set, blurred by bandwidth h so it
  // generalises a little instead of only reproducing training points.
  function x0hat(x, y, ab, data, h) {
    const sa = Math.sqrt(ab), v = 1 - ab + h * h * ab;
    let m = -Infinity; const lw = data.map((p) => { const d = ((x - sa * p.x) ** 2 + (y - sa * p.y) ** 2) / (2 * v); const l = -d; if (l > m) m = l; return l; });
    let sw = 0, ex = 0, ey = 0; lw.forEach((l, i) => { const w = Math.exp(l - m); sw += w; ex += w * data[i].x; ey += w * data[i].y; });
    return [ex / sw, ey / sw];
  }
  function eps(x, y, ab, data, h) { const [a, b] = x0hat(x, y, ab, data, h); const sa = Math.sqrt(ab), s1 = Math.sqrt(1 - ab); return [(x - sa * a) / s1, (y - sa * b) / s1]; }

  function run(P) {
    const data = makeData(P.data), abar = SCHED[P.sched];
    const cls = P.cond === "u" ? null : +P.cond;
    const cdata = cls == null ? data : data.filter((p) => p.c === cls);
    const R = LLM.rng(42), nS = 160;
    let xs = Array.from({ length: nS }, () => [R.randn(), R.randn()]);
    const ts = Array.from({ length: P.steps + 1 }, (_, k) => T - (k * T) / P.steps); // T → 0
    const traj = [xs.map((p) => p.slice())];
    const abs = [];
    for (let k = 0; k < P.steps; k++) {
      const t = ts[k], tn = ts[k + 1];
      const a = abar(t), an = tn <= 0 ? 1 : abar(tn);
      abs.push(a);
      xs = xs.map(([x, y]) => {
        let e = eps(x, y, a, data, P.h);
        if (cls != null) { const ec = eps(x, y, a, cdata, P.h); e = [e[0] + P.w * (ec[0] - e[0]), e[1] + P.w * (ec[1] - e[1])]; }
        const x0 = [(x - Math.sqrt(1 - a) * e[0]) / Math.sqrt(a), (y - Math.sqrt(1 - a) * e[1]) / Math.sqrt(a)].map((v) => LLM.clamp(v, -4, 4));
        const sig = P.sampler === "ddpm" ? Math.sqrt(((1 - an) / (1 - a)) * (1 - a / an)) : 0;
        const dir = Math.sqrt(Math.max(0, 1 - an - sig * sig));
        return [Math.sqrt(an) * x0[0] + dir * e[0] + sig * R.randn(), Math.sqrt(an) * x0[1] + dir * e[1] + sig * R.randn()];
      });
      traj.push(xs.map((p) => p.slice()));
    }
    // quality: distance to nearest training point, and share of samples in the requested class
    const near = xs.map(([x, y]) => { let best = Infinity, c = -1; for (const p of data) { const d = Math.hypot(x - p.x, y - p.y); if (d < best) { best = d; c = p.c; } } return { d: best, c }; });
    const memo = near.filter((n) => n.d < 0.02).length / nS;
    const onData = near.filter((n) => n.d < 0.25).length / nS;
    const inCls = cls == null ? null : near.filter((n) => n.c === cls && n.d < 0.4).length / nS;
    return { data, traj, ts, abs, memo, onData, inCls, abar };
  }

  function buildFrames(P, r) {
    const frames = [];
    const ab = r.abar;
    frames.push({ phase: "data", major: true, title: `Training data: ${r.data.length} points from “${P.data}”`, text: "A diffusion model learns to generate samples from this distribution. Images work the same way, except each sample is a point in a space with millions of dimensions (or a VAE latent with thousands).", tex: "x_0\\sim q(x_0)", st: { show: "data" }, m: { sig: 1, noi: 0 } });
    [100, 300, 600, 1000].forEach((t, k) => { const a = ab(t); frames.push({ phase: "forward", major: k === 0, title: `Forward process at t = ${t}: ᾱ = ${fmt(a, 3)}`, text: k === 3 ? "By t = T the data is indistinguishable from a standard Gaussian. The forward process has no parameters: it is just a fixed schedule of adding noise." : `Jump straight to any step in closed form: shrink the data by √ᾱ and add Gaussian noise with variance 1 − ᾱ. Signal ${fmt(Math.sqrt(a), 2)}, noise ${fmt(Math.sqrt(1 - a), 2)}.`, tex: "x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon,\\ \\varepsilon\\sim\\mathcal N(0,I)", st: { show: "fwd", t }, m: { sig: Math.sqrt(a), noi: Math.sqrt(1 - a) } }); });
    frames.push({ phase: "learn", major: true, title: "Learn to predict the noise (or, equivalently, the clean point)", text: "Train a network ε_θ(x_t, t) to recover the noise that was added: a plain regression loss. Arrows show the denoiser's direction toward the data at t = 300. Here we use the closed-form optimal denoiser for the training set (smoothed by the bandwidth h) in place of a trained network.", tex: "\\mathcal L=\\mathbb E_{x_0,\\varepsilon,t}\\big\\lVert\\varepsilon-\\varepsilon_\\theta(x_t,t)\\big\\rVert^2", st: { show: "field", t: 300 }, m: { sig: Math.sqrt(ab(300)), noi: Math.sqrt(1 - ab(300)) } });
    const K = r.traj.length - 1, show = K <= 24 ? [...Array(K + 1).keys()] : Array.from({ length: 25 }, (_, i) => Math.round((i * K) / 24));
    show.forEach((k, i) => {
      const t = r.ts[k], a = t <= 0 ? 1 : ab(t);
      frames.push({ phase: "reverse", major: i === 0, title: i === 0 ? `Sampling: start from ${r.traj[0].length} pure-noise points` : `Reverse step ${k} / ${K} (t = ${Math.round(t)})`, text: i === 0 ? `${P.sampler === "ddim" ? "DDIM (deterministic)" : "DDPM (stochastic)"} sampler, ${K} denoising steps${P.cond !== "u" ? `, classifier-free guidance γ = ${P.w} toward class ${+P.cond + 1}` : ""}. Each step: predict the noise, estimate x₀, step to a slightly less noisy x.` : k === K ? `Done. ${(r.onData * 100).toFixed(0)}% of samples lie near the data${r.inCls != null ? `, ${(r.inCls * 100).toFixed(0)}% in the requested class` : ""}; ${(r.memo * 100).toFixed(0)}% are near-copies of a training point.` : "Coarse structure appears first (which cluster), fine detail last (exact position), the same way image diffusion settles layout before texture.", tex: P.sampler === "ddim" ? "x_{t'}=\\sqrt{\\bar\\alpha_{t'}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{t'}}\\,\\hat\\varepsilon" : "x_{t'}=\\sqrt{\\bar\\alpha_{t'}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{t'}-\\sigma_t^2}\\,\\hat\\varepsilon+\\sigma_t z", st: { show: "rev", k }, m: { sig: Math.sqrt(a), noi: Math.sqrt(1 - a) } });
    });
    if (P.cond !== "u") frames.push({ phase: "guide", major: true, title: `Classifier-free guidance γ = ${P.w}`, text: "Train one network both with and without the condition (drop it ~10% of the time). At sampling, extrapolate from the unconditional prediction toward the conditional one. γ > 1 trades diversity for fidelity to the prompt; too high and samples collapse onto the most typical points.", tex: "\\hat\\varepsilon=\\varepsilon_\\theta(x_t,\\varnothing)+\\gamma\\big(\\varepsilon_\\theta(x_t,c)-\\varepsilon_\\theta(x_t,\\varnothing)\\big)", st: { show: "rev", k: K }, m: { sig: 1, noi: 0 } });
    frames.push({ phase: "image", major: true, title: "From 2-D points to images: latent diffusion and transformers", text: "Stable Diffusion compresses images with a VAE (e.g. 512×512×3 → 64×64×4), runs diffusion in that latent space, conditions on text through cross-attention (CLIP/T5 text encoders), and decodes. Newer models replace the U-Net with a Diffusion Transformer (DiT/MM-DiT) and train with flow matching (straight noise→data paths), which needs fewer steps.", tex: "z_0=\\mathcal E(x),\\ \\ \\hat x=\\mathcal D(z_0),\\ \\ \\text{flow matching: } v_\\theta(z_t,t)\\approx\\varepsilon-z_0", st: { show: "rev", k: K, img: true }, m: { sig: 1, noi: 0 } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "diff", fps: 4,
      plane: { w: 640, h: 400, xd: [-3.2, 3.2], yd: [-2, 2], ticks: false },
      legend: ui.legend([["var(--series-1)", "class 1"], ["var(--series-2)", "class 2"], ["var(--series-4)", "samples"]]),
      tools: ui.btn("resample", "resample", true),
      side: [
        { title: "data & model", html: ui.select("data", "data", [["moons", "two moons"], ["rings", "two rings"], ["blobs", "four blobs"]], "moons") + ui.select("sched", "noise schedule", [["linear", "linear β (DDPM)"], ["cosine", "cosine"]], "linear") + ui.range("h", "denoiser smoothness h", 0, 0.4, 0.02, 0.08) },
        { title: "sampling", html: ui.select("sampler", "sampler", [["ddim", "DDIM (deterministic)"], ["ddpm", "DDPM (stochastic)"]], "ddim") + ui.range("steps", "denoising steps", 2, 100, 1, 25) + ui.select("cond", "condition", [["u", "unconditional"], ["0", "class 1"], ["1", "class 2"]], "u") + ui.range("w", "guidance γ", 0, 8, 0.5, 3) },
      ],
      phases: { data: { label: "data", color: 0 }, forward: { label: "forward (noising)", color: 1 }, learn: { label: "denoiser", color: 4 }, reverse: { label: "reverse (sampling)", color: 3 }, guide: { label: "guidance", color: 2 }, image: { label: "images", color: 5 } },
      panels: [{ id: "q", title: "sample quality", html: `<div data-r="q"></div>` }],
      charts: [{ id: "s", title: "signal √ᾱ and noise √(1−ᾱ) of the current state", series: [{ key: "sig", label: "signal", color: col(2) }, { key: "noi", label: "noise", color: col(1) }] }],
      onFrame: render,
    });
    const pl = lab.plane;
    let r = null;
    const P = () => ({ data: lab.val("data"), sched: lab.val("sched"), h: lab.val("h"), sampler: lab.val("sampler"), steps: lab.val("steps"), cond: lab.val("cond"), w: lab.val("w") });
    function rebuild(at = "start") { const p = P(); r = run(p); lab.load(buildFrames(p, r), { at, play: at === "start" }); quality(); }
    function quality() {
      const p = P();
      lab.R("q").innerHTML = LLM.pbars([{ l: "near the data", v: r.onData, color: col(2) }, { l: "copies of training pts", v: r.memo, color: col(1) }].concat(r.inCls != null ? [{ l: `in class ${+p.cond + 1}`, v: r.inCls, color: col(+p.cond) }] : []), { max: 1, w: 120 }) + `<div class="note">${p.h === 0 ? "h = 0: the exact optimal denoiser for a finite training set reproduces training points (memorisation). Real networks generalise because they cannot fit it perfectly." : "Lower h → more copying of training points; higher h → blurrier, more 'creative' samples."} Fewer steps → coarser samples.</div>`;
    }
    const dot = (x, y, fill, rad = 2.6, op = 0.85) => pl.layers.pts.append("circle").attr("cx", pl.x(x)).attr("cy", pl.y(y)).attr("r", rad).attr("fill", fill).attr("opacity", op);
    function render(f) {
      const st = f.st, p = P();
      for (const k of ["bg", "under", "mid", "links", "pts", "top"]) pl.layers[k].selectAll("*").remove();
      const faint = st.show !== "data";
      if (st.show === "data" || st.show === "rev" || st.show === "field") for (const d of r.data) dot(d.x, d.y, col(d.c), st.show === "data" ? 3 : 2.2, faint ? 0.22 : 0.85);
      if (st.show === "fwd") { const R = LLM.rng(9), a = r.abar(st.t); for (const d of r.data) { const e1 = R.randn(), e2 = R.randn(); dot(Math.sqrt(a) * d.x + Math.sqrt(1 - a) * e1, Math.sqrt(a) * d.y + Math.sqrt(1 - a) * e2, col(d.c), 2.6, 0.8); } }
      if (st.show === "field") {
        const a = r.abar(st.t);
        for (let i = 0; i <= 18; i++) for (let j = 0; j <= 11; j++) {
          const x = -3 + (6 * i) / 18, y = -1.85 + (3.7 * j) / 11;
          const [hx, hy] = x0hat(x, y, a, r.data, p.h);
          const tx = Math.sqrt(a) * hx, ty = Math.sqrt(a) * hy;
          const dx = tx - x, dy = ty - y, L = Math.hypot(dx, dy) || 1, s = Math.min(0.22, L * 0.5) / L;
          pl.layers.links.append("line").attr("x1", pl.x(x)).attr("y1", pl.y(y)).attr("x2", pl.x(x + dx * s)).attr("y2", pl.y(y + dy * s)).attr("stroke", "var(--text-dim)").attr("stroke-width", 1.2).attr("marker-end", "url(#diff-arr)");
        }
        const defs = pl.svg.select("defs"); if (defs.select("#diff-arr").empty()) defs.append("marker").attr("id", "diff-arr").attr("viewBox", "0 0 10 10").attr("refX", 8).attr("refY", 5).attr("markerWidth", 5).attr("markerHeight", 5).attr("orient", "auto").append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", "var(--text-dim)");
      }
      if (st.show === "rev") {
        const cur = r.traj[st.k];
        for (let n = 0; n < 14; n++) { const path = r.traj.slice(0, st.k + 1).map((xs) => [pl.x(xs[n][0]), pl.y(xs[n][1])]); pl.layers.links.append("path").attr("d", d3.line()(path)).attr("fill", "none").attr("stroke", "var(--series-4)").attr("stroke-opacity", 0.45).attr("stroke-width", 1); }
        for (const [x, y] of cur) dot(x, y, "var(--series-4)", 2.8, 0.9);
        if (st.img) pl.layers.top.append("text").attr("x", 320).attr("y", 392).attr("text-anchor", "middle").attr("class", "lbl").text("each dot = one generated sample; for images, one dot = one whole picture (or latent)");
      }
      lab.readout(`<div class="kv"><span>sampler</span><b>${p.sampler.toUpperCase()}</b><span>steps (network calls)</span><b>${p.steps}${p.cond !== "u" ? " × 2 (CFG)" : ""}</b><span>near data</span><b>${(r.onData * 100).toFixed(0)}%</b><span>memorised</span><b>${(r.memo * 100).toFixed(0)}%</b></div>`);
    }
    lab.watch(["data", "sched", "h", "sampler", "steps", "cond", "w"], () => rebuild("end"));
    lab.q('[data-b="resample"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("diffusion", {
    traits: { stage: "model", year: "2020", level: 2, math: 3, prod: 3, trend: false },
    tex: [
      { name: "Forward (closed form)", tex: "q(x_t\\mid x_0)=\\mathcal N\\big(\\sqrt{\\bar\\alpha_t}x_0,\\ (1-\\bar\\alpha_t)I\\big),\\ \\bar\\alpha_t=\\prod_{s\\le t}(1-\\beta_s)" },
      { name: "Training loss", tex: "\\mathbb E\\,\\lVert\\varepsilon-\\varepsilon_\\theta(\\sqrt{\\bar\\alpha_t}x_0+\\sqrt{1-\\bar\\alpha_t}\\varepsilon,\\,t)\\rVert^2" },
      { name: "Tweedie / x₀ estimate", tex: "\\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon_\\theta}{\\sqrt{\\bar\\alpha_t}},\\quad \\nabla\\log p_t(x_t)=-\\frac{\\varepsilon_\\theta}{\\sqrt{1-\\bar\\alpha_t}}" },
      { name: "Classifier-free guidance", tex: "\\hat\\varepsilon=\\varepsilon_\\theta(x_t,\\varnothing)+\\gamma\\,[\\varepsilon_\\theta(x_t,c)-\\varepsilon_\\theta(x_t,\\varnothing)]" },
      { name: "Flow matching (rectified flow)", tex: "x_t=(1-t)x_0+t\\varepsilon,\\quad \\mathcal L=\\lVert v_\\theta(x_t,t)-(\\varepsilon-x_0)\\rVert^2" },
    ],
    complexity: { train: "one network call per (x_0, t) sample", predict: "K\\ \\text{network calls (}2K\\text{ with CFG)}", memory: "one network; no autoregressive cache", note: "Sampling cost scales with steps: DDPM used 1000; DDIM and DPM-Solver need 20-50; distilled / consistency / flow models 1-8." },
    history: [
      { year: "2015", text: "<b>Sohl-Dickstein et al.</b>: diffusion probabilistic models from non-equilibrium thermodynamics." },
      { year: "2019", text: "<b>Song & Ermon</b>: score matching with Langevin dynamics." },
      { year: "2020", text: "<b>Ho, Jain & Abbeel</b>: DDPM; <b>Song et al.</b>: DDIM (deterministic, fewer steps)." },
      { year: "2021", text: "<b>Dhariwal & Nichol</b>: diffusion beats GANs; <b>Song et al.</b>: score SDEs; <b>Ho & Salimans</b>: classifier-free guidance." },
      { year: "2022", text: "<b>Rombach et al.</b>: latent diffusion / Stable Diffusion; DALL·E 2, Imagen. <b>Lipman et al.</b>, <b>Liu et al.</b>: flow matching / rectified flow. <b>Peebles & Xie</b>: DiT." },
      { year: "2023-24", text: "Consistency models, SDXL, Stable Diffusion 3 (MM-DiT + rectified flow), Sora-style video diffusion transformers." },
      { year: "2025-26", text: "Flow-matching transformers dominate image/video generation; diffusion language models (e.g. masked/discrete diffusion LLMs) emerge as an alternative to autoregressive decoding." },
    ],
    libraries: [["diffusers", "DiffusionPipeline.from_pretrained(...)(prompt, num_inference_steps=30, guidance_scale=5.0)"], ["diffusers", "DDIMScheduler, DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler"], ["PyTorch", "loss = F.mse_loss(model(x_t, t, cond), noise)"]],
    related: [{ id: "clip", why: "text encoders for conditioning" }, { id: "vit", why: "DiT is a ViT over latent patches" }, { id: "vlm", why: "understanding vs generation" }, { id: "decoding", why: "contrast with autoregressive sampling" }, { id: "distillation", why: "few-step distilled samplers" }],
  });

  MLApp.register({
    id: "diffusion",
    name: "Diffusion Models",
    category: "Multimodal Models",
    tagline: "generate by learning to remove noise",
    description: "A 2-D diffusion model you can watch: noise the data with a fixed schedule, see the denoiser's vector field, then sample by reversing the process with DDIM or DDPM. Change the step count, add classifier-free guidance toward one class, and see when the model memorises training points.",
    info: {
      type: "Generative model - learns to reverse a gradual noising process; the basis of modern image, video and audio generation.",
      scenario: "Text-to-image and text-to-video generation, image editing and inpainting, audio and molecule generation.",
      inputs: "Training samples (images or VAE latents) and optional conditions (text embeddings, class labels).",
      output: "New samples drawn from (an approximation of) the training distribution.",
      intuition: {
        definition: "Destroying structure is easy: keep adding noise until any image is static. Diffusion models learn the opposite move, a little at a time. Start from static, repeatedly ask the network ‘what noise is in this?’, subtract a bit of it, and an image condenses out.",
        steps: ["Pick a noise schedule ᾱ_t from 1 down to ≈ 0.", "Train: noise a clean sample to a random t, predict the noise, MSE loss.", "Sample: start from N(0, I).", "Repeat K times: predict noise → estimate x₀ → step to a lower noise level.", "Optionally guide with a condition (CFG)."],
        applications: ["Text-to-image (Stable Diffusion, Imagen, FLUX-style models)", "Video generation", "Inpainting and editing", "Super-resolution", "Speech and music"],
      },
      math: [
        { title: "Noising", formula: "x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε", note: "Closed form for any t." },
        { title: "Loss", formula: "‖ε − ε_θ(x_t, t)‖²", note: "Denoising score matching." },
        { title: "Guidance", formula: "ε_u + γ(ε_c − ε_u)", note: "γ ≈ 3-8 typical for text-to-image." },
      ],
      pipeline: [{ label: "data / latents" }, { label: "add noise at t" }, { label: "predict ε" }, { label: "MSE" }, { label: "sample K steps", accent: "green" }],
      assumptions: [{ name: "Smooth denoiser", why: "Generalisation comes from the network not memorising the optimal empirical denoiser.", check: "Check for near-duplicates of training images." }],
      hyperparameters: [{ name: "sampling steps", range: "1 - 1000", increasing: "Better quality, slower.", strategy: "20-50 with a good solver." }, { name: "guidance γ", range: "1 - 10", increasing: "More prompt adherence, less diversity, oversaturation.", strategy: "Tune per model." }, { name: "schedule", range: "linear / cosine / shifted", increasing: "-", strategy: "Shift toward higher noise at high resolution." }],
      metrics: ["FID (distribution match)", "CLIP score / prompt-adherence benchmarks (GenEval)", "Human preference"],
      typicalUses: ["Image and video generation"],
      diagnostics: ["Blurry/garbled with few steps → better solver or distillation.", "Samples copy training images → dedupe data, more regularisation.", "Oversaturated colours → lower guidance."],
      advantages: ["Stable training (plain regression)", "Excellent sample quality and diversity", "Flexible conditioning and editing"],
      limitations: [{ name: "Slow sampling", note: "many network calls", fix: "DDIM/DPM-Solver, consistency or flow distillation" }, { name: "Memorisation risk", note: "", fix: "data deduplication" }],
      pitfalls: [{ problem: "Using the training schedule's 1000 steps at inference", solution: "Use a fast deterministic solver with 20-50 steps." }],
      workedExample: {
        setup: "Linear β schedule, T = 1000. A clean point x₀ = (1, 0).",
        steps: ["At t = 300, ᾱ ≈ 0.39: signal √ᾱ ≈ 0.62, noise ≈ 0.78.", "Sample ε = (0.5, −1): x_t ≈ (0.62 + 0.39, −0.78) = (1.01, −0.78).", "A perfect ε_θ returns (0.5, −1), so x̂₀ = (x_t − 0.78ε)/0.62 = (1, 0)."],
        result: "Knowing the noise recovers the clean point exactly",
      },
      quickRef: [{ name: "Forward", formula: "√ᾱ x₀ + √(1−ᾱ) ε" }, { name: "Loss", formula: "‖ε − ε_θ‖²" }, { name: "CFG", formula: "ε_u + γ(ε_c − ε_u)" }],
      code: `t = torch.randint(0, T, (B,))
noise = torch.randn_like(x0)
xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * noise
cond = torch.where(torch.rand(B) < 0.1, null_cond, cond)       # for CFG
loss = F.mse_loss(model(xt, t, cond), noise)
# sampling (diffusers):  pipe(prompt, num_inference_steps=30, guidance_scale=5.0)`,
      whyChain: [
        { q: "Why predict noise rather than the image directly?", a: "It is the same information (x₀ follows from ε and x_t), but noise prediction has a well-scaled target at every t, and it equals a scaled score ∇log p_t, which connects diffusion to score-based models." },
        { q: "Why does coarse structure appear first?", a: "At high noise only low-frequency information survives, so early steps can only decide the broad layout. Fine detail is resolvable only once the noise level falls below it." },
      ],
    },
    mount,
  });
})();
