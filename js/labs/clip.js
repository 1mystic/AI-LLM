(() => {
  const { ui, col, fmt, esc } = Lab;
  // Toy "image" modality: each concept's features are a fixed random mixing of its
  // concept vector (so images live in a different space from text) plus noise.
  const CONCEPTS = [["cat", "🐱"], ["dog", "🐶"], ["car", "🚗"], ["bike", "🚲"], ["apple", "🍎"], ["pizza", "🍕"], ["paris", "🗼"], ["tokyo", "🏯"], ["doctor", "🩺"], ["football", "⚽"], ["rain", "🌧"], ["laptop", "💻"]];
  const TEMPL = ["a photo of a {c}", "a blurry picture of a {c}", "my {c} today", "a close-up of the {c}", "a {c} on a sunny day", "an old {c}"];
  const DI = 24, K = 8;
  const MIX = LLM.randMat(LLM.wordVec("cat").length, DI, 991, 0.45);
  function imageFeat(ci, R, noise) { const v = LLM.wordVec(CONCEPTS[ci][0]); const x = MIX[0].map((_, j) => v.reduce((s, vi, i) => s + vi * MIX[i][j], 0)); return x.map((t) => t + R.randn() * noise); }
  const textFeat = (s) => LLM.embedText(s);
  const capOf = (ci, t) => TEMPL[t].replace("{c}", CONCEPTS[ci][0]);

  function project(W, x) { const u = W[0].map((_, j) => x.reduce((s, xi, i) => s + xi * W[i][j], 0)); const n = Math.hypot(...u) || 1; return { u, n, z: u.map((t) => t / n) }; }
  function train(P) {
    const R = LLM.rng(P.seed);
    let Wi = LLM.randMat(DI, K, P.seed + 1, 0.3), Wt = LLM.randMat(textFeat("x").length, K, P.seed + 2, 0.3);
    const adam = (W) => ({ m: W.map((r) => r.map(() => 0)), v: W.map((r) => r.map(() => 0)) });
    const Ai = adam(Wi), At = adam(Wt);
    let bias = -2;
    const s = 1 / P.tau;
    // held-out evaluation set and a fixed display batch
    const RE = LLM.rng(777);
    const evalSet = []; for (let c = 0; c < CONCEPTS.length; c++) for (let k = 0; k < 6; k++) evalSet.push({ c, x: imageFeat(c, RE, P.noise) });
    const show = [0, 1, 2, 3, 4, 5, 10, 11].map((c, k) => ({ c, x: imageFeat(c, LLM.rng(500 + k), P.noise), t: capOf(c, k % TEMPL.length) }));
    const prompts = (ens) => CONCEPTS.map((_, c) => { if (!ens) return textFeat(capOf(c, 0)); const vs = TEMPL.map((_, t) => textFeat(capOf(c, t))); return vs[0].map((_, i) => vs.reduce((a, v) => a + v[i], 0) / vs.length); });
    function zeroShot(ens = false) {
      const T = prompts(ens).map((t) => project(Wt, t).z);
      let ok = 0; for (const e of evalSet) { const zi = project(Wi, e.x).z; const sc = T.map((t) => LLM.dot(zi, t)); if (LLM.argmax(sc) === e.c) ok++; }
      return ok / evalSet.length;
    }
    function snapshot(step, loss) {
      const ZI = show.map((e) => project(Wi, e.x).z), ZT = show.map((e) => project(Wt, textFeat(e.t)).z);
      const S = ZI.map((a) => ZT.map((b) => LLM.dot(a, b)));
      return { step, loss, S, acc: zeroShot(false) };
    }
    const snaps = [snapshot(0, NaN)];
    const steps = P.steps, every = Math.max(1, Math.round(steps / 30));
    const lr = 0.03, b1 = 0.9, b2 = 0.999;
    let t = 0, lossAvg = null;
    for (let step = 1; step <= steps; step++) {
      // sample a batch; concepts unique while N <= 12, so no false negatives unless N > 12
      const order = CONCEPTS.map((_, i) => i).sort(() => R.next() - 0.5);
      const batch = Array.from({ length: P.N }, (_, k) => { const c = k < CONCEPTS.length ? order[k] : Math.floor(R.next() * CONCEPTS.length); return { c, x: imageFeat(c, R, P.noise), tf: textFeat(capOf(c, Math.floor(R.next() * TEMPL.length))) }; });
      const PI = batch.map((b) => project(Wi, b.x)), PT = batch.map((b) => project(Wt, b.tf));
      const N = batch.length;
      const L = PI.map((a) => PT.map((b) => s * LLM.dot(a.z, b.z) + (P.loss === "siglip" ? bias : 0)));
      const G = L.map((r) => r.map(() => 0));
      let loss = 0, gb = 0;
      if (P.loss === "clip") {
        for (let i = 0; i < N; i++) { const p = LLM.softmax(L[i]); loss -= Math.log(p[i] + 1e-12) / (2 * N); for (let j = 0; j < N; j++) G[i][j] += (p[j] - (i === j ? 1 : 0)) / (2 * N); }
        for (let j = 0; j < N; j++) { const p = LLM.softmax(L.map((r) => r[j])); loss -= Math.log(p[j] + 1e-12) / (2 * N); for (let i = 0; i < N; i++) G[i][j] += (p[i] - (i === j ? 1 : 0)) / (2 * N); }
      } else {
        for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const y = i === j ? 1 : -1; const sg = 1 / (1 + Math.exp(-y * L[i][j])); loss -= Math.log(sg + 1e-12) / N; const g = (-y * (1 - sg)) / N; G[i][j] = g; gb += g; }
      }
      // back-prop through z = u/|u| and u = W^T x
      const gZI = PI.map(() => new Array(K).fill(0)), gZT = PT.map(() => new Array(K).fill(0));
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const g = G[i][j] * s; for (let k = 0; k < K; k++) { gZI[i][k] += g * PT[j].z[k]; gZT[j][k] += g * PI[i].z[k]; } }
      const gradW = (W, Ps, gZ, X) => { const gW = W.map((r) => r.map(() => 0)); Ps.forEach((p, n) => { const zg = LLM.dot(p.z, gZ[n]); const gu = gZ[n].map((g, k) => (g - p.z[k] * zg) / p.n); for (let i = 0; i < W.length; i++) for (let k = 0; k < K; k++) gW[i][k] += X[n][i] * gu[k]; }); return gW; };
      const gWi = gradW(Wi, PI, gZI, batch.map((b) => b.x)), gWt = gradW(Wt, PT, gZT, batch.map((b) => b.tf));
      t++;
      const upd = (W, A, gW) => { for (let i = 0; i < W.length; i++) for (let k = 0; k < K; k++) { const g = gW[i][k]; A.m[i][k] = b1 * A.m[i][k] + (1 - b1) * g; A.v[i][k] = b2 * A.v[i][k] + (1 - b2) * g * g; W[i][k] -= (lr * (A.m[i][k] / (1 - b1 ** t))) / (Math.sqrt(A.v[i][k] / (1 - b2 ** t)) + 1e-8); } };
      upd(Wi, Ai, gWi); upd(Wt, At, gWt);
      if (P.loss === "siglip") bias -= 0.05 * gb;
      lossAvg = lossAvg == null ? loss : 0.9 * lossAvg + 0.1 * loss;
      if (step % every === 0 || step === steps) snaps.push(snapshot(step, lossAvg));
    }
    // final zero-shot demo on one held-out image
    const demoIdx = [3, 22, 41, 60].map((i) => evalSet[i % evalSet.length]);
    const T1 = prompts(false).map((t) => project(Wt, t).z), TE = prompts(true).map((t) => project(Wt, t).z);
    const demo = demoIdx.map((e) => { const zi = project(Wi, e.x).z; return { c: e.c, single: LLM.softmax(T1.map((t) => s * LLM.dot(zi, t))), ens: LLM.softmax(TE.map((t) => s * LLM.dot(zi, t))) }; });
    return { snaps, show, demo, accEns: zeroShot(true), acc: zeroShot(false), bias };
  }

  function buildFrames(P, res) {
    const frames = [];
    const sn = res.snaps;
    frames.push({ phase: "setup", major: true, title: `A batch of ${P.N} (image, caption) pairs`, text: "Two encoders, one per modality, each followed by a projection into a shared space. The only supervision: which caption belongs to which image in this batch. Nothing says what a “cat” is.", tex: "z^I_i=\\frac{f_I(x_i)W_I}{\\lVert\\cdot\\rVert},\\quad z^T_j=\\frac{f_T(t_j)W_T}{\\lVert\\cdot\\rVert}", st: { snap: 0, view: "mx" }, m: { loss: null, acc: sn[0].acc } });
    sn.forEach((s, k) => {
      if (k === 0) return;
      frames.push({ phase: "train", major: k === 1, title: `Step ${s.step}: ${P.loss === "clip" ? "InfoNCE" : "sigmoid"} loss ${fmt(s.loss, 3)} · zero-shot accuracy ${(s.acc * 100).toFixed(0)}%`, text: P.loss === "clip" ? "Each row is a softmax over captions (image → text), each column a softmax over images (text → image). Matching pairs are pulled together, the other N−1 in the batch pushed apart, so the diagonal brightens." : "SigLIP treats every cell as an independent binary question: is this a matching pair? No softmax across the batch, so no global normalisation is needed when sharding huge batches across devices.", tex: P.loss === "clip" ? "\\mathcal L=-\\tfrac{1}{2N}\\sum_i\\Big[\\log\\tfrac{e^{s\\,z^I_i\\cdot z^T_i}}{\\sum_j e^{s\\,z^I_i\\cdot z^T_j}}+\\log\\tfrac{e^{s\\,z^I_i\\cdot z^T_i}}{\\sum_j e^{s\\,z^I_j\\cdot z^T_i}}\\Big]" : "\\mathcal L=-\\tfrac1N\\sum_{i,j}\\log\\sigma\\big(y_{ij}(s\\,z^I_i\\cdot z^T_j+b)\\big)", st: { snap: k, view: "mx" }, m: { loss: s.loss, acc: s.acc } });
    });
    const last = sn.length - 1;
    res.demo.forEach((d, k) => frames.push({ phase: "zeroshot", major: k === 0, title: `Zero-shot: which prompt matches this unseen ${CONCEPTS[d.c][1]} image?`, text: k === 0 ? "No classifier was trained. Build one from text: embed “a photo of a {class}” for each class name and pick the most similar. New classes cost nothing but a string." : `Predicted “${CONCEPTS[LLM.argmax(d.single)][0]}” (${(Math.max(...d.single) * 100).toFixed(0)}%); truth “${CONCEPTS[d.c][0]}”.`, tex: "\\hat y=\\arg\\max_c\\ z^I\\cdot z^T(\\text{“a photo of a }c\\text{”})", st: { snap: last, view: "zs", d: k }, m: { loss: sn[last].loss, acc: sn[last].acc } }));
    frames.push({ phase: "zeroshot", title: `Prompt ensembling: ${(res.acc * 100).toFixed(0)}% → ${(res.accEns * 100).toFixed(0)}% zero-shot accuracy`, text: `Average the text embeddings of ${TEMPL.length} templates per class (“a blurry picture of a…”, “my … today”, …). The CLIP paper used 80 templates and gained several points on ImageNet. Held-out set: ${CONCEPTS.length * 6} images.`, tex: "z^T_c=\\operatorname{normalize}\\Big(\\tfrac1M\\sum_m z^T(\\text{template}_m(c))\\Big)", st: { snap: last, view: "zs", d: 0, ens: true }, m: { loss: sn[last].loss, acc: res.accEns } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "clip", fps: 3, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("retrain", "retrain", true),
      side: [
        { title: "contrastive training", html: ui.select("loss", "loss", [["clip", "CLIP: softmax InfoNCE"], ["siglip", "SigLIP: pairwise sigmoid"]], "clip") + ui.range("N", "batch size N", 4, 16, 1, 8) + ui.select("tau", "temperature τ", [[0.03, "0.03"], [0.07, "0.07 (CLIP init)"], [0.2, "0.2"], [1, "1.0"]], 0.07) + ui.range("noise", "image noise", 0.05, 1.2, 0.05, 0.35) + ui.range("steps", "steps", 50, 600, 50, 300) },
      ],
      phases: { setup: { label: "batch", color: 6 }, train: { label: "training", color: 0 }, zeroshot: { label: "zero-shot", color: 3 } },
      panels: [{ id: "cap", title: "what the matrix shows", html: `<div data-r="cap" style="font-size:12px"></div>` }],
      charts: [{ id: "c", title: "loss & held-out zero-shot accuracy", series: [{ key: "loss", label: "loss (smoothed)", color: col(1) }, { key: "acc", label: "zero-shot acc", color: col(2) }] }],
      onFrame: render,
    });
    let res = null;
    const P = () => ({ loss: lab.val("loss"), N: lab.val("N"), tau: +lab.val("tau"), noise: lab.val("noise"), steps: lab.val("steps"), seed: 11 });
    function rebuild(at = "start") { const p = P(); res = train(p); lab.load(buildFrames(p, res), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, sn = res.snaps[st.snap], el = lab.R("st"), p = P();
      if (st.view === "mx") {
        el.innerHTML = `<div class="sub-cap">cosine similarity z<sup>I</sup>·z<sup>T</sup> for a fixed display batch · rows = images, columns = captions · diagonal = true pairs</div><div style="display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap"><div data-r="m" style="flex:0 0 auto"></div><div data-r="caps" style="display:flex;flex-direction:column;gap:4px;font-size:12px;min-width:200px"></div></div>`;
        Lab.matrix(lab.R("m"), { cell: 38, labelW: 78, labelH: 20, showValues: true, fmtv: (v) => v.toFixed(2) }).set(sn.S, { rowL: res.show.map((e) => `${CONCEPTS[e.c][1]} ${CONCEPTS[e.c][0]}`), colL: res.show.map((e, j) => `T${j + 1}`), range: [-1, 1], hl: { cells: res.show.map((_, i) => [i, i]) } });
        lab.R("caps").innerHTML = `<div class="sub-cap">captions</div>` + res.show.map((e, j) => `<div><span class="tk tk-c${j % 7} mono">T${j + 1}</span> ${esc(e.t)}</div>`).join("");
        const diag = sn.S.reduce((s, r, i) => s + r[i], 0) / sn.S.length, off = sn.S.reduce((s, r, i) => s + r.reduce((a, v, j) => a + (i === j ? 0 : v), 0), 0) / (sn.S.length * (sn.S.length - 1));
        lab.readout(`<div class="kv"><span>step</span><b>${sn.step}</b><span>mean diagonal cos</span><b>${fmt(diag, 3)}</b><span>mean off-diagonal cos</span><b>${fmt(off, 3)}</b><span>zero-shot acc (held-out)</span><b>${(sn.acc * 100).toFixed(0)}%</b><span>logit scale 1/τ</span><b>${fmt(1 / p.tau, 1)}</b></div>`);
      } else {
        const d = res.demo[st.d], probs = st.ens ? d.ens : d.single;
        const items = CONCEPTS.map(([c, e], i) => ({ l: `${e} ${c}`, v: probs[i], on: i === d.c })).sort((a, b) => b.v - a.v).slice(0, 8);
        el.innerHTML = `<div style="display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap"><div class="box" style="text-align:center;min-width:120px"><h5>unseen image</h5><div style="font-size:64px;line-height:1.1">${CONCEPTS[d.c][1]}</div><div class="dimtxt mono" style="font-size:11px">true: ${CONCEPTS[d.c][0]}</div></div><div style="flex:1;min-width:260px"><div class="sub-cap">softmax over prompts “a photo of a {class}” ${st.ens ? "(ensemble of " + TEMPL.length + " templates)" : "(single template)"}</div>${LLM.pbars(items, { max: Math.max(...probs), w: 200 })}</div></div>`;
        lab.readout(`<div class="kv"><span>zero-shot acc, 1 template</span><b>${(res.acc * 100).toFixed(0)}%</b><span>zero-shot acc, ensemble</span><b>${(res.accEns * 100).toFixed(0)}%</b><span>chance</span><b>${(100 / CONCEPTS.length).toFixed(0)}%</b></div>`);
      }
      lab.R("cap").innerHTML = `<p style="margin:0 0 6px">Images here are synthetic ${DI}-number feature vectors (a hidden random mixing of each concept, plus noise), standing in for a ViT's output; captions are embedded with the toy text encoder. The two ${K}-dimensional projections are really trained, in your browser, with ${p.loss === "clip" ? "the symmetric InfoNCE loss" : "the SigLIP sigmoid loss"}.</p><p style="margin:0">${p.N > CONCEPTS.length ? `<b>N = ${p.N} > ${CONCEPTS.length} concepts</b>: batches now contain duplicate concepts that the loss wrongly treats as negatives (false negatives), a real issue in web-scale data.` : "Try τ = 1.0: the logits are too flat and learning slows. Try τ = 0.03: sharp, but noisier."}</p>`;
    }
    lab.watch(["loss", "N", "tau", "noise", "steps"], () => rebuild());
    lab.q('[data-b="retrain"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("clip", {
    traits: { stage: "training", year: "2021", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Symmetric InfoNCE (CLIP)", tex: "\\mathcal L=\\tfrac12\\big[\\text{CE}(sZ_IZ_T^\\top,\\ I)+\\text{CE}(sZ_TZ_I^\\top,\\ I)\\big]" },
      { name: "Sigmoid loss (SigLIP)", tex: "\\mathcal L=-\\tfrac1N\\sum_{i,j}\\log\\sigma\\big(y_{ij}(s\\,z^I_i\\!\\cdot z^T_j+b)\\big),\\ y_{ij}=\\pm1" },
      { name: "Zero-shot classifier", tex: "p(c\\mid x)=\\operatorname{softmax}_c\\big(s\\,z^I(x)\\cdot z^T(\\text{prompt}_c)\\big)" },
      { name: "Learnable temperature", tex: "s=e^{t},\\ t\\ \\text{learned (CLIP init } 1/0.07)" },
    ],
    complexity: { train: "O(N^2k)\\ \\text{similarities per batch + encoders}", predict: "O(C)\\ \\text{dot products for }C\\text{ classes}", memory: "O(N^2)\\ \\text{logits (CLIP all-gathers embeddings)}", note: "Contrastive learning wants very large batches (CLIP used 32,768) because each batch supplies the negatives. SigLIP's per-pair loss avoids the global softmax, making huge batches cheaper." },
    history: [
      { year: "2018", text: "<b>van den Oord et al.</b>: InfoNCE / contrastive predictive coding." },
      { year: "2020", text: "<b>SimCLR</b>, <b>MoCo</b>: contrastive self-supervised vision." },
      { year: "2021", text: "<b>Radford et al.</b>: CLIP, trained on 400M web image-text pairs; zero-shot ImageNet competitive with a supervised ResNet-50. <b>ALIGN</b> (Google) with 1.8B noisy pairs." },
      { year: "2022", text: "<b>LAION-5B</b> and <b>OpenCLIP</b> make open reproduction possible; CLIP text encoders condition Stable Diffusion." },
      { year: "2023", text: "<b>Zhai et al.</b>: SigLIP (sigmoid loss)." },
      { year: "2025", text: "<b>SigLIP 2</b>: multilingual, dense features, native aspect ratio; widely used as a VLM vision encoder." },
    ],
    libraries: [["open_clip", "model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')"], ["transformers", "CLIPModel / SiglipModel.from_pretrained(...); model.get_image_features(...)"], ["sentence-transformers", "SentenceTransformer('clip-ViT-B-32')  # text & image search"]],
    related: [{ id: "vit", why: "the image encoder" }, { id: "embeddings", why: "shared vector spaces" }, { id: "vlm", why: "CLIP-family encoders feed VLMs" }, { id: "advanced-rag", why: "multimodal retrieval" }, { id: "diffusion", why: "text conditioning for image generation" }, { id: "softmax-ce", why: "InfoNCE is cross-entropy over the batch" }],
  });

  MLApp.register({
    id: "clip",
    name: "CLIP & Contrastive Image-Text Learning",
    category: "Multimodal Models",
    tagline: "align images and captions in one space",
    description: "Train a tiny two-tower CLIP in your browser: watch the image-caption similarity matrix light up along its diagonal under the InfoNCE (or SigLIP sigmoid) loss, then classify unseen images zero-shot from text prompts and see prompt ensembling help.",
    info: {
      type: "Self-supervised multimodal representation learning - contrastive alignment of image and text encoders.",
      scenario: "Zero-shot image classification, text-to-image and image-to-text search, multimodal RAG, and the vision encoders and text conditioners of generative models.",
      inputs: "Large sets of (image, caption) pairs scraped from the web.",
      output: "An image encoder and a text encoder whose normalised embeddings are comparable by dot product.",
      intuition: {
        definition: "Show the model a batch of images and their captions, shuffled. Its job is to match them up. To score high, both encoders must map an image and a description of it to nearby points, and unrelated pairs far apart. Do this across hundreds of millions of pairs and the shared space captures visual concepts named in language.",
        steps: ["Encode N images and N captions.", "Project and L2-normalise into a shared space.", "Compute the N×N similarity matrix (scaled by 1/τ).", "Cross-entropy toward the diagonal, in both directions.", "At test time, compare an image with text prompts for each class."],
        applications: ["Zero-shot classification", "Semantic image search", "Content moderation and tagging", "Vision encoder for VLMs", "Text encoder for diffusion models"],
      },
      math: [
        { title: "Similarity", formula: "S_ij = (z^I_i · z^T_j) / τ", note: "Cosine because embeddings are unit length." },
        { title: "Loss", formula: "(CE_rows(S, I) + CE_cols(S, I)) / 2", note: "Diagonal entries are the labels." },
        { title: "Negatives", formula: "N − 1 per example", note: "Bigger batch, harder task, better embeddings." },
      ],
      pipeline: [{ label: "image / text batch" }, { label: "two encoders" }, { label: "project + normalise" }, { label: "N×N similarity" }, { label: "contrastive loss", accent: "green" }],
      assumptions: [{ name: "Captions describe images", why: "Web alt-text is noisy.", check: "Filter by CLIP score or curated data (DataComp, MetaCLIP)." }, { name: "No duplicate positives in a batch", why: "Duplicates become false negatives.", check: "Deduplicate; use soft targets." }],
      hyperparameters: [{ name: "batch size", range: "4k - 64k", increasing: "More negatives, better alignment, more memory.", strategy: "As large as you can shard." }, { name: "temperature τ", range: "learned, ~0.01", increasing: "Smoother similarity distribution.", strategy: "Learn it (log-parameterised), clip at 100× scale." }],
      metrics: ["Zero-shot ImageNet accuracy", "Image-text retrieval recall@k (COCO, Flickr30k)", "Linear-probe accuracy"],
      typicalUses: ["Embeddings for search", "Zero-shot tagging"],
      diagnostics: ["Zero-shot poor on niche domains → fine-tune or use domain prompts.", "Counting, spatial relations and negation weak → known CLIP limitations (bag-of-words-like text side)."],
      advantages: ["Open-vocabulary: new classes are just text", "Uses free web supervision", "One space for search in both directions"],
      limitations: [{ name: "Weak compositionality", note: "‘horse riding astronaut’ vs ‘astronaut riding horse’", fix: "hard negatives, captioning objectives (CoCa), VLMs" }, { name: "Web biases", note: "", fix: "data curation and audits" }],
      pitfalls: [{ problem: "Comparing un-normalised embeddings", solution: "L2-normalise both sides; use cosine." }, { problem: "Single bare-label prompts (‘cat’)", solution: "Use templates like “a photo of a {c}” and ensemble them." }],
      workedExample: {
        setup: "Batch of 3: (cat img, “a cat”), (car img, “a car”), (pizza img, “a pizza”); τ = 0.1. Cosines for the cat image row: 0.30, 0.05, 0.02.",
        steps: ["Scaled logits: 3.0, 0.5, 0.2.", "Softmax: e³ / (e³ + e^0.5 + e^0.2) = 20.1 / (20.1 + 1.65 + 1.22) ≈ 0.875.", "Row loss −log 0.875 ≈ 0.13; average with the column losses over the batch."],
        result: "The cat-image row already prefers “a cat” with p ≈ 0.875",
      },
      quickRef: [{ name: "Loss", formula: "symmetric CE on sZ_IZ_Tᵀ" }, { name: "SigLIP", formula: "pairwise log σ" }, { name: "Zero-shot", formula: "argmax_c z^I·z^T_c" }],
      code: `import torch, torch.nn.functional as F
zi = F.normalize(img_enc(images) @ W_i, dim=-1)     # (N, k)
zt = F.normalize(txt_enc(texts) @ W_t, dim=-1)       # (N, k)
logits = logit_scale.exp() * zi @ zt.T               # (N, N)
labels = torch.arange(N)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
# SigLIP: y = 2*eye(N) - 1;  loss = -F.logsigmoid(y * (logits + b)).sum() / N`,
      whyChain: [
        { q: "Why does contrastive learning need big batches?", a: "Negatives come from the batch. With 8 items, telling a cat from 7 random things is easy; with 32k, the model must separate cats from lynxes and cat-shaped cushions, which forces finer features." },
        { q: "Why does zero-shot classification work at all?", a: "Class names are text, and text is one of the two towers. If the space aligns images with descriptions, a description of a class is a usable class prototype." },
      ],
    },
    mount,
  });
})();
