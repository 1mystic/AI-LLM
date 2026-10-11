(() => {
  const { ui, col, fmt, esc } = Lab;
  const NAMES = "emma olivia ava isabella sophia mia amelia harper evelyn abigail emily ella elizabeth camila luna sofia avery mila aria scarlett penelope layla chloe victoria madison eleanor grace nora riley zoey hannah hazel lily ellie violet lillian zoe stella aurora natalie emilia everly leah aubrey willow addison lucy audrey bella nova brooklyn paisley savannah claire skylar isla genesis naomi elena caroline eliana anna maya valentina ruby kennedy ivy ariana aaliyah cora madelyn alice kinsley hailey gabriella allison gianna serenity samantha sarah autumn quinn eva piper sophie sadie delilah josephine nevaeh adeline arya emery lydia clara vivian madeline peyton julia rylee liam noah oliver elijah james william benjamin lucas henry theodore jack levi alexander jackson mateo daniel michael mason sebastian ethan logan owen samuel jacob asher aiden john joseph wyatt david leo luke julian hudson grayson matthew ezra gabriel carter isaac jayden luca anthony dylan lincoln thomas maverick elias josiah charles caleb christopher ezekiel miles jaxon isaiah andrew joshua nathan nolan adrian cameron santiago eli aaron ryan angel cooper waylon easton kai christian landon colton roman axel brooks jonathan robert jameson ian everett greyson wesley jeremiah hunter leonardo jordan jose bennett silas nicholas parker beau weston austin connor carson dominic xavier jaxson jace emmett adam declan rowan micah kayden gael river ryder kingston damian sawyer luka evan vincent legend myles harrison august bryson amir giovanni chase diego milo jasper walker jason brayden cole nathaniel george lorenzo zion luis archer enzo jonah thiago theo ayden zachary calvin braxton ashton rhett atlas jude bentley carlos ryker adriel arthur ace tyler jayce max elliot graham kaiden maxwell juan dean matteo malachi ivan elliott jesus emiliano messiah gavin maddox camden hayden leon antonio justin tucker brandon kevin judah finn king brody xander nicolas charlie arjun aarav vivaan aditya ishaan rohan ananya diya saanvi aadhya kavya priya riya neha anika meera".split(" ");
  const CH = [".", ..."abcdefghijklmnopqrstuvwxyz"];
  const ix = (c) => CH.indexOf(c);
  function dataset(block) {
    const X = [], Y = [];
    for (const w of NAMES) { let ctx = Array(block).fill(0); for (const c of w + ".") { X.push(ctx.slice()); Y.push(ix(c)); ctx = ctx.slice(1).concat(ix(c)); } }
    return { X, Y };
  }
  function init(P) {
    const R = LLM.rng(P.seed), V = CH.length, E = P.emb, H = P.hidden, I = E * P.block;
    const r = (a, b, s) => Array.from({ length: a }, () => Array.from({ length: b }, () => R.randn() * s));
    return { C: r(V, E, 1), W1: r(I, H, 1 / Math.sqrt(I)), b1: new Array(H).fill(0), W2: r(H, V, 0.1 / Math.sqrt(H)), b2: new Array(V).fill(0) };
  }
  function fwd(M, ctx) {
    const x = ctx.flatMap((c) => M.C[c]);
    const H = M.b1.length, V = M.b2.length;
    const pre = new Array(H).fill(0);
    for (let j = 0; j < H; j++) { let s = M.b1[j]; for (let i = 0; i < x.length; i++) s += x[i] * M.W1[i][j]; pre[j] = s; }
    const h = pre.map(Math.tanh);
    const z = new Array(V).fill(0);
    for (let k = 0; k < V; k++) { let s = M.b2[k]; for (let j = 0; j < H; j++) s += h[j] * M.W2[j][k]; z[k] = s; }
    return { x, pre, h, z, p: LLM.softmax(z) };
  }
  function train(P) {
    const M = init(P);
    const D = dataset(P.block);
    const R = LLM.rng(P.seed + 99);
    const n = D.X.length, idx = D.X.map((_, i) => i).sort(() => R.next() - 0.5);
    const nVal = Math.floor(n * 0.1), val = idx.slice(0, nVal), tr = idx.slice(nVal);
    const snaps = [];
    const evalLoss = (ids) => { let L = 0; for (const i of ids) L -= Math.log(Math.max(fwd(M, D.X[i]).p[D.Y[i]], 1e-12)); return L / ids.length; };
    const clone = () => JSON.parse(JSON.stringify(M));
    const ck = new Set(Lab.checkpoints(P.steps, 26));
    const B = 32, V = CH.length;
    for (let s = 0; s <= P.steps; s++) {
      if (ck.has(s)) snaps.push({ s, M: clone(), train: evalLoss(tr.slice(0, 600)), val: evalLoss(val) });
      if (s === P.steps) break;
      const lr = P.lr * (s > P.steps * 0.75 ? 0.1 : 1);
      const g = { C: M.C.map((r) => r.map(() => 0)), W1: M.W1.map((r) => r.map(() => 0)), b1: M.b1.map(() => 0), W2: M.W2.map((r) => r.map(() => 0)), b2: M.b2.map(() => 0) };
      for (let b = 0; b < B; b++) {
        const i = tr[Math.floor(R.next() * tr.length)];
        const f = fwd(M, D.X[i]);
        const dz = f.p.slice(); dz[D.Y[i]] -= 1;
        const dh = new Array(f.h.length).fill(0);
        for (let j = 0; j < f.h.length; j++) { for (let k = 0; k < V; k++) { g.W2[j][k] += f.h[j] * dz[k]; dh[j] += M.W2[j][k] * dz[k]; } }
        for (let k = 0; k < V; k++) g.b2[k] += dz[k];
        const dpre = dh.map((v, j) => v * (1 - f.h[j] * f.h[j]));
        const dx = new Array(f.x.length).fill(0);
        for (let ii = 0; ii < f.x.length; ii++) for (let j = 0; j < dpre.length; j++) { g.W1[ii][j] += f.x[ii] * dpre[j]; dx[ii] += M.W1[ii][j] * dpre[j]; }
        for (let j = 0; j < dpre.length; j++) g.b1[j] += dpre[j];
        D.X[i].forEach((c, t) => { for (let e = 0; e < P.emb; e++) g.C[c][e] += dx[t * P.emb + e]; });
      }
      const upd = (A, G) => { for (let a = 0; a < A.length; a++) { if (Array.isArray(A[a])) for (let b = 0; b < A[a].length; b++) A[a][b] -= (lr * G[a][b]) / B; else A[a] -= (lr * G[a]) / B; } };
      upd(M.C, g.C); upd(M.W1, g.W1); upd(M.b1, g.b1); upd(M.W2, g.W2); upd(M.b2, g.b2);
    }
    return { snaps, D, val };
  }
  function sample(M, block, seed, k = 6) {
    const R = LLM.rng(seed), out = [];
    for (let s = 0; s < k; s++) {
      let ctx = Array(block).fill(0), w = "";
      for (let t = 0; t < 14; t++) { const p = fwd(M, ctx).p; let u = R.next(), c = 0; for (; c < p.length - 1; c++) { u -= p[c]; if (u <= 0) break; } if (c === 0) break; w += CH[c]; ctx = ctx.slice(1).concat(c); }
      out.push(w || "(empty)");
    }
    return out;
  }
  function buildFrames(T, P) {
    const frames = [];
    const ex = "emma.";
    const M0 = T.snaps[T.snaps.length - 1].M;
    const ctx = [0, ...[..."emm"].map(ix)].slice(-P.block);
    const f = fwd(M0, ctx);
    const V = CH.length, I = P.emb * P.block;
    const nParams = V * P.emb + I * P.hidden + P.hidden + P.hidden * V + V;
    frames.push({ phase: "data", major: true, title: `${NAMES.length} names → ${T.D.X.length} (context, next-character) examples`, text: `Each name is padded with “.” (start/end). With a context of ${P.block} characters, “emma” yields examples like “${".".repeat(P.block)}”→e, “${(".".repeat(P.block) + "e").slice(-P.block)}”→m, …, “${(".".repeat(P.block) + "emma").slice(-P.block)}”→“.”. Vocabulary: 27 characters, so a uniform guess has loss ln 27 = 3.30.`, tex: "\\mathcal D=\\{(c_{t-k:t-1},\\,c_t)\\}", st: { s: T.snaps.length - 1, v: "arch", a: [] } });
    frames.push({ phase: "arch", arch: ["in", "emb"], title: "1 · Look up an embedding for each context character", text: `Every character has a learned ${P.emb}-dimensional vector (matrix C). Unlike counts, similar characters can share statistics through similar vectors.`, tex: "x=[C_{c_{t-3}};\\,C_{c_{t-2}};\\,C_{c_{t-1}}]\\in\\mathbb R^{k\\,d}", st: { s: T.snaps.length - 1, v: "arch", a: ["in", "emb"], f } });
    frames.push({ phase: "arch", arch: ["emb", "hid"], title: `2 · Hidden layer: ${P.hidden} tanh units`, text: "Concatenate the vectors and pass them through a non-linear layer. This is Bengio et al.'s 2003 neural probabilistic language model.", tex: "h=\\tanh(xW_1+b_1)", st: { s: T.snaps.length - 1, v: "arch", a: ["emb", "hid"], f } });
    frames.push({ phase: "arch", arch: ["hid", "out"], title: "3 · Logits and softmax over the 27 characters", text: `After training, given “${ctx.map((c) => CH[c]).join("")}” the model puts ${(f.p[ix("a")] * 100).toFixed(0)}% on “a” (emma) and spreads the rest over other plausible continuations.`, tex: "p=\\operatorname{softmax}(hW_2+b_2)", st: { s: T.snaps.length - 1, v: "arch", a: ["hid", "out"], f } });
    T.snaps.forEach((sn, i) => frames.push({ phase: "train", major: i === 0, title: `Step ${sn.s}: train ${fmt(sn.train, 3)} · val ${fmt(sn.val, 3)} nats (ppl ${fmt(Math.exp(sn.val), 1)})`, text: i === 0 ? "Random initialisation: loss ≈ ln 27 and samples are noise. Now minimise next-character cross-entropy with mini-batch SGD." : sn.val > 2.6 ? "The model first learns character frequencies (vowels, common letters, ending with “.”)." : sn.val > 2.3 ? "Then local structure: which letters follow which, typical endings like -a, -n, -ah." : "Samples now look like plausible names the model has never seen. Watch the validation loss: if it rises while training loss falls, the model is memorising.", tex: "\\mathcal L=-\\frac1B\\sum_{b}\\log p_\\theta(c_t^{(b)}\\mid c_{t-k:t-1}^{(b)})", st: { s: i, v: "train" }, m: { train: sn.train, val: sn.val } }));
    return { frames, nParams };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "nlm", fps: 2, plane: false,
      stageHTML: `<div class="html-stage"><div class="g2"><div><div class="sub-cap">samples from the model at this step</div><div data-r="samples"></div><div class="sub-cap" style="margin-top:12px">next-character distribution</div><div data-r="dist"></div></div><div><div class="sub-cap">character embeddings (2-D PCA)</div><svg data-r="emb" viewBox="0 0 320 260" style="width:100%;height:auto"></svg></div></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "model", html: ui.range("block", "context length (chars)", 1, 5, 1, 3) + ui.range("emb", "embedding dimension", 2, 10, 1, 6) + ui.range("hidden", "hidden units", 8, 64, 8, 32) },
        { title: "training", html: ui.range("steps", "SGD steps", 200, 3000, 100, 1500) + ui.range("lr", "learning rate", 0.05, 1, 0.05, 0.4) + ui.range("seed", "seed", 1, 20, 1, 2) + `<div class="field"><label>probe context</label><input type="text" data-k="probe" value="emm" maxlength="5" /></div>` },
      ],
      arch: { w: 380, h: 110, nodes: [{ id: "in", label: "context", sub: "k chars", x: 40, y: 55, w: 62, kind: "data" }, { id: "emb", label: "C lookup", sub: "k × d", x: 132, y: 55, kind: "param" }, { id: "hid", label: "tanh", sub: "H units", x: 226, y: 55, w: 66, kind: "op" }, { id: "out", label: "softmax", sub: "27 chars", x: 324, y: 55, kind: "out" }], edges: [{ from: "in", to: "emb" }, { from: "emb", to: "hid" }, { from: "hid", to: "out" }] },
      phases: { data: { label: "data", color: 0 }, arch: { label: "forward pass", color: 4 }, train: { label: "training", color: 2 } },
      charts: [{ id: "loss", title: "loss (nats per character)", series: [{ key: "train", label: "train", color: col(0) }, { key: "val", label: "validation", color: col(1) }] }],
      onFrame: render,
    });
    let T = null, B = null;
    const P = () => ({ block: lab.val("block"), emb: lab.val("emb"), hidden: lab.val("hidden"), steps: lab.val("steps"), lr: lab.val("lr"), seed: lab.val("seed") });
    function rebuild(at = "start") { T = train(P()); B = buildFrames(T, P()); lab.load(B.frames, { at, play: at === "start" }); }
    function render(f) {
      const sn = T.snaps[f.st.s], M = sn.M, p = P();
      lab.R("samples").innerHTML = `<div class="chip-row">${sample(M, p.block, 7 + f.st.s).map((w) => `<span class="tok${NAMES.includes(w) ? " on" : ""}" title="${NAMES.includes(w) ? "in training set" : "novel"}">${esc(w)}</span>`).join("")}</div><div class="note">highlighted = copied from the training list; others are novel</div>`;
      const probe = ((lab.ctl("probe").value || "").toLowerCase().replace(/[^a-z]/g, ""));
      const ctx = (Array(p.block).fill(0).concat([...probe].map(ix))).slice(-p.block);
      const pr = fwd(M, ctx).p.map((v, i) => ({ l: CH[i] === "." ? "· (end)" : CH[i], v })).sort((a, b) => b.v - a.v).slice(0, 8);
      lab.R("dist").innerHTML = `<div class="sub-cap mono">after “${esc(ctx.map((c) => CH[c]).join(""))}”</div>` + LLM.pbars(pr);
      const pc = LLM.pca2(M.C);
      const svg = d3.select(lab.R("emb")); svg.selectAll("*").remove();
      const xs = pc.points.map((q) => q[0]), ys = pc.points.map((q) => q[1]);
      const x = d3.scaleLinear().domain(d3.extent(xs)).nice().range([20, 300]), y = d3.scaleLinear().domain(d3.extent(ys)).nice().range([240, 20]);
      pc.points.forEach((q, i) => {
        const vowel = "aeiouy".includes(CH[i]);
        svg.append("circle").attr("cx", x(q[0])).attr("cy", y(q[1])).attr("r", 9).attr("fill", CH[i] === "." ? "var(--series-4)" : vowel ? "var(--series-3)" : "var(--series-1)").attr("opacity", 0.3);
        svg.append("text").attr("x", x(q[0])).attr("y", y(q[1]) + 4).attr("text-anchor", "middle").attr("class", "lbl-strong").style("font-size", "11px").text(CH[i]);
      });
      svg.append("text").attr("x", 10).attr("y", 255).attr("class", "lbl").style("font-size", "9px").text("green = vowels · yellow = start/end");
      lab.readout(`<div class="kv"><span>parameters</span><b>${B.nParams}</b><span>examples</span><b>${T.D.X.length}</b><span>train loss</span><b>${fmt(sn.train, 3)}</b><span>val loss</span><b>${fmt(sn.val, 3)}</b><span>uniform baseline</span><b>${fmt(Math.log(27), 3)}</b></div><div class="note">Same recipe as GPT, minus attention: embed, transform, softmax, cross-entropy. Swap the MLP for a transformer and the 3-char window for thousands of tokens.</div>`);
    }
    lab.watch(["block", "emb", "hidden", "steps", "lr", "seed"], () => rebuild("end"));
    lab.ctl("probe").addEventListener("input", () => lab.player.redraw());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("neural-lm", {
    traits: { stage: "model", year: "2003", level: 2, math: 2, prod: 1, trend: false },
    tex: [
      { name: "Bengio et al. (2003)", tex: "p(w_t\\mid w_{t-k:t-1})=\\operatorname{softmax}\\big(\\tanh(xW_1+b_1)W_2+b_2\\big)" },
      { name: "Input", tex: "x=[C(w_{t-k});\\dots;C(w_{t-1})]" },
      { name: "Objective", tex: "\\max_\\theta\\ \\frac1T\\sum_t\\log p_\\theta(w_t\\mid w_{<t})" },
      { name: "Perplexity", tex: "\\mathrm{PPL}=e^{\\mathcal L}" },
    ],
    complexity: { train: "O(k\\,d\\,H+H|V|)\\text{ per example}", predict: "O(k\\,d\\,H+H|V|)", memory: "O(|V|d+kdH+H|V|)", note: "The H×|V| output layer dominated cost for word-level models in 2003, motivating hierarchical softmax and, later, negative sampling (word2vec)." },
    history: [
      { year: "2003", text: "<b>Bengio, Ducharme, Vincent & Jauvin</b>: 'A Neural Probabilistic Language Model'." },
      { year: "2010", text: "<b>Mikolov et al.</b>: recurrent neural network LMs beat n-grams on speech recognition." },
      { year: "2015", text: "<b>Karpathy</b>: 'The Unreasonable Effectiveness of RNNs' (char-RNN)." },
      { year: "2018", text: "<b>Radford et al.</b>: GPT, a transformer LM pre-trained then fine-tuned." },
      { year: "2022", text: "<b>Karpathy</b>'s makemore series reproduces this exact names model as a teaching path to GPT." },
    ],
    libraries: [["PyTorch", "nn.Embedding → nn.Linear → nn.Tanh → nn.Linear; F.cross_entropy"], ["makemore", "github.com/karpathy/makemore", "names dataset, MLP to transformer"]],
    related: [{ id: "ngram", why: "the counting predecessor" }, { id: "transformer-block", why: "the architecture that replaced the MLP" }, { id: "softmax-ce", why: "the training loss" }, { id: "decoding", why: "sampling from the model" }],
  });

  MLApp.register({
    id: "neural-lm",
    name: "Neural Language Model",
    category: "Language Modelling",
    tagline: "embed → MLP → softmax, trained live",
    description: "Train Bengio's 2003 neural language model on ~400 names, character by character, in your browser. Watch the loss fall from ln 27, the samples turn from noise into plausible new names, and the character embeddings separate vowels from consonants.",
    info: {
      type: "Neural language model - a feed-forward network over a fixed window of token embeddings, trained with next-token cross-entropy.",
      scenario: "The bridge between n-grams and transformers. Every modern LLM keeps its three ingredients: learned embeddings, a neural function of the context, and a softmax over the vocabulary trained by maximum likelihood.",
      inputs: "The previous k tokens (here characters).",
      output: "A probability distribution over the next token.",
      intuition: {
        definition: "Replace the count table of an n-gram model with a small neural network. Each context token is mapped to a vector; the network combines the vectors and predicts the next token. Because similar tokens get similar vectors, what the model learns about one context transfers to similar ones, which counting cannot do.",
        steps: ["Build (context, next token) examples from text.", "Embed and concatenate the context.", "Hidden non-linear layer.", "Softmax over the vocabulary.", "Minimise cross-entropy with SGD; sample by repeatedly predicting."],
        applications: ["Historical: speech recognition and MT rescoring", "Teaching the LM recipe", "Tiny on-device character models"],
      },
      math: [
        { title: "Embedding", formula: "x = concat(C[c₁], …, C[c_k])", note: "Shared table C, d values per token." },
        { title: "Hidden", formula: "h = tanh(xW₁ + b₁)", note: "Non-linear mixing of the context." },
        { title: "Output", formula: "p = softmax(hW₂ + b₂)", note: "One logit per vocabulary entry." },
        { title: "Loss", formula: "−log p(next)", note: "Starts at ln|V| = 3.30 for 27 characters." },
      ],
      pipeline: [{ label: "context" }, { label: "embed" }, { label: "concat" }, { label: "tanh layer" }, { label: "softmax", accent: "green" }],
      decisionFunction: { text: "next ∼ softmax(tanh(xW₁ + b₁)W₂ + b₂)", mechanism: "A smooth function of the embeddings: contexts that were never seen still get sensible predictions if their characters resemble seen ones." },
      lossFunction: { text: "L = −(1/B) Σ log p(cₜ | context)", mechanism: "Mini-batch cross-entropy; gradients flow into the output weights, hidden weights and the embedding rows used." },
      assumptions: [{ name: "Fixed context window", why: "Dependencies beyond k tokens are invisible.", check: "Increase k or move to RNNs/transformers." }],
      regularization: [{ name: "Weight decay / dropout", formula: "λ‖θ‖²", note: "Reduces memorisation of the training list." }, { name: "Larger context", formula: "k ↑", note: "More information, more parameters in W₁ (grows linearly with k)." }],
      hyperparameters: [{ name: "context k", range: "1 - 8", increasing: "More information; W₁ grows linearly.", strategy: "3–5 for names." }, { name: "embedding d", range: "2 - 30", increasing: "Richer token features.", strategy: "Small vocabularies need few dims." }, { name: "hidden H", range: "16 - 512", increasing: "Capacity; overfitting risk.", strategy: "Watch the validation loss." }, { name: "learning rate", range: "0.01 - 1", increasing: "Faster, noisier.", strategy: "Decay near the end (done here at 75%)." }],
      metrics: ["Train vs validation loss", "Perplexity", "Fraction of samples copied from training data"],
      typicalUses: ["Teaching", "Small character models"],
      diagnostics: ["Validation loss rising while training falls → overfitting.", "Loss stuck at 3.30 → learning rate too small or broken gradients."],
      advantages: ["Generalises across similar contexts", "Fixed parameter count regardless of corpus size", "Smooth probabilities, no zero-count problem"],
      limitations: [{ name: "Fixed window", note: "no long-range memory", fix: "RNNs, then attention." }, { name: "Position-specific weights", note: "W₁ treats each slot separately", fix: "weight sharing across positions (convolutions, attention)." }],
      pitfalls: [{ problem: "Forgetting the end token", solution: "Without '.', the model never learns when names end." }, { problem: "Evaluating only on training loss", solution: "Hold out 10% to detect memorisation." }],
      workedExample: {
        setup: "Uniform model over 27 characters; a 5-character name plus end token (6 predictions).",
        steps: ["Each prediction has p = 1/27, loss ln 27 = 3.30 nats.", "Total log-likelihood = 6 × −3.30 = −19.8.", "A trained model with mean loss 2.2 nats has perplexity e^2.2 ≈ 9: like choosing among 9 letters instead of 27."],
        result: "PPL 27 → ~9 after training",
      },
      quickRef: [{ name: "Forward", formula: "softmax(tanh(xW₁)W₂)" }, { name: "Baseline", formula: "ln 27 = 3.30" }],
      code: `C = torch.randn(27, 6, requires_grad=True)
W1 = torch.randn(18, 32) / 18**0.5; W2 = torch.randn(32, 27) * 0.1
for p in (W1, W2): p.requires_grad_()
for step in range(1500):
    ix = torch.randint(0, X.shape[0], (32,))
    h = torch.tanh(C[X[ix]].view(32, -1) @ W1)
    loss = F.cross_entropy(h @ W2, Y[ix])
    for p in (C, W1, W2): p.grad = None
    loss.backward()
    for p in (C, W1, W2): p.data -= 0.4 * p.grad`,
      whyChain: [
        { q: "Why does an embedding help compared with counts?", a: "If 'a' and 'e' behave similarly, their vectors become similar, so a context containing one informs predictions for the other. Counting treats every context as unrelated." },
        { q: "What is missing compared with GPT?", a: "A way to use long, variable-length context: the MLP has a fixed window with position-specific weights. Attention lets every position look at every earlier position with shared weights." },
      ],
    },
    mount,
  });
})();
