(() => {
  const { ui, col, fmt, esc } = Lab;
  let LM = null;
  const getLM = () => (LM || (LM = LLM.buildLM(LLM.CORPUS, { k: 0.003 })));
  function filterDist(p, P, prev) {
    const V = p.length;
    let logits = p.map((x) => Math.log(Math.max(x, 1e-12)));
    if (P.rep > 1) prev.forEach((id) => { logits[id] = logits[id] > 0 ? logits[id] / P.rep : logits[id] * P.rep; });
    const T = P.method === "greedy" || P.method === "beam" ? 1 : P.temp;
    let q = LLM.softmax(logits, T);
    const keep = new Array(V).fill(true);
    const order = q.map((v, i) => i).sort((a, b) => q[b] - q[a]);
    if (P.method === "greedy" || P.method === "beam") order.forEach((i, r) => (keep[i] = r === 0 || P.method === "beam"));
    if (P.method === "topk") order.forEach((i, r) => (keep[i] = r < P.k));
    if (P.method === "topp") { let c = 0; order.forEach((i) => { keep[i] = c < P.p; c += q[i]; }); }
    if (P.method === "minp") { const mx = q[order[0]]; order.forEach((i) => (keep[i] = q[i] >= P.minp * mx)); }
    const qs = q.map((v, i) => (keep[i] ? v : 0)); const s = qs.reduce((a, b) => a + b, 0) || 1;
    return { raw: p, temp: q, final: qs.map((v) => v / s), keep, order };
  }
  function sampleFrom(dist, R) { let u = R.next(); for (let i = 0; i < dist.length; i++) { u -= dist[i]; if (u <= 0) return i; } return dist.length - 1; }
  function generate(P, seed, maxLen = 10) {
    const lm = getLM(), R = LLM.rng(seed);
    const ctx = ["<s>", "<s>", ...P.prompt.split(/\s+/).filter(Boolean)];
    const out = [], steps = [];
    for (let t = 0; t < maxLen; t++) {
      let p = lm.dist(ctx);
      if (t < 4) { const e = lm.vocab.indexOf("</s>"); p = p.slice(); p[e] = 0; const z = p.reduce((a, b) => a + b, 0); p = p.map((v) => v / z); } // min_new_tokens = 4
      const prevIds = out.map((w) => lm.vocab.indexOf(w)).filter((i) => i >= 0);
      const F = filterDist(p, P, prevIds);
      const id = P.method === "greedy" ? F.order[0] : sampleFrom(F.final, R);
      const w = lm.vocab[id];
      steps.push({ ctx: ctx.slice(2), F, id, w });
      if (w === "</s>") break;
      out.push(w); ctx.push(w);
    }
    return { out, steps };
  }
  function beam(P, width, maxLen = 8) {
    const lm = getLM();
    let beams = [{ toks: P.prompt.split(/\s+/).filter(Boolean), lp: 0, done: false }];
    const hist = [beams.map((b) => ({ ...b }))];
    for (let t = 0; t < maxLen; t++) {
      const cand = [];
      for (const b of beams) {
        if (b.done) { cand.push(b); continue; }
        const p = lm.dist(["<s>", "<s>", ...b.toks]);
        p.map((v, i) => ({ i, v })).sort((a, c) => c.v - a.v).slice(0, width).forEach(({ i, v }) => cand.push({ toks: b.toks.concat(lm.vocab[i]), lp: b.lp + Math.log(v), done: lm.vocab[i] === "</s>", parent: b }));
      }
      beams = cand.sort((a, c) => c.lp / Math.pow(c.toks.length, P.lenpen) - a.lp / Math.pow(a.toks.length, P.lenpen)).slice(0, width);
      hist.push(beams.map((b) => ({ ...b })));
      if (beams.every((b) => b.done)) break;
    }
    return hist;
  }
  function buildFrames(P) {
    const frames = [];
    const desc = { greedy: "Greedy: always take the most likely token. Deterministic, often repetitive or bland.", temp: `Temperature ${P.temp}: divide logits by T, then sample from the full distribution.`, topk: `Top-k: keep the ${P.k} most likely tokens, renormalise, sample.`, topp: `Top-p (nucleus): keep the smallest set whose probability reaches ${P.p}, renormalise, sample. The set grows when the model is unsure and shrinks when it is confident.`, minp: `Min-p: keep tokens with probability ≥ ${P.minp} × the top token's probability; adapts to confidence like top-p, robust at high temperature.`, beam: `Beam search (width ${P.beams}): keep the ${P.beams} highest-scoring partial sequences at every step.` };
    if (P.method === "beam") {
      const hist = beam(P, P.beams);
      hist.forEach((bs, t) => frames.push({ phase: "beam", major: t === 0, title: t === 0 ? desc.beam : `Beam step ${t}: best “${bs[0].toks.join(" ")}” (log p = ${fmt(bs[0].lp, 2)})`, text: t === 0 ? "Each step expands every beam by its top continuations, then keeps the best overall. Good for tasks with one right answer (translation, ASR); for open-ended chat it produces generic, repetitive text, so LLM chat uses sampling." : `Scores are summed log-probabilities${P.lenpen > 0 ? `, divided by length^${P.lenpen} so longer hypotheses aren't unfairly penalised` : ""}.`, tex: "\\operatorname{score}(y)=\\frac{1}{|y|^{\\alpha}}\\sum_t\\log p(y_t\\mid y_{<t},x)", st: { v: "beam", bs } }));
      return frames;
    }
    const G = generate(P, P.seed);
    frames.push({ phase: "setup", major: true, title: `Prompt “${P.prompt}”: the model gives a distribution over the next token`, text: desc[P.method] + " The language model here is a smoothed trigram model over a tiny corpus, so distributions are real, just small.", tex: "p(x_{t+1}\\mid x_{\\le t})=\\operatorname{softmax}(z/T)", st: { v: "step", s: G.steps[0], show: "raw", out: [] } });
    G.steps.forEach((s, i) => {
      frames.push({ phase: "step", major: i === 0, title: `Step ${i + 1}: after “${s.ctx.slice(-3).join(" ")}” → ${P.method === "greedy" ? "argmax" : "sample"} “${s.w === "</s>" ? "⟨end⟩" : s.w}” (p = ${fmt(s.F.final[s.id], 3)})`, text: `${s.F.keep.filter(Boolean).length} of ${s.F.raw.length} tokens survive the filter; entropy before ${fmt(LLM.entropy(s.F.raw), 2)} → after ${fmt(LLM.entropy(s.F.final), 2)} nats.`, tex: { greedy: "x_{t+1}=\\arg\\max_i p_i", temp: "x\\sim\\operatorname{softmax}(z/T)", topk: "x\\sim p\\,|\\,\\text{top-}k", topp: "x\\sim p\\,|\\,\\min\\{S:\\textstyle\\sum_{i\\in S}p_i\\ge p\\}", minp: "x\\sim p\\,|\\,\\{i:p_i\\ge p_{\\min}\\cdot p_{\\max}\\}" }[P.method], st: { v: "step", s, show: "final", out: G.out.slice(0, i) }, m: { ent: LLM.entropy(s.F.final), pc: s.F.final[s.id] } });
    });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "decode", fps: 1.2, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "strategy", html: ui.select("method", "decoding", [["greedy", "greedy"], ["temp", "temperature sampling"], ["topk", "top-k"], ["topp", "top-p (nucleus)"], ["minp", "min-p"], ["beam", "beam search"]], "topp") + ui.range("temp", "temperature T", 0.1, 2.5, 0.1, 1) + ui.range("k", "k (top-k)", 1, 20, 1, 5) + ui.range("p", "p (top-p)", 0.1, 1, 0.05, 0.9) + ui.range("minp", "min-p", 0.01, 0.5, 0.01, 0.1) + ui.range("beams", "beam width", 1, 5, 1, 3) + ui.range("lenpen", "beam length penalty α", 0, 1.5, 0.1, 0.6) + ui.range("rep", "repetition penalty", 1, 2, 0.05, 1) },
        { title: "prompt", html: ui.select("prompt", "start", [["the cat", "the cat"], ["the king", "the king"], ["the model", "the model"], ["paris is", "paris is"], ["i", "i"]], "the cat") + ui.range("seed", "sampling seed", 1, 50, 1, 7) },
      ],
      phases: { setup: { label: "distribution", color: 0 }, step: { label: "decode", color: 2 }, beam: { label: "beam search", color: 4 } },
      panels: [{ id: "samples", title: "five samples with these settings", sub: "diversity = distinct bigrams / total", html: `<div data-r="samples"></div>` }],
      charts: [{ id: "e", title: "entropy after filtering & chosen-token probability", series: [{ key: "ent", label: "entropy (nats)", color: col(4) }, { key: "pc", label: "p(chosen)", color: col(2) }] }],
      onFrame: render,
    });
    const P = () => ({ method: lab.val("method"), temp: lab.val("temp"), k: lab.val("k"), p: lab.val("p"), minp: lab.val("minp"), beams: lab.val("beams"), lenpen: lab.val("lenpen"), rep: lab.val("rep"), prompt: lab.val("prompt"), seed: lab.val("seed") });
    function samples() {
      const p = P();
      if (p.method === "beam") { lab.R("samples").innerHTML = `<div class="dimtxt">Beam search is deterministic: see the beams on the stage.</div>`; return; }
      const outs = [1, 2, 3, 4, 5].map((k) => generate(p, p.seed * 31 + k).out);
      const bi = new Set(), tot = outs.reduce((s, o) => { o.forEach((w, i) => { if (i) bi.add(o[i - 1] + " " + w); }); return s + Math.max(0, o.length - 1); }, 0);
      lab.R("samples").innerHTML = outs.map((o) => `<div class="mono" style="font-size:12px;margin:3px 0"><span class="dimtxt">${esc(p.prompt)}</span> ${esc(o.join(" "))}</div>`).join("") + `<div class="note">distinct-2 = ${tot ? fmt(bi.size / tot, 2) : "–"}</div>`;
    }
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); samples(); }
    function render(f) {
      const st = f.st, el = lab.R("st"), lm = getLM();
      if (st.v === "beam") {
        el.innerHTML = `<div class="sub-cap">beams (best first)</div><table class="mini-table"><tr><th>#</th><th>hypothesis</th><th>log p</th><th>normalised</th></tr>${st.bs.map((b, i) => `<tr${i === 0 ? ' class="on"' : ""}><td>${i + 1}</td><td class="mono">${esc(b.toks.join(" "))}${b.done ? " ■" : ""}</td><td>${fmt(b.lp, 2)}</td><td>${fmt(b.lp / Math.pow(b.toks.length, P().lenpen), 2)}</td></tr>`).join("")}</table>`;
        lab.readout(`<div class="kv"><span>beam width</span><b>${P().beams}</b><span>forward passes / step</span><b>${P().beams}</b></div>`);
        return;
      }
      const F = st.s.F;
      const top = F.order.slice(0, 12);
      const showFinal = st.show === "final";
      el.innerHTML = `<div class="sub-cap">generated so far</div>${LLM.tokStrip(P().prompt.split(" ").map((t) => ({ t, cls: "dim" })).concat(st.out.map((t) => ({ t }))).concat(showFinal ? [{ t: st.s.w, cls: "on" }] : []))}<div class="g3" style="margin-top:12px"><div><div class="sub-cap">model p (T = 1)</div>${LLM.pbars(top.map((i) => ({ l: lm.vocab[i], v: F.raw[i] })), { w: 80 })}</div><div><div class="sub-cap">after temperature${P().rep > 1 ? " + repetition penalty" : ""}</div>${LLM.pbars(top.map((i) => ({ l: lm.vocab[i], v: F.temp[i] })), { w: 80 })}</div><div><div class="sub-cap">after filter → sampled</div>${LLM.pbars(top.map((i) => ({ l: lm.vocab[i], v: F.final[i], off: !F.keep[i], on: showFinal && i === st.s.id })), { w: 80 })}</div></div>`;
      lab.readout(`<div class="kv"><span>vocabulary</span><b>${lm.vocab.length}</b><span>kept</span><b>${F.keep.filter(Boolean).length}</b><span>entropy (final)</span><b>${fmt(LLM.entropy(F.final), 2)}</b></div>`);
    }
    lab.watch(["method", "temp", "k", "p", "minp", "beams", "lenpen", "rep", "prompt", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("decoding", {
    traits: { stage: "inference", year: "2019", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Temperature", tex: "p_i^{(T)}=\\frac{e^{z_i/T}}{\\sum_je^{z_j/T}}" },
      { name: "Top-p nucleus", tex: "V^{(p)}=\\min\\Big\\{V'\\subseteq V:\\sum_{i\\in V'}p_i\\ge p\\Big\\}" },
      { name: "Min-p", tex: "V'=\\{i:\\ p_i\\ge p_{\\min}\\cdot\\max_jp_j\\}" },
      { name: "Beam score", tex: "\\frac1{|y|^\\alpha}\\sum_t\\log p(y_t\\mid y_{<t})" },
    ],
    complexity: { train: "-", predict: "O(|V|)\\text{ per token (sort: }O(|V|\\log|V|))", memory: "beam: ×width KV caches", note: "Sampling cost is negligible next to the forward pass; beam search multiplies forward passes and KV memory by the beam width." },
    history: [
      { year: "1970s", text: "Beam search in speech recognition (Lowerre's Harpy system, 1976)." },
      { year: "2018", text: "<b>Fan et al.</b>: top-k sampling for story generation." },
      { year: "2019", text: "<b>Holtzman et al.</b>: 'The Curious Case of Neural Text Degeneration', nucleus (top-p) sampling." },
      { year: "2019", text: "<b>Keskar et al.</b> (CTRL): repetition penalty." },
      { year: "2023-24", text: "<b>Nguyen et al.</b>: min-p sampling; constrained decoding for JSON (see Structured Output)." },
    ],
    libraries: [["Hugging Face", "model.generate(do_sample=True, temperature=0.7, top_p=0.9, min_p=0.05, repetition_penalty=1.1)"], ["vLLM", "SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.05)"], ["OpenAI / Anthropic APIs", "temperature, top_p (top_k on Anthropic)"]],
    related: [{ id: "softmax-ce", why: "temperature" }, { id: "speculative-decoding", why: "faster sampling" }, { id: "structured-output", why: "masking tokens" }, { id: "hallucination", why: "sampling and confidence" }],
  });

  MLApp.register({
    id: "decoding",
    name: "Decoding Strategies",
    category: "Inference & Serving",
    tagline: "greedy, temperature, top-k, top-p, min-p, beam",
    description: "Generate text step by step from a real (small) language model and watch each decoding rule reshape the next-token distribution: temperature, top-k, nucleus top-p, min-p, repetition penalty, and beam search with length normalisation. Five parallel samples show the diversity each setting produces.",
    info: {
      type: "Inference algorithm - turning next-token distributions into text.",
      scenario: "Every generation call. Settings trade determinism and accuracy (low temperature) against diversity and creativity (higher temperature, nucleus sampling).",
      inputs: "Next-token logits at each step; decoding parameters.",
      output: "A token sequence.",
      intuition: {
        definition: "The model only gives probabilities. A decoding strategy decides how to pick from them: always the top one, a random draw, a random draw from a trimmed set, or a search over several partial sequences.",
        steps: ["Get logits for the next position.", "Apply penalties and temperature.", "Truncate (top-k / top-p / min-p).", "Renormalise and pick (argmax or sample).", "Append and repeat until stop."],
        applications: ["Chat (T ≈ 0.7, top-p ≈ 0.9)", "Code and maths (T ≈ 0–0.3)", "Creative writing (T ≈ 0.8–1.1)", "Translation/ASR (beam search)", "Self-consistency (many samples)"],
      },
      math: [
        { title: "Greedy", formula: "argmax_i p_i", note: "Locally optimal, globally often not." },
        { title: "Temperature", formula: "softmax(z/T)", note: "T < 1 sharpens, T > 1 flattens." },
        { title: "Top-k", formula: "keep k largest", note: "Fixed set size regardless of confidence." },
        { title: "Top-p", formula: "smallest set with mass ≥ p", note: "Adaptive set size." },
        { title: "Min-p", formula: "p_i ≥ p_min · p_max", note: "Threshold relative to the top token." },
      ],
      pipeline: [{ label: "logits" }, { label: "penalties" }, { label: "÷ T" }, { label: "truncate" }, { label: "sample", accent: "green" }],
      decisionFunction: { text: "x_{t+1} ∼ normalise(filter(softmax(z/T)))", mechanism: "Filtering removes the long tail of unlikely tokens that, sampled occasionally, derail text." },
      assumptions: [{ name: "Model probabilities are meaningful", why: "Calibration affects which truncation works.", check: "Post-RLHF models are often over-confident; adjust T." }],
      regularization: [{ name: "Repetition / frequency / presence penalties", formula: "z_i ↓ for seen tokens", note: "Reduce loops." }, { name: "Typical sampling", formula: "keep tokens near the expected surprisal", note: "Alternative truncation." }, { name: "Contrastive search / decoding", formula: "penalise similarity to context", note: "Less degeneration." }],
      hyperparameters: [{ name: "temperature", range: "0 - 2", increasing: "More diverse, more errors.", strategy: "0–0.3 for factual/code; 0.7–1.0 for chat." }, { name: "top-p", range: "0.8 - 1.0", increasing: "Larger candidate set.", strategy: "0.9–0.95." }, { name: "min-p", range: "0.02 - 0.2", increasing: "Smaller candidate set.", strategy: "0.05–0.1." }, { name: "beam width", range: "1 - 10", increasing: "More search, more compute.", strategy: "4–5 for translation." }],
      metrics: ["Task accuracy at each setting", "Diversity (distinct-n)", "Repetition rate", "Human preference"],
      typicalUses: ["All generation"],
      diagnostics: ["Looping text → raise T or add repetition penalty.", "Incoherent text → lower T or tighten top-p/min-p.", "Different answers every run → expected with sampling; use T = 0 or seeds for reproducibility (note: GPU nondeterminism can still vary)."],
      advantages: ["Cheap control over style", "Adaptive truncation avoids degeneration"],
      limitations: [{ name: "Heuristic", note: "no setting is best for all tasks", fix: "tune per task." }, { name: "Beam search blandness", note: "high-likelihood text is generic", fix: "sampling for open-ended tasks." }],
      pitfalls: [{ problem: "Setting both top-k and top-p aggressively", solution: "They compound; usually set one." }, { problem: "Temperature 0 expecting determinism", solution: "Batching and floating-point non-associativity can still change outputs." }],
      workedExample: {
        setup: "p = (0.5, 0.3, 0.1, 0.06, 0.04).",
        steps: ["Top-k = 2: keep 0.5, 0.3 → (0.625, 0.375).", "Top-p = 0.85: 0.5 + 0.3 = 0.8 < 0.85, add 0.1 → keep three → (0.556, 0.333, 0.111).", "Min-p = 0.15: threshold 0.075 → keep 0.5, 0.3, 0.1 (same as top-p here).", "T = 0.5 before truncation sharpens to ≈ (0.69, 0.25, 0.03, 0.01, 0.01)."],
        result: "Top-p keeps 3 tokens; top-k keeps 2",
      },
      quickRef: [{ name: "Chat", formula: "T 0.7, top-p 0.9" }, { name: "Code", formula: "T 0–0.2" }, { name: "Beam", formula: "score/|y|^α" }],
      code: `out = model.generate(**inputs, max_new_tokens=200, do_sample=True,
                     temperature=0.7, top_p=0.9, repetition_penalty=1.05)
# deterministic
out = model.generate(**inputs, do_sample=False, num_beams=4, length_penalty=0.6)`,
      whyChain: [
        { q: "Why not always use greedy?", a: "Greedy picks locally likely tokens that often lead into repetitive loops and dull text; for open-ended tasks, human-written text is not the most likely sequence." },
        { q: "Why is top-p better than top-k?", a: "The right number of candidates varies: after 'the capital of France is' almost all mass is on one token; after 'I like' it is spread widely. Top-p adapts the set to the model's confidence." },
      ],
    },
    mount,
  });
})();
