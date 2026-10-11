(() => {
  const { ui, col, fmt, esc } = Lab;
  let TGT = null, DRF = null;
  const models = () => { if (!TGT) { TGT = LLM.buildLM(LLM.CORPUS, { order: 3, k: 0.003 }); DRF = LLM.buildLM(LLM.CORPUS, { order: 2, k: 0.03 }); } return { T: TGT, D: DRF }; };
  const sample = (p, R) => { let u = R.next(); for (let i = 0; i < p.length; i++) { u -= p[i]; if (u <= 0) return i; } return p.length - 1; };
  function run(P) {
    const { T, D } = models();
    const V = T.vocab;
    const R = LLM.rng(P.seed);
    const temp = (p) => LLM.softmax(p.map((x) => Math.log(Math.max(x, 1e-12))), P.temp);
    const ctx = ["<s>", "<s>", ...P.prompt.split(" ")];
    const rounds = [];
    let produced = 0, passes = 0;
    while (produced < P.len && rounds.length < 30) {
      const draft = [], qs = [];
      const c2 = ctx.slice();
      for (let g = 0; g < P.gamma; g++) { const q = temp(D.dist(c2)); const id = sample(q, R); draft.push(id); qs.push(q); c2.push(V[id]); }
      // target scores all draft positions in one pass
      passes++;
      const c3 = ctx.slice(), steps = [];
      let accepted = 0, extra = null, stop = false;
      for (let g = 0; g < P.gamma; g++) {
        const p = temp(T.dist(c3)), q = qs[g], id = draft[g];
        const ratio = Math.min(1, p[id] / Math.max(q[id], 1e-12));
        const u = R.next();
        if (u < ratio) { steps.push({ id, ok: true, p: p[id], q: q[id], ratio }); accepted++; c3.push(V[id]); if (V[id] === "</s>") { stop = true; break; } }
        else {
          const res = p.map((pi, i) => Math.max(0, pi - q[i])); const s = res.reduce((a, b) => a + b, 0) || 1;
          const nid = sample(res.map((v) => v / s), R);
          steps.push({ id, ok: false, p: p[id], q: q[id], ratio, repl: nid }); extra = nid; c3.push(V[nid]); break;
        }
      }
      if (extra == null && !stop) { const p = temp(T.dist(c3)); extra = sample(p, R); c3.push(V[extra]); steps.push({ id: extra, bonus: true }); }
      const newToks = c3.slice(ctx.length);
      rounds.push({ ctx: ctx.slice(2), draft, steps, accepted, newToks });
      produced += newToks.length;
      ctx.push(...newToks);
      if (newToks.includes("</s>")) ctx.push("<s>", "<s>"); // start a new sentence and keep going
    }
    return { rounds, produced, passes, V };
  }
  function buildFrames(P) {
    const Rn = run(P);
    const frames = [];
    const alpha = Rn.rounds.reduce((s, r) => s + r.accepted, 0) / Math.max(1, Rn.rounds.reduce((s, r) => s + r.steps.filter((x) => !x.bonus).length, 0));
    frames.push({ phase: "idea", major: true, title: "Speculative decoding: a cheap model drafts, the big model verifies in parallel", text: "Generating with the big model costs one full forward pass per token, mostly spent waiting on memory. A small draft model guesses γ tokens; the big model checks all of them in a single pass (like prefill). Accepted guesses are free extra tokens.", tex: "1\\ \\text{target pass}\\ \\Rightarrow\\ 1\\ \\text{to}\\ \\gamma+1\\ \\text{tokens}", st: { r: -1 } });
    Rn.rounds.forEach((r, i) => {
      frames.push({ phase: "draft", major: i === 0, title: `Round ${i + 1}: draft proposes ${P.gamma} tokens`, text: "The draft (here a bigram model) samples autoregressively; it is fast because it is small.", tex: "\\tilde x_{1..\\gamma}\\sim q", st: { r: i, show: "draft" } });
      frames.push({ phase: "verify", title: `Round ${i + 1}: target accepts ${r.accepted} of ${r.steps.filter((x) => !x.bonus).length}${r.steps.some((x) => x.bonus) ? " + 1 bonus token" : " and resamples the first rejection"}`, text: "Each draft token is kept with probability min(1, p/q). At the first rejection, a replacement is sampled from the leftover distribution max(0, p − q), and the rest of the draft is discarded. If every token is accepted, the target's own next token comes free. This rule makes the output distribution exactly the target's.", tex: "\\Pr[\\text{accept }x]=\\min\\Big(1,\\frac{p(x)}{q(x)}\\Big),\\quad x'\\sim\\frac{\\max(0,p-q)}{\\lVert\\max(0,p-q)\\rVert_1}", st: { r: i, show: "verify" }, m: { tpp: r.newToks.length } });
    });
    const E = (a, g) => (1 - Math.pow(a, g + 1)) / (1 - a + 1e-9);
    frames.push({ phase: "speed", major: true, title: `Result: ${Rn.produced} tokens in ${Rn.passes} target passes (${fmt(Rn.produced / Rn.passes, 2)} tokens per pass)`, text: `Measured acceptance rate α ≈ ${fmt(alpha, 2)}. Expected tokens per pass = (1 − α^{γ+1}) / (1 − α) = ${fmt(E(alpha, P.gamma), 2)}. Speed-up also depends on the draft's cost c relative to the target: ${fmt(E(alpha, P.gamma) / (P.gamma * P.c + 1), 2)}× at c = ${P.c}.`, tex: "\\text{speed-up}=\\frac{1-\\alpha^{\\gamma+1}}{(1-\\alpha)(\\gamma c+1)}", st: { r: Rn.rounds.length - 1, show: "verify", alpha } });
    return { frames, Rn, alpha };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "spec", fps: 1.2, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      legend: ui.legend([["var(--series-3)", "accepted draft"], ["var(--series-2)", "rejected"], ["var(--series-4)", "resampled / bonus (from target)"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "speculation", html: ui.range("gamma", "draft length γ", 1, 8, 1, 4) + ui.range("temp", "temperature", 0.3, 1.5, 0.1, 1) + ui.range("c", "draft cost / target cost", 0.01, 0.5, 0.01, 0.05) },
        { title: "run", html: ui.select("prompt", "prompt", [["the cat", "the cat"], ["the king", "the king"], ["the model", "the model"]], "the cat") + ui.range("len", "tokens to generate", 6, 24, 1, 14) + ui.range("seed", "seed", 1, 40, 1, 3) },
      ],
      phases: { idea: { label: "idea", color: 0 }, draft: { label: "draft", color: 4 }, verify: { label: "verify", color: 2 }, speed: { label: "speed-up", color: 3 } },
      panels: [{ id: "sp", title: "expected speed-up vs acceptance rate", sub: "for the current γ and draft cost", html: `<div data-r="sp"></div>` }, { id: "var", title: "variants in production", html: `<table class="mini-table"><tr><th>method</th><th>draft source</th></tr><tr><td>classic (Leviathan / Chen 2023)</td><td>separate small model</td></tr><tr><td>Medusa</td><td>extra decoding heads on the target</td></tr><tr><td>EAGLE-1/2/3</td><td>light head on target hidden states (feature-level)</td></tr><tr><td>MTP (DeepSeek-V3, Qwen3.5)</td><td>multi-token-prediction modules trained with the model</td></tr><tr><td>n-gram / prompt lookup</td><td>copy spans from the prompt (great for edits, RAG)</td></tr></table>` }],
      charts: [{ id: "t", title: "tokens produced per target pass", series: [{ key: "tpp", label: "tokens / pass", color: col(2), digits: 0 }] }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ gamma: lab.val("gamma"), temp: lab.val("temp"), c: lab.val("c"), prompt: lab.val("prompt"), len: lab.val("len"), seed: lab.val("seed") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); sp(); }
    function sp() {
      const el = lab.R("sp"); el.innerHTML = ""; const p = P();
      const plt = Lab.xy(el, { w: 360, h: 160, xd: [0, 1], yd: [0, p.gamma + 1], xLabel: "acceptance α", yLabel: "speed-up" });
      const xs = d3.range(0, 0.99, 0.01);
      plt.line("s", xs.map((a) => [a, (1 - a ** (p.gamma + 1)) / ((1 - a) * (p.gamma * p.c + 1))]), { color: col(2) });
      plt.line("one", [[0, 1], [1, 1]], { color: "var(--text-faint)", dash: "4 3", width: 1 });
      plt.vline(R.alpha);
    }
    function render(f) {
      const st = f.st, el = lab.R("st"), V = R.Rn.V;
      if (st.r < 0) { el.innerHTML = `<div class="g2"><div class="box"><h5>standard decoding</h5><div style="font-size:12px">target pass → 1 token → target pass → 1 token …</div></div><div class="box good"><h5>speculative decoding</h5><div style="font-size:12px">draft γ tokens (cheap) → 1 target pass verifies all → keep the accepted prefix + 1</div></div></div>`; lab.readout("–"); return; }
      const r = R.Rn.rounds[st.r];
      const done = R.Rn.rounds.slice(0, st.r).flatMap((x) => x.newToks);
      let draftHTML = r.draft.map((id, g) => {
        const s = r.steps[g];
        const cls = st.show === "draft" || !s ? "ghost" : s.ok ? "ok" : s && !s.ok ? "bad" : "dim";
        return { t: V[id], cls, title: s && !s.bonus ? `p=${s.p.toFixed(3)} q=${s.q.toFixed(3)} accept=${s.ratio.toFixed(2)}` : "" };
      });
      const extras = st.show === "verify" ? r.steps.filter((s) => s.bonus || (!s.ok && s.repl != null)).map((s) => ({ t: V[s.bonus ? s.id : s.repl], cls: "special", c: 1, title: s.bonus ? "bonus token from target" : "resampled from max(0, p − q)" })) : [];
      el.innerHTML = `<div class="sub-cap">accepted text so far</div>${LLM.tokStrip(P().prompt.split(" ").map((t) => ({ t, cls: "dim" })).concat(done.map((t) => ({ t }))))}<div class="sub-cap" style="margin-top:12px">this round: draft (hover for p, q)</div>${LLM.tokStrip(draftHTML)}${extras.length ? `<div class="sub-cap" style="margin-top:8px">from the target</div>${LLM.tokStrip(extras)}` : ""}${st.show === "verify" ? `<table class="mini-table" style="margin-top:10px"><tr><th>draft token</th><th>p (target)</th><th>q (draft)</th><th>min(1, p/q)</th><th>result</th></tr>${r.steps.filter((s) => !s.bonus).map((s) => `<tr><td class="mono">${esc(V[s.id])}</td><td>${fmt(s.p, 3)}</td><td>${fmt(s.q, 3)}</td><td>${fmt(s.ratio, 2)}</td><td>${s.ok ? '<span class="pill good">accept</span>' : `<span class="pill bad">reject → “${esc(V[s.repl])}”</span>`}</td></tr>`).join("")}</table>` : ""}`;
      lab.readout(`<div class="kv"><span>target passes so far</span><b>${st.r + 1}</b><span>tokens so far</span><b>${done.length + (st.show === "verify" ? r.newToks.length : 0)}</b><span>overall α</span><b>${fmt(R.alpha, 2)}</b></div><div class="note">Target: smoothed trigram; draft: bigram over the same corpus.</div>`);
    }
    lab.watch(["gamma", "temp", "c", "prompt", "len", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("speculative-decoding", {
    traits: { stage: "inference", year: "2023", level: 2, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Acceptance", tex: "\\Pr[\\text{accept }x\\sim q]=\\min\\big(1,\\,p(x)/q(x)\\big)" },
      { name: "Residual resampling", tex: "x'\\sim\\operatorname{norm}\\big(\\max(0,\\,p-q)\\big)" },
      { name: "Expected tokens per pass", tex: "\\mathbb E[N]=\\frac{1-\\alpha^{\\gamma+1}}{1-\\alpha}" },
      { name: "Acceptance rate", tex: "\\alpha=\\mathbb E_x\\big[\\min(p,q)\\big]=1-\\tfrac12\\lVert p-q\\rVert_1" },
    ],
    complexity: { train: "draft model or heads", predict: "\\approx\\frac{\\gamma c+1}{\\mathbb E[N]}\\ \\text{target passes per token}", memory: "+ draft model / heads", note: "Verification of γ tokens costs about one decode pass because decoding is memory-bound: reading the weights once serves all γ positions." },
    history: [
      { year: "2018", text: "<b>Stern et al.</b>: blockwise parallel decoding." },
      { year: "2023", text: "<b>Leviathan et al.</b> (Google) and <b>Chen et al.</b> (DeepMind): speculative decoding / sampling with exact distribution guarantees." },
      { year: "2024", text: "<b>Medusa</b> (Cai et al.), <b>EAGLE</b> (Li et al.), lookahead decoding; DeepSeek-V3's MTP module doubles as a drafter." },
      { year: "2025-26", text: "EAGLE-3 and MTP-based drafting are default in vLLM/SGLang deployments; Qwen3.5 ships MTP." },
    ],
    libraries: [["vLLM", "--speculative-config '{\"method\": \"eagle3\", \"model\": ..., \"num_speculative_tokens\": 4}'"], ["Hugging Face", "model.generate(..., assistant_model=small_model)"], ["SGLang", "--speculative-algorithm EAGLE"]],
    related: [{ id: "decoding", why: "sampling rules" }, { id: "kv-cache", why: "memory-bound decoding" }, { id: "serving", why: "latency engineering" }, { id: "distillation", why: "training good drafters" }],
  });

  MLApp.register({
    id: "speculative-decoding",
    name: "Speculative Decoding",
    category: "Inference & Serving",
    tagline: "draft fast, verify in parallel, lose nothing",
    description: "A small draft model guesses several tokens; the large model verifies them all in one pass, accepting each with probability min(1, p/q) and resampling the first rejection from max(0, p − q). Step through real draft/verify rounds and see how acceptance rate, draft length and draft cost set the speed-up, with the output distribution provably unchanged.",
    info: {
      type: "Inference optimisation - lossless acceleration of autoregressive decoding.",
      scenario: "Latency-sensitive serving (chat, coding assistants) where decoding is memory-bound; especially effective for predictable text (code edits, RAG answers that copy context).",
      inputs: "A target model p, a cheap draft q (separate model, extra heads or MTP modules), draft length γ.",
      output: "Samples with exactly the target model's distribution, produced with fewer target forward passes.",
      intuition: {
        definition: "Most next tokens are easy to guess. Let a small model guess a few ahead, then have the big model check them all at once. Because checking γ tokens costs about the same as producing one (memory-bound), every accepted guess is nearly free, and a clever accept/reject rule guarantees the result is distributed exactly as if the big model had sampled alone.",
        steps: ["Draft γ tokens with q.", "Run the target once on context + draft; get p at each position.", "Accept token i with prob min(1, p_i/q_i).", "At the first rejection, resample from max(0, p − q) and stop.", "If all accepted, sample one more token from p."],
        applications: ["Chat and code serving (vLLM, SGLang, TensorRT-LLM)", "On-device decoding", "Copy-heavy tasks (n-gram drafts)"],
      },
      math: [
        { title: "Acceptance", formula: "min(1, p(x)/q(x))", note: "Always accept if the target likes it at least as much." },
        { title: "Correction", formula: "x' ∼ max(0, p − q)/Z", note: "Puts back exactly the missing probability mass." },
        { title: "Acceptance rate", formula: "α = Σ min(p, q)", note: "How similar draft and target are." },
        { title: "Tokens per pass", formula: "(1 − α^{γ+1})/(1 − α)", note: "α = 0.8, γ = 4: ≈ 3.4." },
      ],
      pipeline: [{ label: "draft γ" }, { label: "1 target pass" }, { label: "accept/reject" }, { label: "resample or bonus" }, { label: "repeat", accent: "green" }],
      decisionFunction: { text: "keep prefix of draft until first rejection; append corrected token", mechanism: "A rejection-sampling scheme whose marginal distribution equals p exactly." },
      assumptions: [{ name: "Decoding is memory-bound", why: "Verification must be almost as cheap as one step.", check: "Gains shrink at large batch sizes (compute-bound)." }, { name: "Draft agrees often with target", why: "Low α wastes draft work.", check: "Measure α on real traffic." }],
      regularization: [{ name: "Tree speculation", formula: "verify a tree of candidates", note: "Medusa/EAGLE; more tokens per pass." }, { name: "Self-speculation", formula: "skip layers to draft", note: "No extra model." }, { name: "Prompt lookup", formula: "draft by copying matching n-grams", note: "Zero-cost drafts for edits." }],
      hyperparameters: [{ name: "γ (draft length)", range: "2 - 8", increasing: "More potential gain, more waste when rejected.", strategy: "Tune to α; ~3–5." }, { name: "draft size", range: "1–10% of target", increasing: "Higher α, higher cost c.", strategy: "Balance α against c." }],
      metrics: ["Acceptance rate α", "Mean accepted length", "End-to-end tokens/s and latency"],
      typicalUses: ["Low-latency inference"],
      diagnostics: ["α low on certain domains → draft mismatched (e.g. code vs chat); specialise or distil the draft.", "No speed-up at high batch → compute-bound; disable or reduce γ."],
      advantages: ["Exact (lossless)", "2–3× lower latency typical", "Composable with quantisation and batching"],
      limitations: [{ name: "Extra memory/complexity", note: "draft model or heads", fix: "MTP/EAGLE heads are small." }, { name: "Gains vanish when compute-bound", note: "large batches", fix: "adaptive γ." }],
      pitfalls: [{ problem: "Greedy-only acceptance with sampling", solution: "Use the probabilistic rule to keep the distribution exact." }, { problem: "Tokenizer mismatch between draft and target", solution: "Drafts must share the vocabulary." }],
      workedExample: {
        setup: "Draft token x with q(x) = 0.5, target p(x) = 0.3; another token y with p(y) = 0.4, q(y) = 0.1.",
        steps: ["x accepted with probability min(1, 0.3/0.5) = 0.6.", "If rejected, resample from max(0, p − q): y gets 0.4 − 0.1 = 0.3 of the residual mass.", "Overall P(output = x) = q(x)·0.6 = 0.3 = p(x) ✓.", "So the draft never changes what the target would have said, only how fast."],
        result: "Output distribution = target distribution",
      },
      quickRef: [{ name: "Accept", formula: "min(1, p/q)" }, { name: "Resample", formula: "max(0, p−q)" }, { name: "E[N]", formula: "(1−α^{γ+1})/(1−α)" }],
      code: `# Hugging Face assisted generation
out = target.generate(**inputs, assistant_model=draft, do_sample=True, max_new_tokens=200)
# vLLM with an EAGLE-3 head
# vllm serve meta-llama/Llama-3.1-8B-Instruct --speculative-config '{"method":"eagle3","model":"yuhuili/EAGLE3-LLaMA3.1-Instruct-8B","num_speculative_tokens":4}'`,
      whyChain: [
        { q: "Why is verifying γ tokens about as cheap as generating one?", a: "A decode step is dominated by reading all weights from memory. Processing γ positions in the same pass reuses those reads, adding little time until compute becomes the bottleneck." },
        { q: "Why is the output exactly the target's distribution?", a: "Acceptance with min(1, p/q) plus resampling from the normalised residual max(0, p − q) is a rejection-sampling construction whose total probability for every token sums to p(x)." },
      ],
    },
    mount,
  });
})();
