(() => {
  const { ui, col, fmt, esc } = Lab;
  const L = 12, LOOKUP = 6;
  const PROMPTS = { france: { text: "The capital of France is", country: "france", answer: "paris" }, italy: { text: "The capital of Italy is", country: "italy", answer: "rome" }, japan: { text: "The capital of Japan is", country: "japan", answer: "tokyo" } };
  const CAP = { france: "paris", italy: "rome", japan: "tokyo", germany: "berlin", india: "delhi" };
  const VOCAB = ["paris", "rome", "tokyo", "berlin", "delhi", "france", "italy", "japan", "germany", "india", "city", "capital", "country", "place", "town", "is", "was", "the", "a", "beautiful"];
  const unit = (v) => { const n = LLM.norm(v) || 1; return v.map((x) => x / n); };
  const U = VOCAB.map((w) => unit(LLM.wordVec(w)));
  const V = (w) => unit(LLM.wordVec(w));
  const mix = (terms) => { const out = new Array(U[0].length).fill(0); for (const [w, v] of terms) out.forEach((_, i) => (out[i] += w * v[i])); return out; };
  // A synthetic residual stream that mimics published logit-lens patterns: early layers look like
  // the current token, middle layers like the answer *type*, late layers like the answer.
  function stream(P) {
    const pr = PROMPTS[P.prompt], R = LLM.rng(7), noise = () => U[0].map(() => R.randn() * 0.12);
    const steer = unit(LLM.sub(LLM.wordVec(P.to || "japan"), LLM.wordVec(pr.country)));
    const hs = []; let country = pr.country;
    for (let l = 0; l <= L; l++) {
      const t = l / L;
      let h = mix([[Math.max(0, 1 - 2.2 * t), V("is")], [Math.exp(-((t - 0.45) ** 2) / 0.04), mix([[1, V("capital")], [0.8, V("city")], [0.5, V("place")]])], [0.7 * Math.min(1, t * 1.6), V(pr.country)]]);
      if (P.steer && l >= P.layer) h = LLM.add(h, LLM.scale(steer, P.alpha));
      if (l === LOOKUP) { // the "lookup" circuit reads which country is represented and writes its capital
        const scores = Object.keys(CAP).map((c) => [c, LLM.dot(h, V(c))]).sort((a, b) => b[1] - a[1]); country = scores[0][0];
      }
      if (l > LOOKUP) h = LLM.add(h, LLM.scale(V(CAP[country]), 1.6 * (l - LOOKUP) / (L - LOOKUP)));
      hs.push(LLM.add(h, noise()));
    }
    return { hs, country, pr };
  }
  const lens = (h, T = 0.12) => LLM.softmax(U.map((u) => LLM.dot(u, h)), T);
  function buildFrames(P) {
    const S = stream(P), F = [], ans = VOCAB.indexOf(S.pr.answer);
    F.push({ phase: "idea", major: true, title: "The residual stream is a shared workspace", text: `Each layer reads from and adds to one running vector per token. The logit lens (nostalgebraist, 2020) applies the final unembedding to that vector at every layer to ask: “if the model had to answer now, what would it say?” Prompt: “${S.pr.text} ___”.`, tex: "\\text{lens}_\\ell=\\operatorname{softmax}\\big(W_U\\,\\text{LN}(h_\\ell)\\big)", st: { upto: -1, S }, m: { pa: null, ent: null } });
    S.hs.forEach((h, l) => { const p = lens(h), top = LLM.argmax(p); F.push({ phase: l <= 3 ? "early" : l <= LOOKUP ? "mid" : "late", major: l === 0 || l === 4 || l === LOOKUP + 1, title: `Layer ${l}: top guess “${VOCAB[top]}” (${(p[top] * 100).toFixed(0)}%) · p(${S.pr.answer}) = ${(p[ans] * 100).toFixed(1)}%`, text: l <= 3 ? "Early layers still look like the input token: the lens mostly echoes “is” and function words." : l <= LOOKUP ? "Middle layers represent the type of answer (a city / capital) and the relevant entity (the country) before the specific answer." : "After the lookup layers, the specific answer dominates and confidence sharpens.", tex: "", st: { upto: l, S }, m: { pa: p[ans], ent: LLM.entropy(p) } }); });
    if (P.steer) F.push({ phase: "steer", major: true, title: `Steering: add α·(${P.to} − ${S.pr.country}) at layer ${P.layer} → final answer “${VOCAB[LLM.argmax(lens(S.hs[L]))]}”`, text: P.layer <= LOOKUP ? `Injected before the lookup (layer ${LOOKUP}), the edit changes which country the model “believes” it is about, so it retrieves ${CAP[S.country]}: evidence that this direction is causally used, not just correlated.` : `Injected after the lookup, the model had already read “${S.country}” at layer ${LOOKUP} and started writing ${CAP[S.country]}; ${VOCAB[LLM.argmax(lens(S.hs[L]))] === S.pr.answer ? "the late edit only nudges the output" : "the edit overrides the output only by pushing the final logits directly (try a smaller α)"}. Where an intervention works tells you where a computation happens (the logic of activation patching).`, tex: "h_\\ell\\leftarrow h_\\ell+\\alpha\\,\\frac{v_{\\text{to}}-v_{\\text{from}}}{\\lVert\\cdot\\rVert}", st: { upto: L, S, steer: true }, m: { pa: lens(S.hs[L])[ans], ent: LLM.entropy(lens(S.hs[L])) } });
    return F;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "lens", fps: 1.2, plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap"></div><div data-r="mx" class="hscroll"></div></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "prompt", html: ui.select("prompt", "prompt", Object.entries(PROMPTS).map(([k, v]) => [k, v.text + " …"]), "france") },
        { title: "activation steering", html: ui.check("steer", "add steering vector", false) + ui.select("to", "steer toward", [["japan", "japan"], ["germany", "germany"], ["india", "india"], ["italy", "italy"]], "japan") + ui.range("layer", "at layer", 0, L, 1, 3) + ui.range("alpha", "strength α", 0, 3, 0.1, 1.5) },
      ],
      phases: { idea: { label: "idea", color: 6 }, early: { label: "early layers", color: 0 }, mid: { label: "middle layers", color: 4 }, late: { label: "late layers", color: 3 }, steer: { label: "intervention", color: 1 } },
      charts: [{ id: "c", title: "probability of the answer & entropy by layer", series: [{ key: "pa", label: "p(answer)", color: col(2) }, { key: "ent", label: "entropy (nats)", color: col(4) }] }],
      onFrame: render,
    });
    const P = () => ({ prompt: lab.val("prompt"), steer: lab.val("steer"), to: lab.val("to"), layer: lab.val("layer"), alpha: lab.val("alpha") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, S = st.S, show = VOCAB.slice(0, 15);
      const M = S.hs.map((h, l) => { const p = lens(h); return show.map((w) => (l <= st.upto ? p[VOCAB.indexOf(w)] : NaN)); });
      lab.R("cap").innerHTML = `logit lens: rows = layers (0 = embeddings), columns = candidate next tokens, cell = probability · prompt: <b>${esc(S.pr.text)} ___</b>${st.steer ? ` · steered toward <b>${P().to}</b> at layer ${P().layer}` : ""}`;
      Lab.matrix(lab.R("mx"), { cell: 34, labelW: 64, labelH: 20, showValues: true, fmtv: (v) => (isFinite(v) ? (v * 100).toFixed(0) : "") }).set(M, { rowL: S.hs.map((_, l) => `layer ${l}`), colL: show, range: [0, 1], hl: st.upto >= 0 ? { r: st.upto } : null });
      const p = lens(S.hs[Math.max(0, st.upto)]);
      lab.readout(`<div class="kv"><span>layer</span><b>${Math.max(0, st.upto)}</b><span>top token</span><b>${VOCAB[LLM.argmax(p)]}</b><span>country read at layer ${LOOKUP}</span><b>${S.country}</b></div><div class="note">The residual stream here is synthetic (built in the toy embedding space to mimic published logit-lens results); the lens and steering arithmetic are real.</div>`);
    }
    lab.watch(["prompt", "steer", "to", "layer", "alpha"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }
  LLM.extras("logit-lens", {
    traits: { stage: "evaluation", year: "2020", level: 2, math: 2, prod: 1, trend: false },
    tex: [{ name: "Logit lens", tex: "p_\\ell=\\operatorname{softmax}(W_U\\,\\text{LN}_f(h_\\ell))" }, { name: "Tuned lens", tex: "p_\\ell=\\operatorname{softmax}(W_U\\,\\text{LN}_f(A_\\ell h_\\ell+b_\\ell))" }, { name: "Residual stream", tex: "h_{\\ell+1}=h_\\ell+\\text{Attn}_\\ell(h_\\ell)+\\text{MLP}_\\ell(\\cdot)" }, { name: "Activation patching", tex: "\\Delta=f(x_{\\text{clean}}\\mid h_\\ell\\leftarrow h_\\ell^{\\text{corrupt}})-f(x_{\\text{clean}})" }],
    complexity: { train: "none (tuned lens: small affine probes)", predict: "one extra unembedding per layer", memory: "store activations per layer", note: "Cheap and model-agnostic; works best on later layers. The tuned lens fixes the mismatch between intermediate and final representations." },
    history: [{ year: "2020", text: "<b>nostalgebraist</b>: “interpreting GPT: the logit lens”." }, { year: "2021", text: "<b>Elhage et al.</b>: “A Mathematical Framework for Transformer Circuits” (residual stream view)." }, { year: "2022", text: "<b>ROME</b> (Meng et al.): causal tracing locates factual recall in mid-layer MLPs; activation patching." }, { year: "2023", text: "<b>Tuned lens</b> (Belrose et al.); activation addition / steering vectors (Turner et al.); representation engineering (Zou et al.)." }],
    libraries: [["TransformerLens", "model.run_with_cache(tokens); cache.accumulated_resid(apply_ln=True)"], ["nnsight", "with model.trace(prompt): h = model.transformer.h[6].output[0].save()"], ["tuned-lens", "TunedLens.from_model_and_pretrained(model)"]],
    related: [{ id: "sae-features", why: "what the directions mean" }, { id: "transformer-block", why: "the residual stream" }, { id: "embeddings", why: "unembedding as dot products" }, { id: "hallucination", why: "probing for truthfulness" }],
  });
  MLApp.register({
    id: "logit-lens", name: "Logit Lens & Activation Steering", category: "Interpretability & Safety", tagline: "read the residual stream layer by layer",
    description: "Decode a (synthetic) residual stream at every layer with the logit lens and watch the prediction form: echo of the input, then the answer type, then the answer. Add a steering vector before or after the lookup layer to see where the computation causally happens.",
    info: {
      type: "Interpretability technique - project intermediate hidden states through the output unembedding; intervene on activations.", scenario: "Understanding when and where a model forms its prediction; testing hypotheses causally.", inputs: "A model, a prompt, cached activations.", output: "Per-layer next-token distributions; effects of interventions.",
      intuition: { definition: "Every layer adds its contribution to a shared running vector. Since the final layer turns that vector into word probabilities, you can apply the same readout early and watch the answer take shape, then nudge the vector to test whether a direction really matters.", steps: ["Cache residual activations for a prompt.", "Apply the final norm + unembedding at each layer.", "Look at how the distribution sharpens.", "Patch or steer activations to test causality."], applications: ["Locating factual recall", "Debugging failures", "Steering behaviour (e.g. sentiment, refusal)", "Early-exit decoding research"] },
      math: [{ title: "Lens", formula: "softmax(W_U LN(h_ℓ))", note: "Same readout as the final layer." }, { title: "Steering", formula: "h ← h + α·d", note: "d = difference of mean activations." }],
      pipeline: [{ label: "prompt" }, { label: "cache h_ℓ" }, { label: "unembed each layer" }, { label: "intervene", accent: "green" }],
      assumptions: [{ name: "Intermediate states live in a similar basis", why: "Not exactly true early on.", check: "Use the tuned lens for early layers." }],
      metrics: ["p(answer) by layer", "KL to final distribution", "Patching effect size"], typicalUses: ["Mechanistic interpretability"], diagnostics: ["Garbage early-layer lens → tuned lens."],
      advantages: ["Training-free, cheap", "Intuitive"], limitations: [{ name: "Correlational by itself", note: "", fix: "activation patching / steering experiments" }],
      pitfalls: [{ problem: "Reading lens output as the model's 'belief'", solution: "Treat it as a probe; verify causally." }],
      workedExample: { setup: "“The capital of France is”, 12 layers.", steps: ["Layers 0-3: top token ‘is’ (echo).", "Layers 4-6: ‘capital’, ‘city’, ‘france’ rise.", "Layers 7-12: ‘paris’ dominates.", "Steer +(japan − france) at layer 3 → ‘tokyo’."], result: "Answer forms after the lookup layer; steering before it changes the answer" },
      quickRef: [{ name: "Lens", formula: "W_U·LN(h_ℓ)" }, { name: "Tuned lens", formula: "+ affine probe" }, { name: "Causal test", formula: "patch / steer" }],
      code: `from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2")
logits, cache = model.run_with_cache("The capital of France is")
resid = cache.accumulated_resid(apply_ln=True)          # (layers, batch, pos, d)
lens = resid[:, 0, -1] @ model.W_U                       # (layers, vocab)
print([model.to_string(l.argmax()) for l in lens])`,
      whyChain: [{ q: "Why does a direction like 'japan − france' work at all?", a: "Models represent many concepts as roughly linear directions in the residual stream (the linear representation hypothesis), so adding a difference of directions changes the concept downstream layers read." }],
    },
    mount,
  });
})();
