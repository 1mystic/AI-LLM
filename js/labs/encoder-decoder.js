(() => {
  const { ui, col, fmt, esc } = Lab;
  const MASK = { full: "bidirectional", causal: "causal", prefix: "prefix-LM", cross: "cross" };
  function maskMatrix(kind, T, prefix = 0, S = 0) {
    if (kind === "full") return Array.from({ length: T }, () => Array(T).fill(1));
    if (kind === "causal") return Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => (j <= i ? 1 : 0)));
    if (kind === "prefix") return Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => (j < prefix || j <= i ? 1 : 0)));
    return Array.from({ length: T }, () => Array(S).fill(1));
  }
  function buildFrames(P) {
    const toks = P.text.toLowerCase().split(/\s+/).filter(Boolean).slice(0, 9);
    const T = toks.length;
    const R = LLM.rng(P.seed);
    const nMask = Math.max(1, Math.round(T * P.rate));
    const maskIdx = new Set(); while (maskIdx.size < nMask) maskIdx.add(R.int(T));
    // T5 span corruption: contiguous spans
    const spanStart = Math.min(T - 2, 1 + R.int(Math.max(1, T - 3))), span2 = Math.min(T - 1, spanStart + 3);
    const frames = [];
    frames.push({ phase: "intro", major: true, title: "Same block, three wirings", text: "Encoder-only, decoder-only and encoder-decoder models all use the transformer block. What differs is <b>which tokens may attend to which</b> (the attention mask) and <b>what they are trained to predict</b>.", tex: "\\operatorname{softmax}\\Big(\\frac{QK^\\top}{\\sqrt d}+M\\Big),\\quad M_{ij}\\in\\{0,-\\infty\\}", st: { view: "all", toks } });
    frames.push({ phase: "bert", major: true, title: "Encoder-only (BERT): every token sees every token", text: "The mask is all ones: token i can attend to tokens on both sides. Great for understanding a whole input (classification, retrieval embeddings, NER), but it cannot generate text left to right.", tex: "M_{ij}=0\\ \\ \\forall i,j", st: { view: "bert", toks } });
    frames.push({ phase: "bert", title: `BERT's objective: masked language modelling (${nMask} of ${T} tokens masked)`, text: "Hide ~15% of tokens (replace with [MASK], sometimes a random token or unchanged) and predict them from context on both sides. Only masked positions contribute to the loss, so BERT learns from a fraction of each sequence.", tex: "\\mathcal L_{\\text{MLM}}=-\\sum_{i\\in\\mathcal M}\\log p(x_i\\mid x_{\\setminus\\mathcal M})", st: { view: "bert", toks, maskIdx: [...maskIdx] } });
    frames.push({ phase: "gpt", major: true, title: "Decoder-only (GPT, Claude, Llama, Qwen, DeepSeek): causal mask", text: "Token i sees only tokens ≤ i. One forward pass trains every position at once to predict its successor, and the same model generates by feeding its own output back in. This simplicity is why it won for general-purpose LLMs.", tex: "M_{ij}=-\\infty\\ \\ \\text{for } j>i", st: { view: "gpt", toks } });
    frames.push({ phase: "gpt", title: "GPT's objective: next-token prediction at every position", text: "Every position is a training example (shift the sequence by one). Compared with MLM, 100% of tokens produce loss, so it is more sample-efficient per sequence.", tex: "\\mathcal L_{\\text{CLM}}=-\\sum_{t}\\log p(x_{t+1}\\mid x_{\\le t})", st: { view: "gpt", toks, shift: true } });
    frames.push({ phase: "t5", major: true, title: "Encoder-decoder (T5, original transformer): two stacks joined by cross-attention", text: "The encoder reads the input bidirectionally. The decoder generates the output causally and, in every layer, cross-attends to all encoder outputs (queries from the decoder, keys and values from the encoder). Natural for translation and summarisation.", tex: "\\operatorname{CrossAttn}=\\operatorname{softmax}\\Big(\\frac{Q_{\\text{dec}}K_{\\text{enc}}^\\top}{\\sqrt d}\\Big)V_{\\text{enc}}", st: { view: "t5", toks } });
    frames.push({ phase: "t5", title: "T5's objective: span corruption with sentinel tokens", text: "Replace contiguous spans in the input with sentinels ⟨X⟩, ⟨Y⟩; the decoder outputs the missing spans, each introduced by its sentinel. Every task (translate, summarise, classify) is cast as text-to-text.", tex: "\\text{input: }\\dots\\langle X\\rangle\\dots\\langle Y\\rangle\\quad\\to\\quad\\text{target: }\\langle X\\rangle\\,\\text{span}_1\\,\\langle Y\\rangle\\,\\text{span}_2", st: { view: "t5", toks, span: [spanStart, span2] } });
    frames.push({ phase: "prefix", major: true, title: "Prefix-LM: bidirectional over the prompt, causal over the answer", text: `A hybrid used by some models (e.g. UniLM, U-PaLM variants, PaliGemma for image+text prefixes). The first ${P.prefix} tokens see each other fully; the rest are generated causally.`, tex: "M_{ij}=0\\ \\text{if } j<P\\ \\text{or } j\\le i", st: { view: "prefix", toks } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "encdec", fps: 0.7, plane: false,
      stageHTML: `<div class="html-stage"><div data-r="top"></div><div class="g3" data-r="masks" style="margin-top:10px"></div></div>`,
      legend: ui.legend([["var(--series-1)", "may attend"], ["var(--bg-inset)", "masked (−∞)"], ["var(--series-4)", "cross-attention"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "input", html: `<div class="field"><label>sentence (≤ 9 words)</label><input type="text" data-k="txt" value="the quick brown fox jumps over the lazy dog" /></div>` + ui.range("rate", "BERT mask rate", 0.1, 0.5, 0.05, 0.15) + ui.range("prefix", "prefix length (prefix-LM)", 1, 8, 1, 4) + ui.range("seed", "mask seed", 1, 20, 1, 2) },
      ],
      phases: { intro: { label: "overview", color: 0 }, bert: { label: "encoder-only", color: 0 }, gpt: { label: "decoder-only", color: 2 }, t5: { label: "encoder-decoder", color: 3 }, prefix: { label: "prefix-LM", color: 4 } },
      panels: [{ id: "cmp", title: "the three families", wide: true, html: `<table class="mini-table"><tr><th>family</th><th>mask</th><th>objective</th><th>examples</th><th>best at</th></tr><tr><td>encoder-only</td><td>bidirectional</td><td>masked LM (15%)</td><td>BERT, RoBERTa, DeBERTa, ModernBERT</td><td>classification, retrieval embeddings, rerankers</td></tr><tr><td>decoder-only</td><td>causal</td><td>next-token</td><td>GPT-3/4/5, Claude, Llama, Qwen, DeepSeek, Gemma</td><td>generation, chat, reasoning, tools</td></tr><tr><td>encoder-decoder</td><td>bi + causal + cross</td><td>span corruption / seq2seq</td><td>T5, BART, mT5, Flan-T5, Whisper</td><td>translation, summarisation, speech-to-text</td></tr></table>` }],
      onFrame: render,
    });
    const P = () => ({ text: lab.ctl("txt").value || "hello world", rate: lab.val("rate"), prefix: lab.val("prefix"), seed: lab.val("seed") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    const colorFn = (v) => (v === 1 ? "color-mix(in srgb, var(--series-1) 70%, transparent)" : v === 2 ? "color-mix(in srgb, var(--series-4) 75%, transparent)" : "var(--bg-inset)");
    function card(title, M, rl, cl, on, sub) {
      const d = document.createElement("div"); d.className = "box" + (on ? " on" : "");
      d.innerHTML = `<h5>${title}</h5>${sub ? `<div class="sub-cap">${sub}</div>` : ""}`;
      const h = document.createElement("div"); d.appendChild(h);
      Lab.matrix(h, { cell: 17, labelW: 42, labelH: 16, showValues: false, color: colorFn, maxW: 260 }).set(M, { rowL: rl, colL: cl });
      return d;
    }
    function render(f) {
      const st = f.st, toks = st.toks, T = toks.length, p = P();
      const short = toks.map((t) => t.slice(0, 4));
      const top = lab.R("top");
      if (st.maskIdx) top.innerHTML = `<div class="sub-cap">BERT input → predict the masked tokens</div>${LLM.tokStrip(toks.map((t, i) => (st.maskIdx.includes(i) ? { t: "[MASK]", cls: "mask", title: "target: " + t } : { t })))}<div class="sub-cap" style="margin-top:6px">targets: ${st.maskIdx.sort((a, b) => a - b).map((i) => `<b>${esc(toks[i])}</b>`).join(", ")} (loss only here)</div>`;
      else if (st.shift) top.innerHTML = `<div class="sub-cap">GPT input / target (shifted by one) → loss at every position</div>${LLM.tokStrip(toks.slice(0, -1).map((t) => ({ t })))}<div style="height:4px"></div>${LLM.tokStrip(toks.slice(1).map((t) => ({ t, cls: "ok" })))}`;
      else if (st.span) { const [a, b] = st.span; const inp = toks.slice(0, a).concat(["⟨X⟩"], toks.slice(a + 1, b), ["⟨Y⟩"], toks.slice(b + 1)); top.innerHTML = `<div class="sub-cap">T5 encoder input → decoder target</div>${LLM.tokStrip(inp.map((t) => ({ t, cls: t.startsWith("⟨") ? "special" : "" })))}<div style="height:4px"></div>${LLM.tokStrip(["⟨X⟩", toks[a], "⟨Y⟩", toks[b], "⟨Z⟩"].map((t) => ({ t, cls: t && t.startsWith("⟨") ? "special" : "ok" })))}`; }
      else top.innerHTML = `<div class="sub-cap">input tokens</div>${LLM.tokStrip(toks.map((t) => ({ t })))}`;
      const box = lab.R("masks"); box.innerHTML = "";
      const v = st.view;
      if (v === "t5") {
        const dec = ["⟨s⟩", ...toks.slice(0, 4)];
        box.appendChild(card("encoder self-attention", maskMatrix("full", T), short, short, true, "bidirectional"));
        box.appendChild(card("decoder self-attention", maskMatrix("causal", dec.length), dec.map((t) => t.slice(0, 4)), dec.map((t) => t.slice(0, 4)), true, "causal"));
        box.appendChild(card("decoder → encoder cross-attention", maskMatrix("cross", dec.length, 0, T).map((r) => r.map(() => 2)), dec.map((t) => t.slice(0, 4)), short, true, "every output token sees the full input"));
      } else {
        box.appendChild(card("encoder-only (BERT)", maskMatrix("full", T), short, short, v === "bert" || v === "all", "row = query token, column = key"));
        box.appendChild(card("decoder-only (GPT)", maskMatrix("causal", T), short, short, v === "gpt" || v === "all", "lower triangle only"));
        box.appendChild(card(v === "prefix" ? "prefix-LM" : "prefix-LM (hybrid)", maskMatrix("prefix", T, Math.min(p.prefix, T)), short, short, v === "prefix", `first ${Math.min(p.prefix, T)} tokens bidirectional`));
      }
      const visible = (M) => M.flat().reduce((a, b) => a + (b ? 1 : 0), 0);
      lab.readout(`<div class="kv"><span>tokens T</span><b>${T}</b><span>bidirectional pairs</span><b>${T * T}</b><span>causal pairs</span><b>${(T * (T + 1)) / 2}</b><span>prefix-LM pairs</span><b>${visible(maskMatrix("prefix", T, Math.min(p.prefix, T)))}</b></div><div class="note">Causal masking halves the attention pairs and makes each prefix's representation independent of the future, which is what makes KV caching possible.</div>`);
    }
    lab.watch(["rate", "prefix", "seed"], () => rebuild("end"));
    lab.ctl("txt").addEventListener("change", () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("encoder-decoder", {
    traits: { stage: "model", year: "2018", level: 1, math: 1, prod: 2, trend: false },
    tex: [
      { name: "Masked LM (BERT)", tex: "\\max\\ \\sum_{i\\in\\mathcal M}\\log p(x_i\\mid \\tilde x)" },
      { name: "Causal LM (GPT)", tex: "\\max\\ \\sum_t\\log p(x_t\\mid x_{<t})" },
      { name: "Seq2seq (T5)", tex: "\\max\\ \\sum_t\\log p(y_t\\mid y_{<t},\\,\\operatorname{Enc}(x))" },
      { name: "Causal mask", tex: "M_{ij}=\\begin{cases}0&j\\le i\\\\-\\infty&j>i\\end{cases}" },
    ],
    complexity: { train: "O(LT^2d)", predict: "enc: one pass;\\ dec: T passes", memory: "O(LTd)", note: "Encoders process the whole input in one pass and cannot generate; decoders generate one token per pass (made cheap by KV caching)." },
    history: [
      { year: "2014", text: "<b>Sutskever et al.</b>, <b>Cho et al.</b>: RNN encoder-decoder (seq2seq); <b>Bahdanau et al.</b> add attention." },
      { year: "2017", text: "<b>Vaswani et al.</b>: transformer encoder-decoder for translation." },
      { year: "2018", text: "<b>Radford et al.</b>: GPT (decoder-only); <b>Devlin et al.</b>: BERT (encoder-only, MLM)." },
      { year: "2019", text: "<b>Raffel et al.</b>: T5, text-to-text with span corruption; <b>Lewis et al.</b>: BART (denoising seq2seq)." },
      { year: "2020", text: "<b>GPT-3</b> shows decoder-only models do many tasks from prompts alone; the field converges on decoder-only LLMs." },
      { year: "2024", text: "<b>ModernBERT</b> refreshes encoder-only models for retrieval and classification." },
    ],
    libraries: [["Hugging Face", "AutoModelForMaskedLM / AutoModelForCausalLM / AutoModelForSeq2SeqLM"], ["PyTorch", "nn.TransformerEncoder, nn.TransformerDecoder (cross-attention via memory=...)"]],
    related: [{ id: "transformer-block", why: "the shared block" }, { id: "multi-head-attention", why: "masks in action" }, { id: "reranking", why: "encoders as cross-encoders" }, { id: "vlm", why: "prefix-style multimodal inputs" }],
  });

  MLApp.register({
    id: "encoder-decoder",
    name: "Encoder vs Decoder (BERT / T5 / GPT)",
    category: "Transformer Architecture",
    tagline: "masks and objectives decide the model",
    description: "Compare the attention masks of encoder-only, decoder-only, encoder-decoder and prefix-LM transformers on your own sentence, then see each family's training objective: BERT's masked tokens, GPT's shifted next-token targets, and T5's sentinel span corruption with cross-attention.",
    info: {
      type: "Architecture family comparison - the same transformer block wired with different attention masks and training objectives.",
      scenario: "Choosing a model: decoder-only for generation and chat; encoder-only for embeddings, classification and reranking; encoder-decoder for input→output transformations like translation and speech recognition.",
      inputs: "Token sequences (plus an output sequence for encoder-decoder).",
      output: "Contextual vectors (encoder), next-token distributions (decoder), or output sequences (encoder-decoder).",
      intuition: {
        definition: "An attention mask says who may look at whom. Let everyone see everyone and you get a reader (encoder). Let tokens see only the past and you get a writer (decoder). Combine a reader for the input with a writer that consults it at every step and you get a translator (encoder-decoder).",
        steps: ["Pick a mask: bidirectional, causal or both.", "Pick an objective that matches it: MLM, next token, or seq2seq.", "Encoders are fine-tuned with task heads; decoders are prompted or instruction-tuned.", "Encoder-decoders cross-attend from output to input."],
        applications: ["BERT-style: search embeddings, rerankers, classifiers", "GPT-style: assistants, coding, agents", "T5/Whisper-style: translation, summarisation, speech-to-text"],
      },
      math: [
        { title: "Bidirectional", formula: "M = 0 everywhere", note: "Context from both sides; cannot generate autoregressively." },
        { title: "Causal", formula: "M_ij = −∞ for j > i", note: "Every position trained in parallel; enables KV caching." },
        { title: "Cross-attention", formula: "Q from decoder; K, V from encoder", note: "One extra attention sublayer per decoder block." },
        { title: "MLM efficiency", formula: "loss on ~15% of tokens", note: "vs 100% for causal LM." },
      ],
      pipeline: [{ label: "mask choice" }, { label: "objective" }, { label: "pre-train" }, { label: "adapt", accent: "green" }],
      decisionFunction: { text: "encoder: h_i = f(x_1…x_T);  decoder: h_t = f(x_1…x_t)", mechanism: "The mask determines the information each output position can depend on." },
      assumptions: [{ name: "Task shape matches architecture", why: "Encoders can't generate; decoders see no future context.", check: "Generation → decoder; whole-input judgement → encoder or decoder with prompting." }],
      regularization: [{ name: "Prefix-LM", formula: "bidirectional prefix + causal suffix", note: "Used for conditioning on images or prompts." }, { name: "UL2 mixture of denoisers", formula: "mix span corruption + prefix LM", note: "One model trained with several objectives." }],
      hyperparameters: [{ name: "mask rate (MLM)", range: "15% - 40%", increasing: "More signal per sequence, harder task.", strategy: "15% classic; higher rates work for large models." }, { name: "mean span length (T5)", range: "3", increasing: "Harder reconstruction.", strategy: "T5 default: 15% corruption, mean span 3." }],
      metrics: ["GLUE/SuperGLUE (encoders)", "Perplexity and downstream evals (decoders)", "BLEU/ROUGE (seq2seq)"],
      typicalUses: ["Model selection"],
      diagnostics: ["A decoder without a causal mask during training gets near-zero loss: it is copying the next token.", "Encoder embeddings for retrieval need contrastive fine-tuning; raw MLM [CLS] vectors are poor."],
      advantages: ["Decoder-only: one model for generation and understanding via prompting", "Encoder-only: cheap, strong embeddings", "Encoder-decoder: efficient for long input → short output"],
      limitations: [{ name: "Encoder-only cannot generate", note: "no left-to-right factorisation", fix: "use a decoder." }, { name: "Decoder-only sees no right context", note: "for understanding tasks", fix: "scale + prompting, or bidirectional prefix." }],
      pitfalls: [{ problem: "Using a BERT checkpoint for text generation", solution: "Pick a causal LM." }, { problem: "Forgetting cross-attention masking of encoder padding", solution: "Mask padded encoder positions in cross-attention." }],
      workedExample: {
        setup: "T = 6 tokens.",
        steps: ["Bidirectional mask: 36 allowed pairs.", "Causal mask: 6·7/2 = 21 allowed pairs.", "Prefix-LM with prefix 3: rows 1–3 each see the 3 prefix tokens (9 pairs); rows 4, 5, 6 see 4, 5, 6 keys (15 pairs): 24 in total."],
        result: "36 vs 21 vs 24 attended pairs",
      },
      quickRef: [{ name: "BERT", formula: "bidirectional + MLM" }, { name: "GPT", formula: "causal + next token" }, { name: "T5", formula: "enc-dec + span corruption" }],
      code: `from transformers import pipeline
pipeline("fill-mask", model="answerdotai/ModernBERT-base")("The capital of France is [MASK].")
pipeline("text-generation", model="Qwen/Qwen3-0.6B")("The capital of France is")
pipeline("text2text-generation", model="google/flan-t5-base")("translate English to German: Hello")`,
      whyChain: [
        { q: "Why did decoder-only win for LLMs?", a: "One objective (next token) uses every token as a training signal, scales simply, supports generation natively, and with enough scale handles understanding tasks via prompting. One architecture for everything also simplifies serving." },
        { q: "Why are encoders still used?", a: "For embeddings and reranking they are smaller and faster per quality point, and bidirectional context helps when you only need to score or embed a fixed input." },
        { q: "What does cross-attention add?", a: "A dedicated path for the output to read the input at every layer, so the decoder doesn't need to hold the input in its own causal context, which is efficient for long input → short output tasks." },
      ],
    },
    mount,
  });
})();
