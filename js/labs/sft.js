(() => {
  const { ui, col, fmt, esc } = Lab;
  const CONVOS = {
    router: [{ role: "system", text: "You are a helpful assistant." }, { role: "user", text: "How do I reset my router?" }, { role: "assistant", text: "Hold the reset button for 10 seconds, then wait for the lights to restart." }],
    math: [{ role: "system", text: "You are a careful maths tutor." }, { role: "user", text: "What is 17 × 6?" }, { role: "assistant", text: "17 × 6 = 102." }],
    multi: [{ role: "system", text: "You are concise." }, { role: "user", text: "Capital of Japan?" }, { role: "assistant", text: "Tokyo." }, { role: "user", text: "And of Italy?" }, { role: "assistant", text: "Rome." }],
  };
  const TEMPLATES = {
    chatml: { name: "ChatML (Qwen, many open models)", render: (m) => m.flatMap((x) => [{ t: "<|im_start|>", s: 1 }, { t: x.role, r: x.role, h: 1 }, { t: "\n", h: 1 }, ...words(x.text, x.role), { t: "<|im_end|>", s: 1, r: x.role, end: 1 }, { t: "\n" }]) },
    llama3: { name: "Llama 3 header format", render: (m) => [{ t: "<|begin_of_text|>", s: 1 }].concat(m.flatMap((x) => [{ t: "<|start_header_id|>", s: 1 }, { t: x.role, r: x.role, h: 1 }, { t: "<|end_header_id|>", s: 1 }, { t: "\n\n", h: 1 }, ...words(x.text, x.role), { t: "<|eot_id|>", s: 1, r: x.role, end: 1 }])) },
  };
  function words(text, role) { return (text.match(/\S+|\s+/g) || []).filter((w) => w.trim()).map((w, i) => ({ t: (i ? " " : "") + w, r: role })); }
  function buildFrames(P) {
    const conv = CONVOS[P.conv];
    const toks = TEMPLATES[P.tpl].render(conv);
    // label = next token; trainable if the *target* token belongs to an assistant turn (content or its end token)
    const labels = toks.map((t, i) => toks[i + 1]);
    const train = labels.map((l) => !!l && (P.allTok ? true : l.r === "assistant" && !l.h));
    const frames = [];
    frames.push({ phase: "data", major: true, title: "SFT data: conversations written (or curated) to show the model how to behave", text: "A base model only continues text. Supervised fine-tuning shows it thousands to millions of example dialogues (instructions with ideal answers, multi-turn chats, tool use, refusals) so it learns the assistant role.", tex: "\\mathcal D=\\{(x^{(i)},y^{(i)})\\}", st: { v: "chat" } });
    frames.push({ phase: "template", major: true, title: `Apply the chat template: ${TEMPLATES[P.tpl].name}`, text: "Special tokens mark where each role's turn starts and ends. The model must be trained and served with the identical template, which is why tokenizers ship a chat_template.", tex: "\\texttt{apply\\_chat\\_template(messages)}", st: { v: "toks", toks, show: "plain" } });
    frames.push({ phase: "mask", major: true, title: P.allTok ? "Labels: every token is a training target (prompt loss on)" : "Labels: only assistant tokens are training targets", text: P.allTok ? "Training on prompt tokens too wastes capacity on predicting user text and system boilerplate; most recipes mask them." : "Inputs are the whole sequence; targets are shifted by one. Positions whose target is system/user text get label −100 (ignored by cross-entropy), so the model learns to produce answers, not questions. The end-of-turn token IS trained, so the model learns to stop.", tex: "\\mathcal L=-\\sum_t m_t\\log p_\\theta(x_{t+1}\\mid x_{\\le t}),\\quad m_t=\\mathbb 1[x_{t+1}\\in\\text{assistant}]", st: { v: "toks", toks, train, show: "mask" } });
    const n = train.filter(Boolean).length;
    const L0 = toks.map((t, i) => (train[i] ? 2 + 4 * (LLM.hash(t.t + i) % 100) / 100 : null));
    for (let e = 0; e <= P.epochs; e++) {
      const losses = L0.map((l, i) => (l == null ? null : 0.15 + (l - 0.15) * Math.exp(-e / (1.2 + (i % 3)))));
      const mean = losses.filter((x) => x != null).reduce((a, b) => a + b, 0) / n;
      frames.push({ phase: "train", major: e === 0, title: `Epoch ${e}: mean loss on ${n} target tokens = ${fmt(mean, 3)}`, text: e === 0 ? "Per-token cross-entropy on the targets (illustrative values). Typical SFT: 1–3 epochs, learning rate ~1e-5 for full fine-tuning (higher for LoRA)." : e >= 3 ? "More epochs on a small set memorise the exact answers (training loss → 0) and can erode general skills; quality and diversity of data matter more than volume." : "Loss falls fastest on formulaic tokens (template, short answers) and slowest on content the base model didn't know.", tex: "\\theta\\leftarrow\\theta-\\eta\\nabla_\\theta\\mathcal L_{\\text{SFT}}", st: { v: "toks", toks, train, losses, show: "loss" }, m: { loss: mean } });
    }
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "sft", fps: 0.9, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      legend: ui.legend([["var(--series-3)", "trained target"], ["var(--bg-inset)", "masked (label −100)"], ["var(--series-2)", "special token"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "example", html: ui.select("conv", "conversation", [["router", "single turn"], ["math", "maths answer"], ["multi", "multi-turn"]], "router") + ui.select("tpl", "chat template", Object.entries(TEMPLATES).map(([k, v]) => [k, v.name]), "chatml") },
        { title: "training", html: ui.check("allTok", "also train on prompt tokens", false) + ui.range("epochs", "epochs", 1, 5, 1, 3) },
      ],
      phases: { data: { label: "data", color: 0 }, template: { label: "template", color: 4 }, mask: { label: "loss mask", color: 1 }, train: { label: "training", color: 2 } },
      panels: [{ id: "pipe", title: "where SFT sits in post-training", html: LLM.pipe([{ id: "pt", label: "pre-training", sub: "next token, 10T+ tokens" }, { id: "sft", label: "SFT", sub: "demonstrations" }, { id: "pref", label: "preference / RL", sub: "RLHF, DPO, GRPO" }, { id: "ship", label: "assistant", sub: "chat model" }], { active: "sft", done: ["pt"] }) + `<div class="note" style="margin-top:8px">InstructGPT used ~13k SFT demonstrations; modern open recipes (Tülu 3, SmolTalk) use hundreds of thousands to millions, much of it synthetic.</div>` }],
      charts: [{ id: "loss", title: "SFT loss on target tokens (illustrative)", series: [{ key: "loss", label: "loss", color: col(1) }] }],
      onFrame: render,
    });
    const P = () => ({ conv: lab.val("conv"), tpl: lab.val("tpl"), allTok: lab.val("allTok"), epochs: lab.val("epochs") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.v === "chat") el.innerHTML = LLM.chat(CONVOS[P().conv]);
      else {
        const items = st.toks.map((t, i) => {
          const tr = st.train ? st.train[i] : null;
          let cls = t.s ? "special" : "";
          let style = "";
          if (st.show !== "plain") { if (tr) cls += " ok"; else cls += " mask"; }
          if (t.s) style = "color:var(--series-2)";
          const loss = st.losses && st.losses[i] != null ? st.losses[i] : null;
          return `<span class="tk ${t.r === "assistant" ? "tk-c2" : t.r === "user" ? "tk-c0" : t.r === "system" ? "tk-c4" : "tk-c6"} ${cls}" style="${style}" title="target: ${esc(st.toks[i + 1] ? st.toks[i + 1].t : "(end)")}${loss != null ? ` · loss ${loss.toFixed(2)}` : tr === false ? " · masked" : ""}">${esc(t.t).replace(/\n/g, "↵")}${loss != null ? `<sub style="color:var(--series-1)">${loss.toFixed(1)}</sub>` : ""}</span>`;
        }).join("");
        el.innerHTML = `<div class="sub-cap">${st.show === "plain" ? "templated token sequence (colour = role)" : st.show === "mask" ? "position t is trained if its next token is assistant text · hover for the target" : "per-token loss on trained positions (subscript)"}</div><div class="tk-strip">${items}</div>` + (st.show !== "plain" ? `<div class="sub-cap" style="margin-top:12px">trained positions: ${st.train.filter(Boolean).length} of ${st.toks.length}</div>` : "");
      }
      lab.readout(`<div class="kv"><span>template</span><b>${P().tpl}</b><span>loss on prompt</span><b>${P().allTok ? "yes" : "no (masked)"}</b></div>`);
    }
    lab.watch(["conv", "tpl", "allTok", "epochs"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("sft", {
    traits: { stage: "training", year: "2022", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "SFT objective", tex: "\\mathcal L_{\\text{SFT}}=-\\mathbb E_{(x,y)\\sim\\mathcal D}\\sum_{t=1}^{|y|}\\log p_\\theta(y_t\\mid x,y_{<t})" },
      { name: "Loss masking", tex: "\\text{label}_t=\\begin{cases}x_{t+1}&\\text{assistant}\\\\-100&\\text{otherwise}\\end{cases}" },
    ],
    complexity: { train: "O(\\text{tokens}\\times 6N)", predict: "-", memory: "\\text{as pre-training (full) or adapters only (LoRA)}", note: "SFT is cheap relative to pre-training: thousands to millions of examples instead of trillions of tokens." },
    history: [
      { year: "2021", text: "<b>Wei et al.</b>: FLAN, instruction tuning on many NLP tasks improves zero-shot ability; <b>Sanh et al.</b>: T0." },
      { year: "2022", text: "<b>Ouyang et al.</b>: InstructGPT (SFT → reward model → PPO); ChatGPT follows in November." },
      { year: "2023", text: "<b>Alpaca</b> (52k synthetic instructions), <b>Vicuna</b> (ShareGPT chats); <b>Zhou et al.</b>: LIMA, 1,000 curated examples go a long way." },
      { year: "2024", text: "<b>Tülu 3</b> (AI2) publishes a full open post-training recipe; synthetic SFT data from stronger models becomes standard." },
      { year: "2025", text: "Reasoning SFT: long chain-of-thought traces distilled from reasoning models (e.g. DeepSeek-R1 distills into Qwen/Llama students)." },
    ],
    libraries: [["TRL", "SFTTrainer(model, train_dataset=ds, args=SFTConfig(assistant_only_loss=True))"], ["Hugging Face", "tokenizer.apply_chat_template(messages, tokenize=False)"], ["Axolotl / LLaMA-Factory / Unsloth", "config-driven SFT and LoRA"]],
    related: [{ id: "rlhf", why: "the next stage" }, { id: "lora", why: "cheap SFT" }, { id: "tokenization", why: "special tokens" }, { id: "distillation", why: "synthetic SFT data from teachers" }],
  });

  MLApp.register({
    id: "sft",
    name: "SFT & Instruction Tuning",
    category: "Post-training & Alignment",
    tagline: "chat templates, loss masks, demonstrations",
    description: "Turn a conversation into training data: apply a real chat template (ChatML or Llama 3's header format), see special tokens and role boundaries, mask the loss so only assistant tokens (and the end-of-turn token) are learned, and watch per-token loss fall over epochs.",
    info: {
      type: "Post-training - supervised fine-tuning of a pre-trained model on example conversations (instruction tuning).",
      scenario: "The first post-training step for every chat model; also domain adaptation (support bots, coding assistants) and teaching formats like tool calls.",
      inputs: "A base model; a dataset of conversations with ideal assistant responses.",
      output: "An instruction-following model that responds in the assistant role and stops at the end of its turn.",
      intuition: {
        definition: "Pre-training teaches knowledge and language; SFT teaches behaviour. The model is trained with the same next-token loss, but only on the assistant's parts of curated dialogues, rendered in a fixed chat template, so it learns to answer, follow instructions and stop.",
        steps: ["Collect or generate high-quality conversations.", "Render with the chat template (special tokens per role).", "Mask the loss on system/user tokens.", "Fine-tune for 1–3 epochs at a small learning rate.", "Evaluate on held-out prompts; follow with preference training."],
        applications: ["Chat assistants", "Tool-use and JSON formats", "Domain experts (legal, medical, support)", "Distilling reasoning traces into smaller models"],
      },
      math: [
        { title: "Objective", formula: "−Σ log p(y_t | x, y_{<t})", note: "Next-token cross-entropy on the response only." },
        { title: "Mask", formula: "label −100 on non-assistant targets", note: "PyTorch cross_entropy ignores index −100." },
        { title: "Stop token", formula: "train on <|im_end|> / <|eot_id|>", note: "Otherwise the model never learns to stop." },
      ],
      pipeline: [{ label: "conversations" }, { label: "chat template" }, { label: "tokenise" }, { label: "mask labels" }, { label: "fine-tune", accent: "green" }],
      decisionFunction: { text: "p_θ(y | x) after SFT ≈ distribution of demonstrated answers", mechanism: "Maximum likelihood imitation of the demonstrations: the model can only be as good as its examples." },
      lossFunction: { text: "L = −Σ_t m_t log p(x_{t+1} | x_{≤t})", mechanism: "The same loss as pre-training, gated by the assistant mask." },
      assumptions: [{ name: "Demonstrations are high quality", why: "SFT imitates, including mistakes.", check: "Review samples; LIMA showed curation beats volume." }, { name: "Template consistency", why: "Mismatched templates degrade quality.", check: "Use tokenizer.apply_chat_template for both training and serving." }],
      regularization: [{ name: "Packing", formula: "concatenate examples to fill sequences", note: "Mask attention across example boundaries." }, { name: "NEFTune", formula: "noise on embeddings during SFT", note: "Small quality gains reported." }, { name: "LoRA SFT", formula: "train adapters only", note: "Cheap; less forgetting." }],
      hyperparameters: [{ name: "learning rate", range: "5e-6 - 2e-5 (full), 1e-4 - 3e-4 (LoRA)", increasing: "Faster adaptation, more forgetting.", strategy: "Cosine with short warm-up." }, { name: "epochs", range: "1 - 3", increasing: "Memorisation.", strategy: "Stop on validation loss / evals." }, { name: "data size", range: "1k - 10M", increasing: "Coverage.", strategy: "Quality and diversity first." }],
      metrics: ["Validation loss on assistant tokens", "Instruction-following evals (IFEval)", "Chat win-rates (LLM-as-judge)", "Regression checks on base capabilities"],
      typicalUses: ["Chat models", "Format teaching"],
      diagnostics: ["Model never stops → end-of-turn token not trained.", "Model repeats the user's question → prompt tokens not masked.", "Benchmarks drop after SFT → catastrophic forgetting; mix in general data or use LoRA."],
      advantages: ["Simple, stable, cheap", "Directly controls format and style", "Strong base for preference training"],
      limitations: [{ name: "Imitation ceiling", note: "cannot exceed demonstrations", fix: "preference optimisation and RL." }, { name: "Exposure bias", note: "trained on perfect prefixes only", fix: "RL on the model's own samples." }, { name: "Hallucination", note: "imitating confident answers the model doesn't know encourages guessing", fix: "include 'I don't know' examples, RL for honesty." }],
      pitfalls: [{ problem: "Wrong template at inference", solution: "Always use the model's own chat_template." }, { problem: "Duplicated system prompts in packed data", solution: "Build examples carefully; check token counts." }],
      workedExample: {
        setup: "ChatML: <|im_start|>user\\nHi<|im_end|>\\n<|im_start|>assistant\\nHello!<|im_end|>",
        steps: ["Inputs: all tokens. Targets: inputs shifted left by one.", "Positions whose target is 'user', 'Hi', the user's <|im_end|>, 'assistant' header… get −100.", "Positions whose targets are 'Hello', '!' and the final <|im_end|> are trained.", "So the loss averages over 3 targets, not ~12."],
        result: "Only the answer and its stop token are learned",
      },
      quickRef: [{ name: "Loss", formula: "masked next-token CE" }, { name: "Ignore index", formula: "−100" }, { name: "Train", formula: "1–3 epochs" }],
      code: `msgs = [{"role": "user", "content": "How do I reset my router?"},
        {"role": "assistant", "content": "Hold reset for 10 seconds."}]
text = tok.apply_chat_template(msgs, tokenize=False)
from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(model=model, train_dataset=ds,
                     args=SFTConfig(assistant_only_loss=True, num_train_epochs=2, learning_rate=1e-5))
trainer.train()`,
      whyChain: [
        { q: "Why mask the prompt?", a: "The goal is to model p(answer | prompt). Training on user text spends capacity predicting questions and system boilerplate, and can make the model imitate users." },
        { q: "Why does SFT alone not make a great assistant?", a: "It imitates demonstrations but gets no signal about which of its own possible answers are better or worse; preference training and RL provide that comparative signal." },
      ],
    },
    mount,
  });
})();
