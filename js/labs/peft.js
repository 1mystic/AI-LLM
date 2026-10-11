(() => {
  const { ui, col, fmt, esc } = Lab;
  const METHODS = {
    full: { name: "full fine-tuning", c: 1, params: (m) => m.N, note: "Update every weight. Best ceiling, highest memory (≈16 B/param with Adam), one full checkpoint per task, most forgetting." },
    bitfit: { name: "BitFit", c: 6, params: (m) => m.L * 10 * m.d, note: "Train only bias terms (Ben Zaken et al., 2021). Tiny, surprisingly decent on classification; models without biases (Llama) can't use it." },
    prompt: { name: "prompt tuning", c: 4, params: (m) => m.p * m.d, note: "Learn p soft token embeddings prepended to the input (Lester et al., 2021). Only input-level, so weak for small models, competitive at very large scale." },
    prefix: { name: "prefix tuning", c: 5, params: (m) => m.L * 2 * m.p * m.d, note: "Learn p virtual key/value vectors at every layer (Li & Liang, 2021): every attention layer attends to trainable 'context'. Uses up context length." },
    adapter: { name: "adapters", c: 3, params: (m) => m.L * 2 * 2 * m.d * m.b, note: "Insert small bottleneck MLPs (d → b → d) after sublayers (Houlsby et al., 2019). Adds latency at inference because they cannot be merged." },
    ia3: { name: "(IA)³", c: 0, params: (m) => m.L * (2 * m.d + m.ff), note: "Learn vectors that rescale keys, values and MLP activations (Liu et al., 2022): even fewer parameters than LoRA, mergeable." },
    lora: { name: "LoRA", c: 2, params: (m) => m.L * 7 * 2 * m.d * m.r, note: "Low-rank B·A beside each linear layer; mergeable, no latency, strong quality: the de facto standard." },
  };
  function buildFrames(P) {
    const frames = [];
    frames.push({ phase: "intro", major: true, title: "Where can we add trainable parameters?", text: "A frozen transformer block offers several insertion points: the input sequence, every attention layer's keys and values, the outputs of sublayers, the linear layers themselves, and per-channel scales. Each PEFT method picks one.", tex: "\\theta=\\theta_0\\ (\\text{frozen})\\ \\cup\\ \\phi\\ (\\text{small, trainable})", st: { m: null } });
    Object.entries(METHODS).forEach(([k, m], i) => frames.push({ phase: "method", major: i === 0, title: `${m.name}: ${LLM.fmtNum(m.params(P))} trainable parameters (${((m.params(P) / P.N) * 100).toPrecision(2)}%)`, text: m.note, tex: { full: "\\theta\\leftarrow\\theta-\\eta\\nabla\\mathcal L", bitfit: "b\\leftarrow b-\\eta\\nabla_b\\mathcal L", prompt: "[P_1,\\dots,P_p;\\ E(x)]", prefix: "K_\\ell=[P^K_\\ell;\\,K_\\ell],\\ V_\\ell=[P^V_\\ell;\\,V_\\ell]", adapter: "h\\leftarrow h+W_{\\uparrow}\\,\\sigma(W_{\\downarrow}h)", ia3: "k\\odot l_k,\\ v\\odot l_v,\\ \\phi(W_1x)\\odot l_{ff}", lora: "W_0+\\tfrac{\\alpha}{r}BA" }[k], st: { m: k } }));
    frames.push({ phase: "decide", major: true, title: "Fine-tune, prompt, or retrieve?", text: "Fine-tuning changes behaviour (format, style, skills, tone). It is a poor way to add frequently changing facts: use retrieval (RAG) for knowledge and prompting for quick iteration. Many production systems combine all three.", tex: "", st: { m: "decide" } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "peft", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "base model (Llama-3-8B-like)", html: ui.range("r", "LoRA rank", 2, 64, 2, 16) + ui.range("p", "prompt / prefix length", 4, 128, 4, 20) + ui.range("b", "adapter bottleneck", 8, 256, 8, 64) },
      ],
      phases: { intro: { label: "insertion points", color: 0 }, method: { label: "methods", color: 2 }, decide: { label: "decision", color: 3 } },
      panels: [{ id: "bars", title: "trainable parameters (log scale)", html: `<div data-r="bars"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ N: 8e9, L: 32, d: 4096, ff: 14336, r: lab.val("r"), p: lab.val("p"), b: lab.val("b") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); bars(); }
    function bars(on) {
      const p = P();
      const items = Object.entries(METHODS).map(([k, m]) => ({ l: m.name, v: Math.log10(m.params(p)), text: LLM.fmtNum(m.params(p)), color: col(m.c), on: k === on }));
      lab.R("bars").innerHTML = LLM.pbars(items, { max: Math.log10(p.N), w: 360, pct: false });
    }
    function render(f) {
      const k = f.st.m, el = lab.R("st");
      bars(k);
      if (k === "decide") {
        el.innerHTML = `<div class="branch"><div class="branch-q">What do you need to change?</div><div class="branch-arms"><div class="branch-arm accent-green"><div class="branch-when">knowledge that changes, or must be cited</div><div class="branch-then">RAG / tools</div><div class="branch-note">update the index, not the model</div></div><div class="branch-arm"><div class="branch-when">a task you can describe with examples</div><div class="branch-then">prompting (+ few-shot)</div><div class="branch-note">cheapest; iterate in minutes</div></div><div class="branch-arm accent-red"><div class="branch-when">consistent format, style, domain skill, latency/cost of a smaller model</div><div class="branch-then">fine-tune (LoRA first)</div><div class="branch-note">needs data and evals</div></div></div></div>`;
        return;
      }
      const hl = (key) => k === key ? `style="border-color:${col(METHODS[key].c)};background:color-mix(in srgb, ${col(METHODS[key].c)} 18%, var(--bg-raised));opacity:1"` : "";
      const isFull = k === "full";
      const block = (name, key, sub) => `<div class="pipe-node${isFull ? " on" : ""}" ${key ? hl(key) : ""} style="${isFull ? "" : "opacity:.85"}"><b>${name}</b>${sub ? `<span>${sub}</span>` : ""}</div>`;
      el.innerHTML = `<div class="sub-cap">one frozen transformer block (repeated L = 32 times) · coloured = trainable for <b>${k ? METHODS[k].name : "—"}</b></div>
      <div style="display:grid;grid-template-columns:150px 1fr 150px;gap:10px;align-items:center">
        <div style="display:flex;flex-direction:column;gap:6px">${block("soft prompt tokens", "prompt", "p × d at input")}${block("prefix K/V", "prefix", "p × d per layer")}</div>
        <div style="display:flex;flex-direction:column;gap:6px">
          ${block("input embeddings", null, "frozen")}
          ${block("RMSNorm → q, k, v, o projections", k === "lora" ? "lora" : k === "ia3" ? "ia3" : k === "bitfit" ? "bitfit" : null, k === "lora" ? "+ B·A beside each" : k === "ia3" ? "k ⊙ l_k, v ⊙ l_v" : k === "bitfit" ? "biases only" : "W_q, W_k, W_v, W_o")}
          ${block("adapter (bottleneck)", "adapter", "d → b → d")}
          ${block("RMSNorm → gate, up, down (MLP)", k === "lora" ? "lora" : k === "ia3" ? "ia3" : k === "bitfit" ? "bitfit" : null, k === "lora" ? "+ B·A beside each" : k === "ia3" ? "activations ⊙ l_ff" : "SwiGLU")}
          ${block("adapter (bottleneck)", "adapter", "d → b → d")}
        </div>
        <div class="box"><h5>${k ? METHODS[k].name : "PEFT"}</h5><div style="font-size:12px">${k ? METHODS[k].note : "Step through the methods to see where each one trains."}</div></div>
      </div>`;
      const p = P();
      lab.readout(k ? `<div class="kv"><span>trainable</span><b>${LLM.fmtNum(METHODS[k].params(p))}</b><span>share of 8B</span><b>${((METHODS[k].params(p) / p.N) * 100).toPrecision(2)}%</b><span>mergeable</span><b>${["lora", "ia3", "bitfit", "full"].includes(k) ? "yes" : "no"}</b><span>uses context</span><b>${["prompt", "prefix"].includes(k) ? "yes" : "no"}</b></div>` : "–");
    }
    lab.watch(["r", "p", "b"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("peft", {
    traits: { stage: "training", year: "2019", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Adapter", tex: "h\\leftarrow h+W_{\\text{up}}\\,\\sigma(W_{\\text{down}}h),\\ W_{\\text{down}}\\in\\mathbb R^{b\\times d}" },
      { name: "Prefix tuning", tex: "\\operatorname{Attn}(Q,[P_K;K],[P_V;V])" },
      { name: "Prompt tuning", tex: "\\tilde X=[P;\\,E(x)],\\ P\\in\\mathbb R^{p\\times d}" },
      { name: "(IA)³", tex: "\\operatorname{softmax}\\Big(\\frac{Q(l_k\\odot K)^\\top}{\\sqrt d}\\Big)(l_v\\odot V)" },
    ],
    complexity: { train: "base forward/backward + tiny update", predict: "0 (mergeable) to small overhead (adapters, prefixes)", memory: "base + O(\\text{adapter})\\ \\text{state}", note: "All PEFT methods still need the base model's forward and backward passes; savings come from optimizer state, gradients for frozen weights, and storage." },
    history: [
      { year: "2019", text: "<b>Houlsby et al.</b>: adapters." },
      { year: "2021", text: "<b>Li & Liang</b>: prefix tuning; <b>Lester et al.</b>: prompt tuning ('the power of scale'); <b>Hu et al.</b>: LoRA; <b>Ben Zaken et al.</b>: BitFit." },
      { year: "2022", text: "<b>Liu et al.</b>: (IA)³ / T-Few." },
      { year: "2023", text: "<b>QLoRA</b> makes PEFT on quantised bases mainstream; Hugging Face PEFT library unifies methods." },
    ],
    libraries: [["PEFT", "LoraConfig, PrefixTuningConfig, PromptTuningConfig, IA3Config"], ["adapters (AdapterHub)", "model.add_adapter('task', config='seq_bn')"]],
    related: [{ id: "lora", why: "the most used method" }, { id: "rag-pipeline", why: "the alternative for knowledge" }, { id: "prompting", why: "the zero-training option" }, { id: "distillation", why: "another way to specialise" }],
  });

  MLApp.register({
    id: "peft",
    name: "PEFT Zoo & Fine-tune vs Prompt vs RAG",
    category: "Fine-tuning",
    tagline: "adapters, prefixes, soft prompts, (IA)³, LoRA",
    description: "See exactly where each parameter-efficient fine-tuning method adds trainable parameters to a frozen transformer block (soft prompts, prefix keys/values, adapters, (IA)³ scales, BitFit biases, LoRA), compare their sizes for an 8B model, and use the decision chart for choosing fine-tuning, prompting or retrieval.",
    info: {
      type: "Method family - fine-tuning a small number of new or selected parameters while freezing the base model.",
      scenario: "Adapting large models with limited compute and storage, keeping one base model for many tasks.",
      inputs: "A frozen base model, task data, a choice of PEFT method and size.",
      output: "Small task-specific parameter sets (KB to MB).",
      intuition: {
        definition: "Full fine-tuning rewrites billions of numbers per task. PEFT keeps the base model fixed and learns a small add-on: virtual tokens at the input, virtual keys and values in every layer, small bottleneck layers, scaling vectors, or low-rank weight updates.",
        steps: ["Freeze the base model.", "Choose where to insert trainable parameters.", "Train only those on the task.", "Store per-task add-ons; merge if the method allows."],
        applications: ["Multi-task deployments", "On-device personalisation", "Research with limited GPUs"],
      },
      math: [
        { title: "Trainable fraction", formula: "|φ| / |θ₀| ≈ 0.001% – 1%", note: "Depends on method and size." },
        { title: "Mergeable methods", formula: "LoRA, (IA)³, BitFit", note: "Linear changes fold into weights." },
        { title: "Context-consuming", formula: "prompt / prefix tuning", note: "Use part of the context window." },
      ],
      pipeline: [{ label: "frozen base" }, { label: "insert φ" }, { label: "train φ" }, { label: "store / merge", accent: "green" }],
      assumptions: [{ name: "Base has the needed knowledge", why: "PEFT mostly redirects existing capability.", check: "Large domain shifts may need continued pre-training." }],
      hyperparameters: [{ name: "size (rank / length / bottleneck)", range: "-", increasing: "Capacity and memory.", strategy: "Start small, scale until quality plateaus." }],
      metrics: ["Task quality vs full fine-tune", "Parameters and memory", "Inference overhead"],
      typicalUses: ["Fine-tuning on a budget"],
      diagnostics: ["Prompt tuning underperforms on small models → switch to LoRA."],
      advantages: ["Cheap training and storage", "Less forgetting", "Many tasks per base model"],
      limitations: [{ name: "Ceiling below full FT for big shifts", note: "", fix: "higher rank or full FT." }, { name: "Some methods add latency", note: "adapters, prefixes", fix: "prefer mergeable methods." }],
      pitfalls: [{ problem: "Fine-tuning to add fast-changing facts", solution: "Use RAG; fine-tuned facts go stale and are hard to update." }],
      workedExample: {
        setup: "8B model, 32 layers, d = 4096.",
        steps: ["Prompt tuning, 20 tokens: 20 × 4096 = 82k params.", "Prefix tuning, 20 tokens: 32 × 2 × 20 × 4096 = 5.2M.", "LoRA r = 16 on 7 projections (square approx.): 32 × 7 × 2 × 4096 × 16 = 29M (0.37%).", "Full fine-tuning: 8B."],
        result: "82k → 5M → 29M → 8B trainable",
      },
      quickRef: [{ name: "LoRA", formula: "W + BA" }, { name: "Prefix", formula: "[P_K;K], [P_V;V]" }, { name: "Prompt", formula: "[P; E(x)]" }],
      code: `from peft import PromptTuningConfig, PrefixTuningConfig, IA3Config, LoraConfig, get_peft_model
cfg = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear")
# cfg = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=20)
# cfg = PrefixTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=20)
model = get_peft_model(base_model, cfg); model.print_trainable_parameters()`,
      whyChain: [
        { q: "Why is RAG preferred for knowledge?", a: "Facts change and must be attributable. Updating an index is instant and auditable; re-fine-tuning is slow, and models trained on new facts may still hallucinate them." },
        { q: "Why did LoRA win over adapters and prefixes?", a: "It reaches near full-FT quality, merges into the weights so inference is unchanged, and does not consume context." },
      ],
    },
    mount,
  });
})();
