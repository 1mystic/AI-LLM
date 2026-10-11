(() => {
  const { ui, col, fmt, esc } = Lab;
  const M = {
    gpt35: {
      name: "GPT-3.5 (ChatGPT, 2022)", org: "OpenAI", c: 2,
      specs: [["released", "ChatGPT on Nov 30, 2022; gpt-3.5-turbo API Mar 1, 2023"], ["architecture", "decoder-only transformer (details undisclosed)"], ["parameters", "not disclosed (lineage: GPT-3, 175B)"], ["context", "4,096 tokens (later 16k variant)"], ["training", "GPT-3-style pre-training on text + code → SFT → reward model → PPO (InstructGPT recipe)"], ["weights", "closed"]],
      timeline: [["2018", "GPT-1 (117M)"], ["2019", "GPT-2 (1.5B)"], ["2020", "GPT-3 (175B, 300B tokens)"], ["2021", "Codex (code-davinci)"], ["Jan 2022", "InstructGPT paper (SFT + RLHF)"], ["2022", "text-davinci-002/003 ('GPT-3.5' series)"], ["Nov 2022", "ChatGPT launches"], ["Mar 2023", "gpt-3.5-turbo API; GPT-4"]],
      arch: [["token + learned position embeddings", 0], ["N × [masked multi-head attention → MLP (GELU)] pre-norm blocks (GPT-3: 96 layers, d = 12,288, 96 heads)", 1], ["dense (no MoE disclosed)", 2], ["unembedding → softmax over ~50k BPE tokens (cl100k for turbo)", 0]],
      recipe: [["pre-train", "GPT-3 style, text + code"], ["SFT", "human-written demonstrations"], ["reward model", "human rankings of outputs"], ["PPO", "optimise vs RM with KL"], ["chat", "dialogue format, safety tuning"]],
      notable: ["Turned a capable base model into a usable assistant mainly through post-training (InstructGPT showed a 1.3B RLHF model preferred over 175B GPT-3).", "Code pre-training (Codex lineage) is widely believed to have improved reasoning.", "Its launch made chat the default interface for LLMs; over 100M users within ~2 months (widely reported)."],
    },
    deepseek: {
      name: "DeepSeek V3 → R1 → V4", org: "DeepSeek", c: 0,
      specs: [["V3 (Dec 2024)", "671B total / 37B active MoE, 61 layers, MLA, 256 routed + 1 shared experts (top-8), MTP, FP8 training, 14.8T tokens, 128K context, 2.788M H800 GPU-hours"], ["R1 (Jan 2025)", "reasoning model from V3-Base via GRPO; R1-Zero (pure RL); distilled Qwen/Llama students; MIT licence"], ["V3.1 / V3.2 (2025)", "hybrid thinking/non-thinking; V3.2 adds DeepSeek Sparse Attention (learned top-k)"], ["V4 (Apr 2026)", "V4-Pro 1.6T / 49B active, V4-Flash 284B / 13B; 1M-token context; hybrid Compressed Sparse + Heavily Compressed Attention; mHC; Muon optimiser; FP4 experts + FP8; 32T+ tokens; MIT"], ["V4 reasoning modes", "non-think, think-high, think-max"], ["weights", "open (MIT for R1 and V4)"]],
      timeline: [["May 2024", "V2: MLA + DeepSeekMoE, 236B/21B"], ["Dec 2024", "V3: 671B/37B, FP8, MTP"], ["Jan 2025", "R1 + R1-Zero, GRPO; distilled models"], ["Aug 2025", "V3.1 hybrid thinking"], ["Sep–Dec 2025", "V3.2-Exp / V3.2 with DSA"], ["Apr 2026", "V4-Pro and V4-Flash (preview), 1M context"]],
      arch: [["token embedding (~129k vocab)", 0], ["attention: MLA (V2/V3) → DSA top-k (V3.2) → CSA + HCA compressed attention (V4)", 1], ["MoE MLP: shared expert + fine-grained routed experts, auxiliary-loss-free balancing", 3], ["residuals: standard (V3) → manifold-constrained hyper-connections (V4)", 4], ["MTP modules predict extra future tokens (also used for speculative decoding)", 5]],
      recipe: [["pre-train", "14.8T (V3) / 32T+ (V4) tokens, FP8"], ["long-context ext.", "YaRN to 128K (V3); 1M native (V4)"], ["SFT", "incl. reasoning data from R1"], ["RL (GRPO)", "verifiable + preference rewards"], ["distil / merge", "V4: domain experts → on-policy distillation"]],
      notable: ["Showed frontier-level results at a fraction of reported training cost, driving much of 2025's efficiency focus.", "Open-sourced the reasoning recipe (GRPO, R1-Zero) that many labs then adopted.", "Each generation attacks the KV-cache and attention cost: MLA → sparse attention → compressed attention for 1M tokens."],
    },
    claude: {
      name: "Claude (Anthropic)", org: "Anthropic", c: 6,
      specs: [["architecture", "transformer-based; parameter counts and architecture details not published"], ["alignment", "RLHF and Constitutional AI (RLAIF with a written constitution)"], ["reasoning", "hybrid: fast answers or extended thinking (from Claude 3.7 Sonnet, Feb 2025); effort controls on newer models"], ["context", "200K standard since Claude 3 (2024); 1M-token beta on some models (e.g. Opus 4.6 / Sonnet 4.6, 2026)"], ["agentic", "tool use, computer use (Oct 2024), Claude Code, MCP (Nov 2024), Agent Skills (Oct 2025)"], ["current family (Oct 2026)", "Claude Opus 5.5, Sonnet 5.5, Haiku 5.5; Mythos-tier models (Fable 5.1 / Mythos 5.1) above Opus"]],
      timeline: [["Dec 2022", "Constitutional AI paper"], ["Mar 2023", "Claude 1"], ["Jul 2023", "Claude 2 (100K context)"], ["Mar 2024", "Claude 3 family (vision, 200K)"], ["Jun–Oct 2024", "Claude 3.5 Sonnet; computer use; MCP (Nov)"], ["Feb 2025", "Claude 3.7 Sonnet: hybrid reasoning"], ["May 2025", "Claude 4 (Opus 4, Sonnet 4)"], ["Nov 2025", "Opus 4.5"], ["Jun 2026", "Claude 5 generation (Fable 5, Mythos 5)"], ["Sep–Oct 2026", "Opus 5.5, Sonnet 5.5, Haiku 5.5"]],
      arch: [["tokenizer, embeddings", 0], ["decoder-only transformer stack (details not public)", 1], ["multimodal input (images, PDFs)", 2], ["extended thinking: hidden reasoning tokens before the answer", 4], ["tool use and computer use via structured tool calls", 5]],
      recipe: [["pre-train", "large text/code corpus (undisclosed)"], ["SFT", "demonstrations"], ["preference training", "RLHF + Constitutional AI"], ["RL", "reasoning and agentic tasks (as described in model cards)"], ["safety evals", "responsible scaling policy, system cards"]],
      notable: ["Pioneered Constitutional AI: explicit written principles guiding AI feedback.", "Introduced the Model Context Protocol, now governed under the Linux Foundation's Agentic AI Foundation.", "Strong focus on coding and agentic use (Claude Code), with published system cards and safety levels."],
    },
    qwen: {
      name: "Qwen3 → Qwen3.5 (Alibaba)", org: "Alibaba Qwen", c: 4,
      specs: [["Qwen3 (Apr 2025)", "dense 0.6B–32B and MoE 30B-A3B, 235B-A22B; 36T tokens; 119 languages; switchable thinking/non-thinking; Apache 2.0"], ["Qwen3-Next (Sep 2025)", "80B-A3B; hybrid Gated DeltaNet + gated attention (3:1); MTP"], ["Qwen3.5 (Feb 2026)", "397B total / 17B active; 60 layers = 15 × (3 Gated DeltaNet + 1 gated attention), each followed by MoE"], ["Qwen3.5 MoE", "512 experts, 10 routed + 1 shared per token; vocab ≈ 248k"], ["Qwen3.5 context", "262K native, ~1M with YaRN; early-fusion vision; Apache 2.0"], ["since", "Qwen3.6 (35B-A3B, Apr 2026); Qwen3.8 (2.4T-A95B open weights, Aug 2026)"]],
      timeline: [["Sep 2023", "Qwen 1"], ["Jun 2024", "Qwen2 (dense + MoE)"], ["Sep 2024", "Qwen2.5"], ["Nov 2024", "QwQ reasoning preview"], ["Apr 2025", "Qwen3: hybrid thinking, MoE"], ["Sep 2025", "Qwen3-Next: Gated DeltaNet hybrid"], ["Feb 2026", "Qwen3.5-397B-A17B"], ["Aug 2026", "Qwen3.8 (2.4T-A95B open weights)"]],
      arch: [["token embedding (~248k vocab), early-fusion vision tokens", 0], ["3 × Gated DeltaNet (linear attention, fixed-size state) → MoE", 2], ["1 × gated attention (GQA, 32 Q / 2 KV heads, partial RoPE) → MoE", 1], ["MoE: 512 experts, 10 routed + 1 shared", 3], ["MTP head for speculative decoding", 5]],
      recipe: [["pre-train", "tens of trillions of tokens, multilingual + code"], ["long-context", "262K native; YaRN to ~1M"], ["SFT", "incl. long CoT cold start"], ["RL", "reasoning RL (GSPO for MoE stability)"], ["fusion", "thinking + non-thinking in one model"]],
      notable: ["Most widely used open-weight family for fine-tuning in 2025–26.", "Brought hybrid linear/full attention to a frontier-scale open model.", "One checkpoint serves both fast and thinking modes (chat template flag)."],
    },
  };
  function buildFrames(P) {
    const m = M[P.model];
    return [
      { phase: "overview", major: true, title: `${m.name}: key facts`, text: `Published facts only; where ${m.org} has not disclosed something, the card says so.`, tex: "", st: { v: "specs" } },
      { phase: "timeline", major: true, title: "Lineage and timeline", text: "Each release builds on the previous one; most changes target either capability (data, post-training) or cost (attention, MoE, precision).", tex: "", st: { v: "timeline" } },
      { phase: "arch", major: true, title: "Architecture at a glance", text: P.model === "claude" ? "Anthropic does not publish architecture details, so this view stays at the level of public capabilities." : P.model === "gpt35" ? "GPT-3.5's architecture is undisclosed; GPT-3's published configuration is the closest public reference." : "Components you can explore in other labs: MoE routing, efficient attention, MTP/speculative decoding, positional scaling.", tex: P.model === "deepseek" ? "\\text{V3: }671\\text{B total},\\ 37\\text{B active}\\quad\\text{V4-Pro: }1.6\\text{T},\\ 49\\text{B active}" : P.model === "qwen" ? "[3\\times\\text{GatedDeltaNet}+1\\times\\text{GatedAttn}]\\times15" : "", st: { v: "arch" } },
      { phase: "recipe", major: true, title: "Training recipe", text: "Pre-training gives knowledge; post-training (SFT, preference optimisation, RL) gives behaviour and reasoning.", tex: "", st: { v: "recipe" } },
      { phase: "notable", major: true, title: "Why it matters", text: "", tex: "", st: { v: "notable" } },
      { phase: "compare", major: true, title: "Side by side", text: "Comparing what is public about each family. Open-weight models (DeepSeek, Qwen) publish architectures; closed models (GPT-3.5, Claude) publish capabilities and system cards.", tex: "", st: { v: "compare" } },
    ];
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "cases", fps: 0.4, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "model family", html: ui.select("model", "case study", Object.entries(M).map(([k, v]) => [k, v.name]), "deepseek") + `<div class="note">Facts verified against model cards, papers and official announcements as of October 2026. Benchmarks are omitted on purpose: they change monthly; see the Benchmarks lab.</div>` }],
      phases: { overview: { label: "facts", color: 0 }, timeline: { label: "timeline", color: 4 }, arch: { label: "architecture", color: 1 }, recipe: { label: "recipe", color: 2 }, notable: { label: "impact", color: 3 }, compare: { label: "compare", color: 5 } },
      onFrame: render,
    });
    const P = () => ({ model: lab.val("model") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const m = M[P().model], el = lab.R("st"), v = f.st.v;
      if (v === "specs") el.innerHTML = `<table class="mini-table">${m.specs.map(([k, val]) => `<tr><td style="width:24%"><b>${esc(k)}</b></td><td>${esc(val)}</td></tr>`).join("")}</table>`;
      else if (v === "timeline") el.innerHTML = `<div class="timeline">${m.timeline.map(([y, t]) => `<div class="tl-item"><span class="tl-year">${esc(y)}</span>${esc(t)}</div>`).join("")}</div>`;
      else if (v === "arch") el.innerHTML = `<div style="display:flex;flex-direction:column;gap:6px;max-width:640px;margin:0 auto">${m.arch.map(([t, c], i) => `${i ? '<div style="text-align:center;color:var(--text-faint)">↓</div>' : ""}<div class="box" style="border-color:${col(c)};background:color-mix(in srgb, ${col(c)} 12%, var(--bg-raised))"><div style="font-size:12.5px">${esc(t)}</div></div>`).join("")}</div>`;
      else if (v === "recipe") el.innerHTML = LLM.pipe(m.recipe.map(([a, b], i) => ({ id: "r" + i, label: a, sub: b })), { done: m.recipe.map((_, i) => "r" + i) });
      else if (v === "notable") el.innerHTML = `<ul class="info-list">${m.notable.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`;
      else el.innerHTML = `<div class="scroll-x"><table class="mini-table"><tr><th></th><th>GPT-3.5</th><th>DeepSeek V3 / V4</th><th>Claude</th><th>Qwen3.5</th></tr><tr><td>weights</td><td>closed</td><td>open (MIT)</td><td>closed</td><td>open (Apache 2.0)</td></tr><tr><td>parameters</td><td>undisclosed</td><td>671B/37B · 1.6T/49B</td><td>undisclosed</td><td>397B/17B</td></tr><tr><td>attention</td><td>undisclosed (GPT-3: dense MHA)</td><td>MLA → DSA → CSA+HCA</td><td>undisclosed</td><td>3:1 Gated DeltaNet : gated attention</td></tr><tr><td>MLP</td><td>dense</td><td>MoE, 256 routed + 1 shared (V3)</td><td>undisclosed</td><td>MoE, 512 experts (10 + 1 active)</td></tr><tr><td>context</td><td>4K–16K</td><td>128K · 1M</td><td>200K (1M beta on some)</td><td>262K native, ~1M YaRN</td></tr><tr><td>reasoning</td><td>no</td><td>R1 / hybrid modes</td><td>extended thinking, effort</td><td>thinking / non-thinking</td></tr><tr><td>post-training</td><td>SFT + RLHF (PPO)</td><td>SFT + GRPO, distillation</td><td>RLHF + Constitutional AI + RL</td><td>SFT + RL (GSPO)</td></tr></table></div>`;
      lab.readout(`<div class="kv"><span>family</span><b>${esc(m.org)}</b><span>open weights</span><b>${["deepseek", "qwen"].includes(P().model) ? "yes" : "no"}</b></div>`);
    }
    lab.watch(["model"], () => rebuild());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("case-studies", {
    traits: { stage: "model", year: "2022", level: 1, math: 1, prod: 2, trend: true },
    tex: [
      { name: "Active vs total parameters (MoE)", tex: "N_{\\text{active}}=N_{\\text{shared}}+k\\cdot N_{\\text{expert}}" },
      { name: "MLA KV per token (DeepSeek-V3)", tex: "61\\times(512+64)\\times2\\ \\text{B}\\approx70\\ \\text{KB}" },
      { name: "Qwen3.5 layer pattern", tex: "15\\times[3\\times(\\text{GDN}\\to\\text{MoE})+1\\times(\\text{Attn}\\to\\text{MoE})]" },
    ],
    complexity: { train: "DeepSeek-V3: 2.788M H800 GPU-hours", predict: "∝ active parameters", memory: "∝ total parameters", note: "MoE decouples compute (active) from memory (total): DeepSeek V4-Pro computes like a ~49B model but must hold 1.6T parameters." },
    history: [
      { year: "2020", text: "<b>GPT-3</b> (OpenAI): 175B parameters, few-shot learning." },
      { year: "2022", text: "<b>InstructGPT</b>, then <b>ChatGPT</b> (GPT-3.5); <b>Constitutional AI</b> (Anthropic)." },
      { year: "2024", text: "<b>Claude 3</b>; <b>DeepSeek-V2/V3</b>; <b>Qwen2/2.5</b>." },
      { year: "2025", text: "<b>DeepSeek-R1</b>; <b>Claude 3.7 / 4</b>; <b>Qwen3</b> and <b>Qwen3-Next</b>." },
      { year: "2026", text: "<b>Qwen3.5</b> (Feb), <b>DeepSeek V4</b> (Apr), <b>Claude 5</b> generation (Jun–Oct), <b>Qwen3.8</b> (Aug)." },
    ],
    libraries: [["Hugging Face", "deepseek-ai/DeepSeek-V4-Pro, Qwen/Qwen3.5-397B-A17B (model cards with configs)"], ["APIs", "Anthropic, OpenAI, DeepSeek, Alibaba Cloud Model Studio"], ["vLLM / SGLang", "serve DeepSeek and Qwen MoE models"]],
    related: [{ id: "moe", why: "both open families are MoE" }, { id: "efficient-attention", why: "Qwen3.5 and DeepSeek V4 attention" }, { id: "gqa-mla", why: "MLA" }, { id: "grpo", why: "R1's training" }, { id: "rlhf", why: "GPT-3.5 and Claude alignment" }],
  });

  MLApp.register({
    id: "case-studies",
    name: "LLM Case Studies: GPT-3.5, DeepSeek, Claude, Qwen",
    category: "LLM Case Studies",
    tagline: "four families, verified facts only",
    isNew: true,
    description: "Pick a model family and step through its published facts, lineage, architecture, training recipe and impact: GPT-3.5 and the ChatGPT recipe, DeepSeek V3 → R1 → V4 (MLA, MoE, GRPO, 1M-token compressed attention), Claude (Constitutional AI, hybrid reasoning, MCP), and Qwen3 → Qwen3.5 (hybrid Gated DeltaNet + MoE). Ends with a side-by-side comparison.",
    info: {
      type: "Case studies - how specific production LLM families are built and trained, from public sources.",
      scenario: "Understanding design trade-offs in real models; choosing an open or closed model; interview and research background.",
      inputs: "Model cards, technical reports, official announcements (as of October 2026).",
      output: "A structured comparison of architecture, training and capabilities.",
      intuition: {
        definition: "Every frontier model combines the same building blocks (transformer blocks, attention variants, MoE, pre-training at scale, post-training with preferences and RL) with different choices. Looking at concrete families shows which choices matter and why.",
        steps: ["Read the spec card: size, active parameters, context, licence.", "Trace the lineage: what changed between versions and why.", "Map architecture choices to the cost they reduce (KV cache, FLOPs).", "Map post-training choices to the behaviour they create (chat, reasoning).", "Compare open-weight vs closed disclosure."],
        applications: ["Model selection", "Architecture research", "Fine-tuning planning (open weights)"],
      },
      math: [
        { title: "MoE active fraction", formula: "DeepSeek-V3 37/671 ≈ 5.5%; Qwen3.5 17/397 ≈ 4.3%", note: "Compute per token tracks active parameters." },
        { title: "Training compute (DeepSeek-V3)", formula: "≈ 6 × 37B × 14.8T ≈ 3.3 × 10²⁴ FLOPs", note: "Using active parameters." },
        { title: "Hybrid attention share", formula: "Qwen3.5: 15 of 60 layers keep a KV cache", note: "75% of layers have fixed-size state." },
      ],
      pipeline: [{ label: "GPT-3.5: dense + RLHF" }, { label: "Claude: CAI + hybrid reasoning" }, { label: "DeepSeek: MoE + MLA + GRPO" }, { label: "Qwen3.5: hybrid linear attention + MoE", accent: "green" }],
      assumptions: [{ name: "Public information is incomplete", why: "Closed labs don't publish architectures; open labs omit data details.", check: "Treat undisclosed items as unknown, not guessed." }],
      hyperparameters: [{ name: "context length", range: "4K (GPT-3.5) - 1M (DeepSeek V4)", increasing: "-", strategy: "Choose by task." }, { name: "active parameters", range: "13B - 95B (open MoE, 2026)", increasing: "Quality and cost per token.", strategy: "Match to latency budget." }],
      metrics: ["Benchmarks (see Evaluation)", "Cost per token", "Licence terms"],
      typicalUses: ["Model selection"],
      diagnostics: ["Be wary of third-party spec sites: verify against official model cards."],
      advantages: ["Concrete grounding for abstract techniques"],
      limitations: [{ name: "Fast-moving", note: "facts date quickly", fix: "check model cards for the latest versions." }],
      pitfalls: [{ problem: "Comparing total parameters of MoE and dense models", solution: "Compare active parameters for compute and total for memory." }, { problem: "Assuming leaked or rumoured specs", solution: "E.g. DeepSeek 'R2' was never released; GPT-3.5's size was never disclosed." }],
      workedExample: {
        setup: "DeepSeek-V3 vs a dense 70B model for serving.",
        steps: ["Compute per token: 37B active vs 70B → V3 needs ~half the FLOPs.", "Memory: 671B weights vs 70B → V3 needs ~10× the memory (FP8: ~671 GB).", "KV cache: MLA ~70 KB/token vs GQA-70B ~320 KB/token.", "So V3 suits large multi-GPU deployments with many users and long contexts."],
        result: "Cheaper per token, heavier to host",
      },
      quickRef: [{ name: "DeepSeek-V3", formula: "671B / 37B, MLA, MoE 256+1" }, { name: "DeepSeek V4-Pro", formula: "1.6T / 49B, 1M ctx" }, { name: "Qwen3.5", formula: "397B / 17B, GDN 3:1" }],
      code: `from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-397B-A17B")
print(cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok)`,
      whyChain: [
        { q: "Why did DeepSeek and Qwen both go MoE?", a: "MoE gives far more parameters (knowledge) per unit of compute; with good load balancing and expert parallelism it trains and serves more cheaply than an equally capable dense model." },
        { q: "Why hybrid linear attention in Qwen3.5?", a: "Linear (Gated DeltaNet) layers have constant memory per token, making very long contexts affordable, while a minority of full-attention layers preserve exact long-range recall." },
      ],
    },
    mount,
  });
})();
