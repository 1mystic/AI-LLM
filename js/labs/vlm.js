(() => {
  const { ui, col, fmt, esc } = Lab;
  const ARCH = {
    proj: { name: "encoder + projector (LLaVA-style)", c: 0, note: "Vision encoder → small MLP → visual tokens placed directly in the LLM's input sequence. Simple, strong, and the most common open design (LLaVA, Qwen-VL, InternVL, Gemma 3)." },
    xattn: { name: "cross-attention (Flamingo-style)", c: 4, note: "Visual features stay outside the token sequence. New gated cross-attention layers inserted between frozen LLM blocks let text tokens look at them (Flamingo; Llama 3.2 Vision). Keeps the text model intact and context short." },
    native: { name: "native early fusion", c: 3, note: "One transformer trained from the start on interleaved text and image tokens (discrete VQ codes as in Chameleon, or continuous patches). Can also generate images. Proprietary frontier models are widely believed to be natively multimodal, but their architectures are not published." },
  };
  const STRAT = {
    fixed: { short: "resize 336²", name: "resize to 336² (LLaVA-1.5)", tok: (w, h) => 576, desc: "Squash every image to 336×336: (336/14)² = 576 tokens. Cheap, but small text becomes unreadable and aspect ratio is lost." },
    tiles: { short: "tiles + thumb", name: "tiles + thumbnail (LLaVA-NeXT 'anyres')", tok: (w, h) => { const gx = Math.min(2, Math.ceil(w / 336)), gy = Math.min(2, Math.ceil(h / 336)); return (gx * gy + 1) * 576; }, desc: "Split into up to 2×2 crops of 336², encode each separately, plus a low-res overview: up to 5 × 576 = 2,880 tokens." },
    dyn: { short: "native + merge", name: "native res + 2×2 merge (Qwen2-VL-style)", tok: (w, h) => Math.ceil(h / 28) * Math.ceil(w / 28), desc: "Encode at (near) native resolution with 14-px patches, then merge each 2×2 group into one token: one token per 28×28 pixels, with min/max pixel budgets." },
  };
  const RES = { s: [336, 336, "336 × 336 photo"], m: [672, 672, "672 × 672 photo"], doc: [896, 1344, "896 × 1344 document page"], wide: [1920, 1080, "1920 × 1080 screenshot"] };

  function buildFrames(P) {
    const [w, h] = RES[P.res], A = ARCH[P.arch], S = STRAT[P.strat];
    const nTok = S.tok(w, h);
    const ctxTok = P.arch === "xattn" ? 0 : nTok;
    const frames = [];
    frames.push({ phase: "input", major: true, title: "Input: an image plus a question", text: `“What is the total on this invoice?” The image is ${w}×${h} pixels. The model has to read small printed text, which is exactly where resolution matters.`, tex: "", st: { show: "input" } });
    frames.push({ phase: "encode", major: true, title: "Vision encoder: image → patch features", text: "A ViT (typically a SigLIP- or CLIP-family encoder, 14-px patches) turns the image into a grid of feature vectors. It was pre-trained contrastively, so its features already line up with language concepts.", tex: "V=\\text{ViT}(x)\\in\\mathbb R^{N\\times d_v}", st: { show: "encode" } });
    frames.push({ phase: "encode", title: `Token strategy: ${S.name} → ${nTok.toLocaleString()} visual tokens`, text: S.desc, tex: P.strat === "dyn" ? `N=\\lceil ${h}/28\\rceil\\cdot\\lceil ${w}/28\\rceil=${nTok}` : P.strat === "tiles" ? "N=(\\#\\text{tiles}+1)\\times 576" : "N=(336/14)^2=576", st: { show: "tokens" } });
    frames.push({ phase: "connect", major: true, title: `Connector: ${A.name}`, text: A.note, tex: P.arch === "proj" ? "H_{\\text{img}}=\\text{MLP}(V)\\in\\mathbb R^{N\\times d_{\\text{LLM}}}" : P.arch === "xattn" ? "h\\leftarrow h+\\tanh(\\alpha)\\cdot\\text{XAttn}(h,\\,V)" : "\\text{sequence}=[\\text{text}\\ \\|\\ \\text{image tokens}\\ \\|\\ \\text{text}]", st: { show: "connect" } });
    frames.push({ phase: "llm", major: true, title: P.arch === "xattn" ? "LLM context holds only text; vision enters via cross-attention" : `LLM input sequence: ${ctxTok.toLocaleString()} image tokens + the question`, text: P.arch === "xattn" ? "The text sequence stays short, and the KV cache holds only text. The price: extra parameters in cross-attention layers, and images can only be consumed, not produced, in the token stream." : "To the language model, image tokens are just more input embeddings. They take context space, prefill compute and KV-cache memory like any text token.", tex: "p(y\\mid x_{\\text{img}},q)=\\prod_t p_\\theta(y_t\\mid H_{\\text{img}},q,y_{<t})", st: { show: "seq" } });
    frames.push({ phase: "llm", title: "Answer: “₹54,999” (attention concentrated on the totals row)", text: "While writing the number, the answer tokens attend mostly to the image tokens covering the bottom-right totals line. The highlighted region is illustrative. If that line had been blurred by downscaling, the model would have to guess, a common source of VLM hallucination.", tex: "", st: { show: "answer" } });
    frames.push({ phase: "train", major: true, title: "How VLMs are trained (typical open recipe)", text: "Stage 1 aligns: freeze encoder and LLM, train only the projector on image-caption pairs. Stage 2 teaches: visual instruction tuning on (image, question, answer) data, unfreezing the LLM. Modern recipes add a large multimodal pre-training stage, unfreeze the encoder, and finish with preference/RL tuning, especially for documents, charts, grounding and video.", tex: "", st: { show: "train" } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "vlm", fps: 0.5, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "model design", html: ui.select("arch", "architecture", Object.entries(ARCH).map(([k, v]) => [k, v.name]), "proj") + ui.select("strat", "image tokenisation", Object.entries(STRAT).map(([k, v]) => [k, v.name]), "dyn") },
        { title: "input", html: ui.select("res", "image", Object.entries(RES).map(([k, v]) => [k, v[2]]), "doc") + ui.select("ctx", "context window", [[8192, "8k"], [32768, "32k"], [131072, "128k"]], 32768) + ui.range("nimg", "images in prompt", 1, 32, 1, 1) },
      ],
      phases: { input: { label: "input", color: 6 }, encode: { label: "encode", color: 4 }, connect: { label: "connector", color: 0 }, llm: { label: "language model", color: 2 }, train: { label: "training", color: 3 } },
      panels: [{ id: "tok", title: "visual tokens per image by strategy", sub: "patch 14 px", html: `<div data-r="tok"></div>` }, { id: "ctx", title: "context budget", html: `<div data-r="ctx"></div>` }],
      onFrame: render,
    });
    const P = () => ({ arch: lab.val("arch"), strat: lab.val("strat"), res: lab.val("res"), ctx: +lab.val("ctx"), nimg: lab.val("nimg") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); panels(); }
    function panels() {
      const p = P(), [w, h] = RES[p.res];
      const items = Object.entries(STRAT).map(([k, s]) => ({ l: s.short, v: s.tok(w, h), text: s.tok(w, h).toLocaleString(), on: k === p.strat }));
      lab.R("tok").innerHTML = `<div class="sub-cap">${RES[p.res][2]}</div>` + LLM.pbars(items, { max: Math.max(...items.map((d) => d.v)), pct: false, w: 130 });
      const n = STRAT[p.strat].tok(w, h) * p.nimg;
      const img = p.arch === "xattn" ? 0 : n;
      lab.R("ctx").innerHTML = LLM.stack([{ label: "system", value: 120, color: "var(--series-5)" }, { label: `${p.nimg} image${p.nimg > 1 ? "s" : ""}`, value: img, color: "var(--series-1)" }, { label: "question", value: 30, color: "var(--series-4)" }, { label: "answer", value: 200, color: "var(--series-3)" }], p.ctx) + (p.arch === "xattn" ? `<div class="note">Cross-attention keeps ${n.toLocaleString()} visual feature vectors outside the context.</div>` : `<div class="note">Video multiplies this by frames sampled (e.g. 2 fps × 60 s = 120 images), which is why video VLMs merge tokens across time too.</div>`);
    }
    function invoice(grid, hl) {
      const [w, h] = RES[P().res], ratio = h / w;
      const W = 230, H = Math.round(W * Math.min(1.6, ratio));
      const cell = P().strat === "dyn" ? 28 : P().strat === "fixed" ? 336 / 24 : 336 / 24;
      const gx = P().strat === "dyn" ? Math.ceil(w / 28) : 24, gy = P().strat === "dyn" ? Math.ceil(h / 28) : 24;
      const g = grid ? `<svg viewBox="0 0 ${gx} ${gy}" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%;background:transparent;border:0">${Array.from({ length: gx - 1 }, (_, i) => `<line x1="${i + 1}" x2="${i + 1}" y1="0" y2="${gy}" stroke="currentColor" stroke-opacity=".25" stroke-width="${0.6 / Math.max(1, gx / 24)}" vector-effect="non-scaling-stroke"/>`).join("")}${Array.from({ length: gy - 1 }, (_, i) => `<line y1="${i + 1}" y2="${i + 1}" x1="0" x2="${gx}" stroke="currentColor" stroke-opacity=".25" vector-effect="non-scaling-stroke"/>`).join("")}${hl ? `<rect x="${gx * 0.55}" y="${gy * 0.8}" width="${gx * 0.4}" height="${gy * 0.1}" fill="var(--series-4)" fill-opacity=".45"/>` : ""}</svg>` : "";
      const blur = P().strat === "fixed" && h > 400 ? "filter:blur(1.1px);" : "";
      return `<div style="position:relative;width:${W}px;height:${H}px;background:#fbfaf6;color:#222;border-radius:4px;padding:12px;font:9px/1.35 var(--mono);box-sizing:border-box;overflow:hidden;flex:0 0 auto"><div style="${blur}"><div style="font-weight:700;font-size:11px">NIMBUS E-BIKES</div><div style="color:#666">Tax invoice #INV-20931</div><div style="margin-top:8px">NB-220X commuter ......... ₹49,999</div><div>Helmet (M) ................ ₹2,500</div><div>Lock ...................... ₹1,000</div><div>Delivery .................. ₹1,500</div><div style="margin-top:6px;color:#666">GST included</div><div style="position:absolute;left:55%;top:80%;font-weight:700;font-size:10px">TOTAL ₹54,999</div></div>${g}</div>`;
    }
    function render(f) {
      const p = P(), [w, h] = RES[p.res], el = lab.R("st"), st = f.st;
      const n = STRAT[p.strat].tok(w, h);
      if (st.show === "input" || st.show === "encode" || st.show === "tokens" || st.show === "answer") {
        const right = st.show === "input" ? LLM.chat([{ role: "user", label: "user", html: `<span class="tk tk-c0">🖼 image</span> What is the total on this invoice?` }]) : st.show === "encode" ? `<div class="box"><h5>vision encoder</h5><div class="kv"><span>patch</span><b>14 px</b><span>encoder width</span><b>~1,152 (SigLIP-So400m)</b><span>features</span><b>${p.strat === "dyn" ? Math.ceil(h / 14) * Math.ceil(w / 14) : 576 * (p.strat === "tiles" ? Math.round(n / 576) : 1)} × d<sub>v</sub></b></div></div>` : st.show === "tokens" ? `<div class="box on"><h5>${esc(STRAT[p.strat].name)}</h5><div class="big-num">${n.toLocaleString()} tokens</div><div style="font-size:12px;margin-top:4px">${esc(STRAT[p.strat].desc)}</div>${p.strat === "fixed" && h > 400 ? `<div class="note">The ${w}×${h} page is shrunk ${(h / 336).toFixed(1)}× : the line items blur.</div>` : ""}</div>` : LLM.chat([{ role: "user", label: "user", html: `<span class="tk tk-c0">🖼 ×${n}</span> What is the total on this invoice?` }, { role: "assistant", label: "assistant", text: p.strat === "fixed" && h > 400 ? "The total appears to be ₹54,999 (the text is small and partly unclear)." : "The total is ₹54,999 (GST included)." }]);
        el.innerHTML = `<div style="display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap">${invoice(st.show !== "input", st.show === "answer")}<div style="flex:1;min-width:260px">${right}</div></div>`;
      } else if (st.show === "connect") {
        const nodes = p.arch === "proj" ? [{ label: "ViT", sub: "frozen at first" }, { id: "c", label: "2-layer MLP", sub: "d_v → d_LLM" }, { label: "visual tokens", sub: `${n} × d_LLM` }, { label: "LLM", sub: "decoder" }] : p.arch === "xattn" ? [{ label: "ViT" }, { id: "c", label: "resampler", sub: "N → 64 latents (Perceiver)" }, { label: "gated x-attn", sub: "every k-th layer" }, { label: "frozen LLM", sub: "text tokens only" }] : [{ label: "image", sub: "tokenizer / patches" }, { id: "c", label: "shared transformer", sub: "text + image tokens" }, { label: "text or image out" }];
        el.innerHTML = LLM.pipe(nodes, { active: "c" }) + `<div class="g3" style="margin-top:14px">${Object.entries(ARCH).map(([k, a]) => `<div class="box${k === p.arch ? " on" : ""}"><h5>${esc(a.name)}</h5><div style="font-size:11.5px">${esc(a.note)}</div></div>`).join("")}</div>`;
      } else if (st.show === "seq") {
        const strip = [{ t: "<sys>", cls: "tk-c5 special" }, { t: "You are a helpful assistant.", cls: "tk-c5" }, { t: "<user>", cls: "tk-c5 special" }].concat(p.arch === "xattn" ? [{ t: "<image>", cls: "tk-c0 special" }] : [{ t: "<vision_start>", cls: "tk-c0 special" }, ...Array.from({ length: 10 }, (_, i) => ({ t: `v${i + 1}`, cls: "tk-c0" })), { t: `… ${(n - 10).toLocaleString()} more`, cls: "ghost" }, { t: "<vision_end>", cls: "tk-c0 special" }]).concat([{ t: "What", cls: "tk-c4" }, { t: " is", cls: "tk-c4" }, { t: " the", cls: "tk-c4" }, { t: " total", cls: "tk-c4" }, { t: "?", cls: "tk-c4" }, { t: "<assistant>", cls: "tk-c5 special" }]);
        el.innerHTML = `<div class="sub-cap">what the language model's input looks like</div>` + LLM.tokStrip(strip) + `<div class="g3" style="margin-top:12px"><div class="box"><h5>image tokens in context</h5><div class="big-num">${(p.arch === "xattn" ? 0 : n).toLocaleString()}</div></div><div class="box"><h5>KV cache for image (70B GQA-like)</h5><div class="big-num">${LLM.fmtBytes((p.arch === "xattn" ? 0 : n) * 2 * 80 * 8 * 128 * 2)}</div></div><div class="box"><h5>position encoding</h5><div style="font-size:11.5px">${p.strat === "dyn" ? "2-D/3-D RoPE (M-RoPE): image tokens get (t, row, col) positions" : "1-D positions, image tokens in raster order"}</div></div></div>`;
      } else if (st.show === "train") {
        el.innerHTML = `<div class="g3"><div class="box"><h5>1 · alignment</h5><div style="font-size:12px">Train <b>projector only</b> on ~0.5M+ image-caption pairs. Encoder and LLM frozen.</div></div><div class="box on"><h5>2 · visual instruction tuning</h5><div style="font-size:12px">Unfreeze the LLM; train on (image, instruction, answer) conversations: VQA, OCR, charts, grounding, reasoning.</div></div><div class="box"><h5>3 · modern additions</h5><div style="font-size:12px">Large interleaved multimodal pre-training, unfrozen encoder at high resolution, video, long context, then preference/RL tuning.</div></div></div><div class="note" style="margin-top:10px">Data quality dominates: synthetic re-captioning and document/chart/OCR data drive most of the progress on reading-heavy benchmarks.</div>`;
      }
      lab.readout(`<div class="kv"><span>image</span><b>${w} × ${h}</b><span>visual tokens / image</span><b>${n.toLocaleString()}</b><span>in LLM context</span><b>${(p.arch === "xattn" ? 0 : n * p.nimg).toLocaleString()}</b><span>fits ${LLM.fmtNum(p.ctx)} window</span><b>${(p.arch === "xattn" ? 0 : n * p.nimg) + 350 <= p.ctx ? "yes" : "no"}</b></div>`);
    }
    lab.watch(["arch", "strat", "res"], () => rebuild("end"));
    lab.watch(["ctx", "nimg"], () => { panels(); lab.player && lab.player.frames.length && render(lab.player.frames[lab.player.index]); });
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("vlm", {
    traits: { stage: "model", year: "2023", level: 2, math: 1, prod: 3, trend: true },
    tex: [
      { name: "Projector (LLaVA)", tex: "H_{\\text{img}}=W_2\\,\\text{GELU}(W_1V)" },
      { name: "Gated cross-attention (Flamingo)", tex: "h\\leftarrow h+\\tanh(\\alpha)\\,\\text{XAttn}(h,V),\\ \\alpha_0=0" },
      { name: "Tokens with 2×2 merge", tex: "N=\\lceil H/28\\rceil\\cdot\\lceil W/28\\rceil" },
      { name: "Training objective", tex: "\\mathcal L=-\\sum_{t\\in\\text{answer}}\\log p_\\theta(y_t\\mid H_{\\text{img}},q,y_{<t})" },
    ],
    complexity: { train: "ViT + LLM forward/backward over image + text tokens", predict: "prefill O((N_{img}+N_{txt})^2) attention", memory: "KV cache grows with visual tokens", note: "Visual tokens usually dominate the prompt: one 1344×896 page ≈ 1.5k tokens, a minute of video thousands more. Token merging and compression are an active area." },
    history: [
      { year: "2021", text: "<b>CLIP</b> provides aligned vision features." },
      { year: "2022", text: "<b>Flamingo</b> (DeepMind): Perceiver resampler + gated cross-attention, strong few-shot VQA." },
      { year: "2023", text: "<b>BLIP-2</b> (Q-Former), <b>LLaVA</b> (simple MLP projector + GPT-4-generated instruction data), <b>GPT-4V</b>; <b>Qwen-VL</b>." },
      { year: "2024", text: "<b>LLaVA-NeXT</b> (anyres tiling), <b>Qwen2-VL</b> (native dynamic resolution, M-RoPE), <b>Chameleon</b> (early fusion), <b>Llama 3.2 Vision</b> (cross-attention adapters), <b>PaliGemma</b>, <b>Molmo</b>." },
      { year: "2025-26", text: "Natively multimodal frontier and open models (e.g. Llama 4, Qwen2.5-VL/Qwen3-VL and successors, Gemma 3) with video, documents, GUI agents and grounding as core skills." },
    ],
    libraries: [["transformers", "AutoModelForImageTextToText / AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct')"], ["vLLM", "LLM(model=...).generate({'prompt': ..., 'multi_modal_data': {'image': img}})"], ["LLaVA", "github.com/haotian-liu/LLaVA (reference training code)"]],
    related: [{ id: "vit", why: "the vision encoder" }, { id: "clip", why: "how the encoder was pre-trained" }, { id: "kv-cache", why: "image tokens cost cache memory" }, { id: "advanced-rag", why: "multimodal RAG over page images" }, { id: "agent-patterns", why: "computer-use agents read screenshots" }, { id: "hallucination", why: "VLMs hallucinate unseen details" }],
  });

  MLApp.register({
    id: "vlm",
    name: "Vision-Language Models",
    category: "Multimodal Models",
    tagline: "encoders, connectors and visual tokens",
    isNew: true,
    description: "Follow an invoice image through a vision-language model: ViT encoding, three connector designs (MLP projector, Flamingo-style cross-attention, native early fusion), three image-tokenisation strategies, and what the visual tokens cost in context and KV-cache memory.",
    info: {
      type: "Neural architecture - a language model extended with a vision encoder so it can read images (and video) alongside text.",
      scenario: "Document and chart understanding, visual Q&A, GUI and computer-use agents, image captioning, multimodal RAG.",
      inputs: "One or more images (or video frames) interleaved with text.",
      output: "Text (and, for natively multimodal generators, images).",
      intuition: {
        definition: "A VLM bolts eyes onto a language model. A vision transformer turns the image into a grid of features, a connector translates them into vectors the LLM understands, and the LLM reasons over them as if they were (many) extra words.",
        steps: ["Encode the image with a ViT.", "Choose resolution handling: resize, tiles or native resolution + merging.", "Connect: project into the LLM's embedding space (or cross-attend).", "Interleave with the text prompt.", "Decode the answer autoregressively."],
        applications: ["OCR-free document Q&A", "Chart and table reading", "Screenshot understanding for agents", "Accessibility (alt-text)", "Video Q&A"],
      },
      math: [
        { title: "Visual tokens", formula: "N = (H/P)(W/P) / m²", note: "P = 14, m = 2 (merge) → one token per 28×28 px." },
        { title: "Projector", formula: "ℝ^{d_v} → ℝ^{d_LLM}", note: "Usually a 2-layer MLP." },
        { title: "Loss", formula: "next-token CE on answer tokens only", note: "Image and question tokens are masked from the loss." },
      ],
      pipeline: [{ label: "image" }, { label: "ViT" }, { label: "connector" }, { label: "interleave with text" }, { label: "LLM decode", accent: "green" }],
      assumptions: [{ name: "Enough resolution for the task", why: "Downscaled text and small objects are lost before the LLM sees them.", check: "Test reading accuracy vs image size." }],
      hyperparameters: [{ name: "max pixels / tokens per image", range: "256 - 16k tokens", increasing: "Better detail, higher latency and cost.", strategy: "Set per use-case: documents high, photos low." }, { name: "frames per second (video)", range: "0.5 - 4", increasing: "Temporal detail, many more tokens.", strategy: "Sample sparsely; merge across time." }],
      metrics: ["MMMU, MathVista (reasoning)", "DocVQA, ChartQA, OCRBench (reading)", "Video-MME (video)", "Hallucination benchmarks (POPE)"],
      typicalUses: ["Document AI", "Agents operating GUIs"],
      diagnostics: ["Misreads small text → raise resolution or tile.", "Describes objects that are not there → hallucination; add grounding data, lower temperature, ask for evidence."],
      advantages: ["Reuses strong pre-trained LLMs and encoders", "One model for many visual tasks", "OCR-free document understanding"],
      limitations: [{ name: "Token-hungry", note: "images and video inflate prompts", fix: "token merging, crops, caching" }, { name: "Visual hallucination", note: "", fix: "grounded training data, verification" }, { name: "Fine spatial reasoning and counting", note: "still error-prone", fix: "higher resolution, tools (crop/zoom)" }],
      pitfalls: [{ problem: "Squashing a tall document into a square", solution: "Use aspect-preserving tiling or native-resolution encoders." }, { problem: "Putting many screenshots in context without budgeting", solution: "Downscale old screenshots; keep only the latest at full size." }],
      workedExample: {
        setup: "A 896 × 1344 document page, 14-px patches with 2×2 merging.",
        steps: ["Tokens = ⌈1344/28⌉ × ⌈896/28⌉ = 48 × 32 = 1,536.", "Fixed 336² resize instead: 576 tokens, but each text line shrinks 4× and blurs.", "LLaVA-NeXT tiling (2×2 + thumbnail): 2,880 tokens."],
        result: "1,536 tokens at native resolution",
      },
      quickRef: [{ name: "LLaVA", formula: "ViT → MLP → LLM" }, { name: "Flamingo", formula: "gated x-attn" }, { name: "Qwen2-VL", formula: "native res + M-RoPE" }],
      code: `from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": [{"type": "image", "image": "invoice.png"},
                                     {"type": "text", "text": "What is the total?"}]}]
inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
print(proc.decode(model.generate(**inputs, max_new_tokens=64)[0][inputs["input_ids"].shape[1]:]))`,
      whyChain: [
        { q: "Why does a simple MLP projector work so well?", a: "Contrastively trained encoders already produce language-aligned features. The projector only has to map between two compatible spaces; the LLM does the reasoning." },
        { q: "Why do VLMs hallucinate visual details?", a: "The language prior is strong and the visual evidence may be lost to downscaling. When unsure, the model completes what is typical rather than what is in the pixels." },
      ],
    },
    mount,
  });
})();
