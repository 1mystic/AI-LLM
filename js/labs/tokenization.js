(() => {
  const { ui, col, fmt, esc } = Lab;
  const PRESETS = {
    en: "The tokenizer splits unbelievably long words into familiar pieces.",
    code: "def tokenize(text):\n    return text.split()  # whitespace",
    nums: "In 2026, 3.14159 × 12345 = 38785.93 tokens?",
    hi: "नमस्ते, आप कैसे हैं? The model reads Hindi too.",
    emoji: "LLMs 🤖 love emoji 🎉🎉 but pay for them.",
    rare: "Pneumonoultramicroscopic Nimbus NB-220X firmware",
  };
  let TOK = null;
  const getTok = (n) => { if (!TOK || TOK.n !== n) { TOK = LLM.trainBPE(LLM.TOK_TEXT, n); TOK.n = n; } return TOK; };

  function buildFrames(text, nMerges) {
    const tok = getTok(nMerges);
    const frames = [];
    const chars = [...text];
    const bytes = [...new TextEncoder().encode(text)];
    const chunks = LLM.pretok(text);
    const words = text.split(/\s+/).filter(Boolean);
    const stripOf = (enc) => { const out = []; enc.forEach((ids, ci) => ids.forEach((id) => out.push({ t: tok.str(id), id, title: `id ${id}${id >= 256 ? ` · merge #${id - 255}` : " · base byte"}` }))); return out; };
    const counts = { chars: chars.length, bytes: bytes.length, words: words.length };
    frames.push({ phase: "chars", major: true, title: `Character-level: ${chars.length} tokens`, text: "The simplest tokenizer: one token per character. Tiny vocabulary, but sequences are long and every character must be re-assembled into meaning by the model, which wastes attention and compute.", tex: "|V|\\approx 100\\text{s},\\quad T=\\#\\text{chars}", st: { strip: chars.map((c) => ({ t: c })), counts } });
    frames.push({ phase: "bytes", title: `UTF-8 bytes: ${bytes.length} base symbols`, text: bytes.length > chars.length ? `Non-ASCII characters take 2–4 bytes each in UTF-8 (${bytes.length} bytes for ${chars.length} characters). Byte-level BPE starts from these 256 byte values, so <b>no input is ever out of vocabulary</b>.` : "For plain ASCII, bytes and characters coincide. Byte-level BPE (GPT-2 onward) starts from these 256 byte values, so no input is ever out of vocabulary.", tex: "\\text{base vocabulary}=\\{0,\\dots,255\\}", st: { strip: bytes.map((b) => ({ t: LLM.showBytes([b]), id: b })), counts } });
    frames.push({ phase: "pretok", title: `Pre-tokenisation: ${chunks.length} chunks`, text: "A regex first splits text into word-like chunks (a leading space stays attached: “␣model”). Merges never cross chunk boundaries, so “dog.” and “dog!” share the token “␣dog”.", tex: "\\texttt{ ?\\textbackslash p\\{L\\}+ | ?\\textbackslash p\\{N\\}\\{1,3\\} | …}", st: { strip: chunks.map((c, i) => ({ t: c, c: i })), counts } });
    // merges that fire on this text
    let prevLen = bytes.length, fired = [];
    for (let r = 1; r <= tok.merges.length; r++) {
      const len = LLM.encodeBPE(tok, text, r).reduce((s, a) => s + a.length, 0);
      if (len < prevLen) fired.push({ r, len }); prevLen = len;
    }
    const step = Math.max(1, Math.ceil(fired.length / 26));
    const picks = fired.filter((_, i) => i % step === 0 || i === fired.length - 1);
    picks.forEach((fr, k) => {
      const m = tok.merges[fr.r - 1];
      const enc = LLM.encodeBPE(tok, text, fr.r);
      frames.push({ phase: "merge", major: k === 0, title: `Apply merge #${fr.r}: “${tok.str(m.a)}” + “${tok.str(m.b)}” → “${tok.str(m.id)}”  (${fr.len} tokens)`, text: k === 0 ? "Encoding replays the learned merges in the order they were learned (most frequent in the tokenizer's training text first). Each merge fuses an adjacent pair into a single new token." : `This pair appeared ${m.count}× in the tokenizer's training text. ${step > 1 ? `(Showing 1 in every ${step} merges that fire.)` : ""}`, tex: "(a,b)\\to ab\\quad\\text{in rank order}", st: { strip: stripOf(enc), counts, len: fr.len, r: fr.r } });
    });
    const enc = LLM.encodeBPE(tok, text);
    const final = stripOf(enc);
    counts.bpe = final.length;
    frames.push({ phase: "ids", major: true, title: `Final: ${final.length} tokens from a ${256 + tok.merges.length}-entry vocabulary`, text: `The model only ever sees these integer ids. Common chunks became one token; ${final.filter((t) => t.id < 256).length} pieces fell back to single bytes. Chars per token: ${fmt(chars.length / final.length, 2)} (≈4 for English with production tokenizers).`, tex: "x=(x_1,\\dots,x_T),\\ x_t\\in\\{0,\\dots,|V|-1\\}", st: { strip: final, ids: true, counts, len: final.length } });
    const specials = [{ t: "<|bos|>", cls: "special" }, { t: "<|user|>", cls: "special" }].concat(final).concat([{ t: "<|end|>", cls: "special" }, { t: "<|assistant|>", cls: "special" }]);
    frames.push({ phase: "special", title: "Special tokens frame the text for a chat model", text: "Reserved ids that never come from user text mark sequence boundaries and speaker roles. The chat template (see SFT) inserts them; the model learns that after <|assistant|> it should answer.", tex: "\\langle\\text{bos}\\rangle\\ \\text{user}\\ \\dots\\ \\langle\\text{eot}\\rangle", st: { strip: specials.map((t, i) => ({ ...t, c: t.cls ? 6 : i })), ids: true, counts, len: final.length } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "tok", fps: 2,
      plane: false,
      stageHTML: `<div class="html-stage"><div class="sub-cap" data-r="cap">tokens</div><div data-r="strip"></div><div class="sub-cap" style="margin-top:14px">same text, four tokenizers</div><div data-r="cmp"></div></div>`,
      legend: ui.legend([["color-mix(in srgb, var(--series-1) 40%, transparent)", "one token per colour"], ["var(--text-faint)", "· = space"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "input text", html: ui.select("preset", "example", [["en", "English"], ["code", "Python code"], ["nums", "numbers"], ["hi", "Hindi + English"], ["emoji", "emoji"], ["rare", "rare words & codes"], ["custom", "custom (type below)"]], "en") + `<div class="field"><label>text</label><textarea data-k="txt" rows="3" style="width:100%;resize:vertical;font-family:var(--mono);font-size:12px;background:var(--bg-inset);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px"></textarea></div>` },
        { title: "tokenizer", html: ui.range("merges", "BPE merges learned", 0, 500, 10, 300) + `<div class="note">Trained live on a ~2,200-character text about tokenizers. Production tokenizers learn 50k–250k merges from terabytes.</div>` },
      ],
      phases: { chars: { label: "characters", color: 0 }, bytes: { label: "bytes", color: 0 }, pretok: { label: "pre-tokenise", color: 4 }, merge: { label: "merges", color: 3 }, ids: { label: "token ids", color: 2 }, special: { label: "special tokens", color: 1 } },
      panels: [{ id: "curve", title: "vocabulary size vs sequence length", sub: "tokens needed for this text as merges grow", html: `<div data-r="curve"></div>` }],
      onFrame: render,
    });
    const txt = lab.ctl("txt");
    txt.value = PRESETS.en;
    let curve = null;
    function rebuild(at = "start") {
      const text = txt.value || " ";
      const n = lab.val("merges");
      const frames = buildFrames(text, n);
      // curve
      const el = lab.R("curve"); el.innerHTML = "";
      const tok = getTok(n);
      const pts = d3.range(0, tok.merges.length + 1, Math.max(1, Math.round(tok.merges.length / 50))).map((r) => [256 + r, LLM.encodeBPE(tok, text, r).reduce((s, a) => s + a.length, 0)]);
      const ymax = d3.max(pts, (d) => d[1]) || 1;
      curve = Lab.xy(el, { w: 360, h: 160, xd: [256, 256 + Math.max(1, tok.merges.length)], yd: [0, ymax * 1.08], xLabel: "vocabulary size", yLabel: "tokens" });
      curve.line("c", pts, { color: col(0) });
      el.insertAdjacentHTML("beforeend", `<div class="lab-card-note">Bigger vocabularies give shorter sequences (cheaper attention, longer effective context) at the cost of a bigger embedding table and rarer, less-trained tokens.</div>`);
      lab.load(frames, { at, play: at === "start" });
    }
    function render(f) {
      const st = f.st;
      lab.R("cap").textContent = `${st.strip.length} tokens · hover a token for its id`;
      lab.R("strip").innerHTML = LLM.tokStrip(st.strip, { ids: !!st.ids });
      const c = st.counts, text = txt.value || " ";
      const bpeN = st.len || LLM.encodeBPE(getTok(lab.val("merges")), text).reduce((s, a) => s + a.length, 0);
      const rows = [["characters", c.chars, "~150 (+ every Unicode char)"], ["UTF-8 bytes", c.bytes, "256"], ["whitespace words", c.words, "unbounded (OOV problem)"], ["byte-level BPE (this lab)", bpeN, String(256 + getTok(lab.val("merges")).merges.length)]];
      lab.R("cmp").innerHTML = `<table class="mini-table"><tr><th>scheme</th><th>tokens</th><th>chars / token</th><th>vocabulary</th></tr>${rows.map((r) => `<tr${r[0].startsWith("byte-level") ? ' class="on"' : ""}><td>${r[0]}</td><td>${r[1]}</td><td>${fmt([...text].length / r[1], 2)}</td><td>${r[2]}</td></tr>`).join("")}</table>`;
      if (curve) curve.vline(st.r != null ? 256 + st.r : f.phase === "ids" || f.phase === "special" ? 256 + getTok(lab.val("merges")).merges.length : null);
      const tok = getTok(lab.val("merges"));
      lab.readout(`<div class="kv"><span>characters</span><b>${c.chars}</b><span>bytes</span><b>${c.bytes}</b><span>tokens now</span><b>${st.strip.length}</b><span>vocabulary</span><b>${256 + tok.merges.length}</b></div><div class="note">Last merges learned: ${tok.merges.slice(-4).map((m) => `“${esc(tok.str(m.id))}”`).join(", ") || "none"}</div>`);
    }
    lab.watch(["preset"], () => { const p = lab.val("preset"); if (p !== "custom") txt.value = PRESETS[p]; rebuild(); });
    lab.watch(["merges"], () => rebuild("end"));
    txt.addEventListener("change", () => { lab.ctl("preset").value = "custom"; rebuild(); });
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("tokenization", {
    traits: { stage: "model", year: "2016", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Compression ratio", tex: "\\text{bytes per token}=\\frac{\\#\\text{UTF-8 bytes}}{\\#\\text{tokens}}" },
      { name: "Embedding table", tex: "E\\in\\mathbb R^{|V|\\times d}" },
      { name: "Bits per byte (tokenizer-free metric)", tex: "\\mathrm{BPB}=\\frac{\\sum_t -\\log_2 p(x_t\\mid x_{<t})}{\\#\\text{bytes}}" },
    ],
    complexity: { train: "O(M\\cdot N)\\text{ naive BPE}", predict: "O(n\\log n)\\text{ per chunk}", memory: "O(|V|)", note: "Training with M merges over N symbols is quadratic-ish if done naively; production trainers (Hugging Face tokenizers, tiktoken) use priority queues and incremental pair counts." },
    history: [
      { year: "1994", text: "<b>Gage</b> introduces byte pair encoding as a data-compression algorithm." },
      { year: "2016", text: "<b>Sennrich, Haddow & Birch</b> apply BPE to neural machine translation subwords. Google's <b>WordPiece</b> is used in GNMT and later BERT." },
      { year: "2018", text: "<b>Kudo</b>: unigram language-model tokenization and the <b>SentencePiece</b> library (language-independent, no pre-splitting)." },
      { year: "2019", text: "<b>GPT-2</b> uses byte-level BPE with a 50,257-token vocabulary." },
      { year: "2023-24", text: "Vocabularies grow: Llama 3 uses ~128k tokens (tiktoken-based), Gemma 256k; OpenAI's o200k_base has ~200k." },
      { year: "2024-25", text: "Tokenizer-free research (Byte Latent Transformer, dynamic patching) groups bytes on the fly instead of a fixed vocabulary." },
    ],
    libraries: [["tiktoken", "tiktoken.get_encoding('o200k_base').encode(text)", "OpenAI's fast BPE"], ["Hugging Face", "AutoTokenizer.from_pretrained(name)(text).input_ids"], ["SentencePiece", "spm.SentencePieceTrainer.train(input=..., vocab_size=32000, model_type='bpe')"], ["minbpe", "Karpathy's minimal BPE in Python", "great for learning"]],
    related: [{ id: "bpe", why: "how the merges are learned" }, { id: "embeddings", why: "what happens to each id" }, { id: "softmax-ce", why: "the output vocabulary" }, { id: "context-engineering", why: "tokens are the budget" }],
  });

  MLApp.register({
    id: "tokenization",
    name: "Tokenisation",
    category: "Words to Tokens",
    tagline: "text → bytes → chunks → merges → ids",
    description: "Type any text and watch it become token ids: characters, UTF-8 bytes, regex pre-tokenisation, then byte-level BPE merges applied one at a time by a tokenizer trained live in your browser. Compare English, code, numbers, Hindi and emoji to see why some text costs more tokens.",
    info: {
      type: "Pre-processing - maps raw text to a sequence of integer ids from a fixed vocabulary (and back).",
      scenario: "The first and last step of every LLM call: prompts are tokenised, outputs are generated token by token and detokenised. Pricing, context limits and rate limits are all counted in tokens.",
      inputs: "A Unicode string.",
      output: "A list of token ids (and offsets back to the text).",
      intuition: {
        definition: "Words are too many (and new ones appear daily); characters are too small (sequences get long). Subword tokenizers sit in between: frequent strings become single tokens, rare ones are spelled from smaller pieces, and byte-level fallback guarantees anything can be encoded.",
        steps: ["Normalise (optional) and split into chunks with a regex.", "Convert each chunk to UTF-8 bytes.", "Repeatedly apply learned merges in rank order.", "Map each final piece to its id; add special tokens.", "Decoding concatenates the pieces' bytes and decodes UTF-8."],
        applications: ["Every LLM's input and output", "Token counting for cost and context budgeting", "Embedding models and rerankers", "Code models (whitespace and indentation tokens)"],
      },
      math: [
        { title: "Vocabulary", formula: "V = 256 bytes ∪ M merges ∪ specials", note: "|V| = 50k (GPT-2) … 128k (Llama 3) … 256k (Gemma)." },
        { title: "Sequence length", formula: "T ≈ bytes / (bytes per token)", note: "≈ 4 characters per token for English; often 2–5× more tokens for under-represented scripts." },
        { title: "Attention cost", formula: "O(T²)", note: "Better compression shrinks the quadratic term." },
        { title: "Embedding parameters", formula: "|V| × d (+ |V| × d unembedding if untied)", note: "A 256k vocabulary at d = 4096 is ~1B parameters per table." },
      ],
      pipeline: [{ label: "text" }, { label: "normalise" }, { label: "pre-tokenise" }, { label: "bytes" }, { label: "merges" }, { label: "ids", accent: "green" }],
      decisionFunction: { text: "encode(chunk): while a learned pair exists, merge the lowest-rank pair", mechanism: "Encoding is deterministic: the same text always yields the same ids. Merge rank (learn order) decides ties, which reproduces the tokenizer's training-time segmentation." },
      assumptions: [{ name: "Training text resembles usage", why: "Merges are learned from frequency.", check: "Measure tokens per byte on your own data, per language." }, { name: "Tokenizer is frozen with the model", why: "Embeddings are tied to ids.", check: "Never swap tokenizers after training without re-training embeddings." }],
      regularization: [{ name: "WordPiece", formula: "merge maximising p(ab)/(p(a)p(b))", note: "Likelihood-based merges (BERT)." }, { name: "Unigram LM", formula: "prune a large vocab by likelihood loss", note: "SentencePiece default; supports subword sampling." }, { name: "BPE-dropout", formula: "skip merges with prob p", note: "Regularises by exposing alternative segmentations." }, { name: "Digit splitting", formula: "numbers → 1–3 digit groups", note: "Improves arithmetic consistency (Llama, GPT-4 tokenizers)." }],
      hyperparameters: [{ name: "vocabulary size", range: "32k - 256k", increasing: "Shorter sequences, larger embedding table, rarer tokens.", strategy: "~100k–200k for multilingual frontier models." }, { name: "pre-tokenisation regex", range: "-", increasing: "-", strategy: "Keeps merges from crossing words, digits and punctuation." }, { name: "training data mix", range: "-", increasing: "-", strategy: "Include every language and code you care about, or pay a token tax." }],
      metrics: ["Bytes (or characters) per token per language", "Vocabulary utilisation (unused or under-trained tokens)", "Round-trip exactness (decode(encode(x)) = x)"],
      typicalUses: ["Prompt cost estimation", "Context-window management", "Training data packing"],
      diagnostics: ["'Glitch tokens' (e.g. SolidGoldMagikarp) are vocabulary entries that almost never appeared in model training and behave strangely.", "Character-level tasks (counting letters in 'strawberry') are hard because the model sees tokens, not letters.", "Leading-space variants ('dog' vs '␣dog') are different ids: be careful when concatenating prompts."],
      advantages: ["No out-of-vocabulary inputs (byte fallback)", "Good compression for frequent text", "Fast, deterministic"],
      limitations: [{ name: "Language inequity", note: "same meaning, more tokens for some scripts", fix: "balanced tokenizer training data, larger vocabularies." }, { name: "Opaque to the model", note: "spelling and digits are fragmented", fix: "digit splitting, character-aware training data." }, { name: "Frozen", note: "cannot adapt after pre-training", fix: "vocabulary extension with new embeddings (costly)." }],
      pitfalls: [{ problem: "Counting tokens with the wrong tokenizer", solution: "Use the model's own tokenizer (tiktoken, AutoTokenizer)." }, { problem: "Prompt ending with a trailing space", solution: "Can force an odd token boundary; let the model generate the space." }, { problem: "Special-token injection", solution: "Never let user text be parsed as special tokens (disallow in encode)." }],
      workedExample: {
        setup: "Merges learned in order: (t,h)→th, (th,e)→the, (␣,the)→␣the. Encode \" the\".",
        steps: ["Bytes: ␣ t h e (4 symbols).", "Rank 0 fires: ␣ th e.", "Rank 1 fires: ␣ the.", "Rank 2 fires: ␣the — one token."],
        result: "\" the\" → 1 token; \"thee\" → the + e (2 tokens)",
      },
      quickRef: [{ name: "English", formula: "≈ 4 chars / token" }, { name: "GPT-2 vocab", formula: "50,257" }, { name: "Llama 3 vocab", formula: "128,256" }, { name: "Base symbols", formula: "256 bytes" }],
      code: `import tiktoken
enc = tiktoken.get_encoding("o200k_base")
ids = enc.encode("The tokenizer splits words.")
print(len(ids), [enc.decode([i]) for i in ids])

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
print(tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False))`,
      whyChain: [
        { q: "Why not just use words?", a: "Vocabularies would be millions of entries, every typo or new name would be unknown, and morphology (run/running/runner) would not be shared. Subwords keep the vocabulary bounded and open." },
        { q: "Why not just use bytes?", a: "Sequences become ~4× longer, so attention (O(T²)) and the number of forward passes in generation grow; the model also spends capacity re-learning spelling. Byte-level models remain a research area." },
        { q: "Why do LLMs struggle to count letters?", a: "The model receives 'strawberry' as two or three tokens, not ten letters; letter identity is only indirectly encoded in the token embeddings." },
        { q: "Why does Hindi cost more tokens than English?", a: "Each Devanagari character is 3 UTF-8 bytes, and if the tokenizer's training text had little Hindi, few merges cover it, so text falls back to bytes or short pieces." },
      ],
    },
    mount,
  });
})();
