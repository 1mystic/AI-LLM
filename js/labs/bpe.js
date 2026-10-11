(() => {
  const { ui, col, fmt, esc } = Lab;
  const CORPORA = {
    classic: { name: "low / lower / newest / widest", text: LLM.BPE_CORPUS, test: "lowest" },
    cats: { name: "cat sentences", text: "the cat sat on the mat the cat ate the rat that cat sat there the rat sat on that mat", test: "theater" },
    ml: { name: "ML jargon", text: "token tokens tokenizer tokenize train training trained trainer learn learning learned model models modeling", test: "retokenized" },
  };
  const EOW = "</w>";
  function train(text, nMerges) {
    const freq = new Map();
    for (const w of text.trim().split(/\s+/)) freq.set(w, (freq.get(w) || 0) + 1);
    let words = [...freq.entries()].map(([w, c]) => ({ w, c, s: [...w, EOW] }));
    const vocab = new Set(words.flatMap((o) => o.s));
    const hist = [{ words: words.map((o) => ({ ...o, s: o.s.slice() })), pairs: countPairs(words), vocab: [...vocab], merge: null }];
    const merges = [];
    for (let m = 0; m < nMerges; m++) {
      const pairs = countPairs(words);
      if (!pairs.length || pairs[0].c < 2) break;
      const best = pairs[0];
      const nt = best.a + best.b;
      merges.push({ a: best.a, b: best.b, t: nt, c: best.c });
      vocab.add(nt);
      words = words.map((o) => { const out = []; for (let i = 0; i < o.s.length; i++) { if (i < o.s.length - 1 && o.s[i] === best.a && o.s[i + 1] === best.b) { out.push(nt); i++; } else out.push(o.s[i]); } return { ...o, s: out }; });
      hist.push({ words: words.map((o) => ({ ...o, s: o.s.slice() })), pairs, vocab: [...vocab], merge: merges[merges.length - 1] });
    }
    return { hist, merges };
  }
  function countPairs(words) {
    const pc = new Map(), order = [];
    for (const o of words) for (let i = 0; i < o.s.length - 1; i++) { const k = o.s[i] + "\u0001" + o.s[i + 1]; if (!pc.has(k)) order.push(k); pc.set(k, (pc.get(k) || 0) + o.c); }
    return order.map((k, i) => { const [a, b] = k.split("\u0001"); return { a, b, c: pc.get(k), i }; }).sort((x, y) => y.c - x.c || x.i - y.i);
  }
  function encode(word, merges, upto = merges.length) {
    let s = [...word, EOW];
    const steps = [s.slice()];
    for (let r = 0; r < upto; r++) {
      const m = merges[r]; let hit = false; const out = [];
      for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === m.a && s[i + 1] === m.b) { out.push(m.t); i++; hit = true; } else out.push(s[i]); }
      s = out; if (hit) steps.push({ r, s: s.slice() });
    }
    return { s, steps };
  }
  function buildFrames(corpus, nMerges, testWord) {
    const { hist, merges } = train(corpus, nMerges);
    const frames = [];
    const tot = (h) => h.words.reduce((s, o) => s + o.s.length * o.c, 0);
    frames.push({ phase: "init", major: true, title: `Start: split every word into characters plus an end-of-word marker`, text: `The corpus is reduced to a word-frequency table. Each word starts as characters followed by ${esc(EOW)} so the tokenizer can tell “est” at the end of a word from “est” inside one. Initial vocabulary: ${hist[0].vocab.length} symbols.`, tex: "\\text{word}\\to(c_1,c_2,\\dots,c_n,\\langle/w\\rangle)", st: { h: 0, hl: null }, m: { vocab: hist[0].vocab.length, toks: tot(hist[0]) } });
    frames.push({ phase: "count", title: "Count every adjacent pair, weighted by word frequency", text: `The most frequent pair is “${esc(hist[1] ? hist[1].merge.a : "-")}” + “${esc(hist[1] ? hist[1].merge.b : "-")}” (${hist[1] ? hist[1].merge.c : 0}×).`, tex: "\\operatorname{count}(a,b)=\\sum_{w}f(w)\\,\\#\\{(a,b)\\text{ adjacent in }w\\}", st: { h: 0, hl: hist[1] ? hist[1].merge : null, showPairs: 1 }, m: { vocab: hist[0].vocab.length, toks: tot(hist[0]) } });
    for (let k = 1; k < hist.length; k++) {
      const h = hist[k], mg = h.merge;
      frames.push({ phase: "merge", major: k === 1, title: `Merge ${k}: “${mg.a}” + “${mg.b}” → “${mg.t}”  (${mg.c}×)`, text: k === 1 ? "Replace every occurrence of the winning pair with a new symbol, add it to the vocabulary, and record the merge rule. Then recount and repeat." : `Vocabulary is now ${h.vocab.length} symbols; the corpus needs ${tot(h)} tokens (was ${tot(hist[k - 1])}).${mg.t.endsWith(EOW) ? " This token ends a word, a useful suffix." : ""}`, tex: "V\\leftarrow V\\cup\\{ab\\},\\quad \\text{rules}\\leftarrow\\text{rules}+[(a,b)]", st: { h: k, hl: mg, showPairs: 1 }, m: { vocab: h.vocab.length, toks: tot(h) } });
    }
    const E = encode(testWord, merges);
    E.steps.forEach((s, i) => {
      if (i === 0) frames.push({ phase: "encode", major: true, title: `Encode an unseen word: “${testWord}”`, text: "To tokenise new text, start from characters again and apply the learned merge rules in the order they were learned.", tex: "\\text{apply rules } r_1,r_2,\\dots\\text{ in order}", st: { h: hist.length - 1, enc: s } , m: { vocab: hist[hist.length - 1].vocab.length, toks: tot(hist[hist.length - 1]) } });
      else frames.push({ phase: "encode", title: `Rule ${s.r + 1} fires: ${s.s.map((t) => "“" + t + "”").join(" ")}`, text: i === E.steps.length - 1 ? `Done: “${esc(testWord)}” → ${s.s.length} tokens. It was never in the corpus, yet it is built from pieces the tokenizer knows.` : "Each rule is checked in rank order; only rules whose pair is present change the word.", tex: "", st: { h: hist.length - 1, enc: s.s, rule: s.r }, m: { vocab: hist[hist.length - 1].vocab.length, toks: tot(hist[hist.length - 1]) } });
    });
    return { frames, hist, merges };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "bpe", fps: 1.5, plane: false,
      stageHTML: `<div class="html-stage"><div class="g2" style="grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)"><div><div class="sub-cap">corpus (word × frequency), current segmentation</div><div data-r="words"></div></div><div><div class="sub-cap">pair counts (top 8)</div><div data-r="pairs"></div></div></div><div class="sub-cap" style="margin-top:12px">encoding</div><div data-r="enc"></div></div>`,
      legend: ui.legend([["color-mix(in srgb, var(--series-4) 50%, transparent)", "winning pair / new token"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "corpus", html: ui.select("corpus", "training text", Object.entries(CORPORA).map(([k, v]) => [k, v.name]), "classic") + `<div class="field"><label>word to encode</label><input type="text" data-k="test" value="lowest" /></div>` },
        { title: "training", html: ui.range("merges", "number of merges", 1, 20, 1, 10) },
      ],
      phases: { init: { label: "initialise", color: 0 }, count: { label: "count pairs", color: 3 }, merge: { label: "merge", color: 3 }, encode: { label: "encode", color: 2 } },
      panels: [{ id: "rules", title: "learned merge rules", sub: "in rank order", html: `<div data-r="rules"></div>` }],
      charts: [{ id: "vt", title: "vocabulary size vs corpus length", series: [{ key: "vocab", label: "vocabulary", color: col(4), digits: 0 }, { key: "toks", label: "tokens in corpus", color: col(0), digits: 0 }] }],
      onFrame: render,
    });
    let R = null;
    function rebuild(at = "start") {
      const c = CORPORA[lab.val("corpus")];
      R = buildFrames(c.text, lab.val("merges"), (lab.ctl("test").value || c.test).trim() || c.test);
      lab.load(R.frames, { at, play: at === "start" });
    }
    function render(f) {
      const h = R.hist[f.st.h], hl = f.st.hl;
      const seg = (s) => s.map((t, i) => {
        const on = hl && (f.phase === "merge" ? s[i] === hl.t : ((s[i] === hl.a && s[i + 1] === hl.b) || (s[i - 1] === hl.a && s[i] === hl.b)));
        return `<span class="tk tk-c${i % 7}${on ? " on" : ""}" style="${on ? "background:color-mix(in srgb, var(--series-4) 50%, transparent)" : ""}">${esc(t)}</span>`;
      }).join("");
      lab.R("words").innerHTML = `<table class="mini-table"><tr><th>word</th><th>×</th><th>tokens</th></tr>${h.words.map((o) => `<tr><td class="mono">${esc(o.w)}</td><td>${o.c}</td><td><div class="tk-strip">${seg(o.s)}</div></td></tr>`).join("")}</table>`;
      const pairs = f.st.showPairs ? (R.hist[f.st.h + (f.phase === "count" ? 0 : 0)].pairs || []) : [];
      const pp = f.phase === "merge" ? h.pairs : f.phase === "count" ? R.hist[0].pairs : countPairs(h.words);
      lab.R("pairs").innerHTML = `<table class="mini-table"><tr><th>pair</th><th>count</th></tr>${pp.slice(0, 8).map((p, i) => `<tr${i === 0 && f.phase !== "encode" ? ' class="on"' : ""}><td class="mono">“${esc(p.a)}” + “${esc(p.b)}”</td><td>${p.c}</td></tr>`).join("")}</table>`;
      lab.R("enc").innerHTML = f.st.enc ? `<div class="tk-strip">${f.st.enc.map((t, i) => `<span class="tk tk-c${i % 7}">${esc(t)}</span>`).join("")}</div>` : `<span class="dimtxt" style="font-size:12px">after training, a new word is encoded by replaying the rules</span>`;
      const nShown = f.phase === "encode" ? R.merges.length : f.st.h;
      lab.R("rules").innerHTML = R.merges.length ? `<ol class="info-list" style="margin:0;columns:2;font-family:var(--mono);font-size:11.5px">${R.merges.map((m, i) => `<li style="${i >= nShown ? "opacity:.3" : f.st.rule === i ? "color:var(--series-3);font-weight:600" : ""}">${esc(m.a)} + ${esc(m.b)} → ${esc(m.t)}</li>`).join("")}</ol>` : "no merges";
      lab.readout(`<div class="kv"><span>vocabulary</span><b>${f.m.vocab}</b><span>corpus tokens</span><b>${f.m.toks}</b><span>merges learned</span><b>${nShown}</b></div>`);
    }
    lab.watch(["corpus"], () => { lab.ctl("test").value = CORPORA[lab.val("corpus")].test; rebuild(); });
    lab.watch(["merges"], () => rebuild("end"));
    lab.ctl("test").addEventListener("change", () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("bpe", {
    traits: { stage: "model", year: "2016", level: 1, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Pair count", tex: "(a^*,b^*)=\\arg\\max_{(a,b)}\\sum_{w}f(w)\\,n_{w}(a,b)" },
      { name: "Vocabulary growth", tex: "|V_k|=|V_0|+k" },
      { name: "WordPiece score (contrast)", tex: "\\operatorname{score}(a,b)=\\frac{f(ab)}{f(a)\\,f(b)}" },
    ],
    complexity: { train: "O(M\\cdot N)", predict: "O(L\\cdot M)\\text{ naive}", memory: "O(|V|)", note: "Naive training recounts all pairs after each of M merges over N symbols. Real implementations update counts incrementally and use heaps; encoding uses a rank lookup per adjacent pair." },
    history: [
      { year: "1994", text: "<b>Philip Gage</b>, 'A New Algorithm for Data Compression' (C Users Journal): byte pair encoding." },
      { year: "2016", text: "<b>Sennrich et al.</b>, 'Neural Machine Translation of Rare Words with Subword Units' (the low/lower/newest/widest example)." },
      { year: "2019", text: "<b>Radford et al.</b> (GPT-2): byte-level BPE avoids unknown tokens entirely." },
      { year: "2020", text: "<b>Provilkov et al.</b>: BPE-dropout for robust segmentation." },
    ],
    libraries: [["Hugging Face tokenizers", "models.BPE(); trainers.BpeTrainer(vocab_size=32000)"], ["SentencePiece", "model_type='bpe'"], ["minbpe", "BasicTokenizer().train(text, vocab_size=512)"]],
    related: [{ id: "tokenization", why: "using the trained tokenizer" }, { id: "embeddings", why: "one vector per merged token" }, { id: "ngram", why: "frequency statistics again" }],
  });

  MLApp.register({
    id: "bpe",
    name: "BPE Merges, Step by Step",
    category: "Words to Tokens",
    tagline: "count pairs → merge the most frequent → repeat",
    description: "Train a byte pair encoding tokenizer by hand on the classic low/lower/newest/widest corpus (or your own): see the pair-count table, the winning pair highlighted in every word, the vocabulary growing and the corpus shrinking, then encode a word the tokenizer has never seen.",
    info: {
      type: "Algorithm - greedy, frequency-based subword vocabulary learning (originally a compression algorithm).",
      scenario: "Building the tokenizer before pre-training an LLM. GPT-2/3/4, Llama 3, Qwen and DeepSeek all use BPE variants; BERT uses WordPiece; T5 and Gemma use SentencePiece.",
      inputs: "A training corpus and a target number of merges (vocabulary size).",
      output: "An ordered list of merge rules and the resulting vocabulary.",
      intuition: {
        definition: "Start with characters. Find the pair of adjacent symbols that occurs most often across the corpus, glue it into a new symbol, and repeat. Frequent words quickly become single symbols; rare words stay decomposed into reusable pieces.",
        steps: ["Count word frequencies; split words into characters + end marker.", "Count adjacent symbol pairs (weighted by word frequency).", "Merge the most frequent pair everywhere; record the rule.", "Repeat until the vocabulary reaches the target size.", "Encode new text by replaying the rules in order."],
        applications: ["LLM tokenizers", "Machine translation subwords", "Compression", "Code tokenizers (whitespace runs, indentation)"],
      },
      math: [
        { title: "Greedy objective", formula: "argmax over pairs of frequency", note: "Each merge removes the most tokens from the corpus at that moment (greedy compression)." },
        { title: "Vocabulary", formula: "|V| = base + number of merges", note: "The number of merges is the main hyperparameter." },
        { title: "Encoding", formula: "apply rule r₁, then r₂, …", note: "Deterministic and consistent with training-time segmentation." },
      ],
      pipeline: [{ label: "word counts" }, { label: "chars + </w>" }, { label: "count pairs" }, { label: "merge best" }, { label: "repeat", accent: "green" }],
      decisionFunction: { text: "merge (a, b) with the highest Σ_w f(w)·n_w(a, b)", mechanism: "Pair counts are weighted by how often each word appears, so frequent words dominate early merges." },
      assumptions: [{ name: "Frequency ≈ usefulness", why: "Greedy merges optimise compression, not meaning.", check: "Inspect top merges for junk (repeated punctuation, boilerplate)." }],
      regularization: [{ name: "End-of-word marker", formula: "</w>", note: "Sennrich's version; GPT-2 instead attaches the leading space to the word." }, { name: "Byte-level base", formula: "256 bytes", note: "No unknown symbols at all." }, { name: "Minimum frequency", formula: "stop when best count < k", note: "Avoids memorising rare strings." }],
      hyperparameters: [{ name: "merges", range: "1k - 250k", increasing: "Longer tokens, bigger vocabulary.", strategy: "Choose vocabulary size first (e.g. 128k)." }, { name: "corpus mix", range: "-", increasing: "-", strategy: "Sample languages and code to match intended use." }],
      metrics: ["Corpus tokens after training (compression)", "Tokens per word per language"],
      typicalUses: ["Tokenizer training"],
      diagnostics: ["Ties between pairs are broken by first occurrence here; libraries use deterministic orderings too.", "Merges stop early if no pair appears twice."],
      advantages: ["Simple, fast, deterministic", "Open vocabulary with byte fallback", "Captures morphology (suffixes like est</w>)"],
      limitations: [{ name: "Greedy", note: "not globally optimal segmentation", fix: "unigram LM tokenization." }, { name: "Linguistically blind", note: "can merge across morpheme boundaries", fix: "pre-tokenisation rules." }],
      pitfalls: [{ problem: "Applying merges in the wrong order", solution: "Always replay by rank; otherwise segmentations differ from training." }, { problem: "Training on unrepresentative text", solution: "Costs more tokens (and money) on real traffic." }],
      workedExample: {
        setup: "Corpus: low×5, lower×2, newest×6, widest×3.",
        steps: ["Pair (e, s) appears in newest and widest: 6 + 3 = 9 times, the most; merge to es.", "(es, t) now appears 9 times: merge to est.", "(est, </w>) 9 times: merge to est</w>.", "(l, o) appears 7 times: merge to lo; then (lo, w) to low."],
        result: "\"lowest\" encodes as low + est</w>",
      },
      quickRef: [{ name: "Step", formula: "count → merge argmax → repeat" }, { name: "Encode", formula: "replay rules in order" }],
      code: `from collections import Counter
def train_bpe(words, n):
    vocab = Counter({tuple(w) + ("</w>",): c for w, c in Counter(words).items()})
    rules = []
    for _ in range(n):
        pairs = Counter()
        for w, c in vocab.items():
            for a, b in zip(w, w[1:]): pairs[a, b] += c
        (a, b), _ = pairs.most_common(1)[0]
        rules.append((a, b))
        vocab = Counter({merge(w, a, b): c for w, c in vocab.items()})
    return rules`,
      whyChain: [
        { q: "Why add an end-of-word marker?", a: "So the tokenizer can learn that 'est' at the end of a word (newest) behaves differently from 'est' inside one (estimate), and so detokenisation knows where spaces go." },
        { q: "Why weight pairs by word frequency?", a: "We want merges that shorten the whole corpus most; a pair inside a word that appears 1,000 times saves 1,000 tokens." },
        { q: "How is WordPiece different?", a: "It merges the pair that most increases corpus likelihood, roughly f(ab)/(f(a)f(b)), favouring pairs that are surprisingly often together rather than just frequent." },
      ],
    },
    mount,
  });
})();
