// Shared LLM toolkit: small numerical helpers, a toy concept-embedding space,
// a tiny corpus and document set, a back-off n-gram "language model" the
// decoding labs sample from, and HTML/SVG widgets that many labs share
// (coloured token strips, sequence diagrams, chat transcripts, JSON views,
// pipelines and stacked budget bars).
window.MLExtras = window.MLExtras || {};
const LLM = (() => {
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  // ------------------------------------------------------------ numerics
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const norm = (a) => Math.sqrt(dot(a, a));
  const cos = (a, b) => { const n = norm(a) * norm(b); return n < 1e-12 ? 0 : dot(a, b) / n; };
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const scale = (a, k) => a.map((v) => v * k);
  const matmul = (A, B) => A.map((r) => B[0].map((_, j) => { let s = 0; for (let k = 0; k < r.length; k++) s += r[k] * B[k][j]; return s; }));
  const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const matvec = (A, x) => A.map((r) => dot(r, x));
  function softmax(xs, temp = 1) {
    const f = xs.map((v) => (isFinite(v) ? v / temp : -Infinity));
    const m = Math.max(...f.filter(isFinite));
    const e = f.map((v) => (isFinite(v) ? Math.exp(v - m) : 0));
    const s = e.reduce((a, b) => a + b, 0) || 1;
    return e.map((v) => v / s);
  }
  const logsumexp = (xs) => { const m = Math.max(...xs); return m + Math.log(xs.reduce((s, v) => s + Math.exp(v - m), 0)); };
  const entropy = (p) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
  const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
  function hash(s) { let h = 2166136261; for (const ch of String(s)) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
  // A tiny independent PRNG so labs can draw reproducible numbers without
  // disturbing MLU's global seeded stream.
  function rng(seed = 1) {
    let a = seed >>> 0 || 1;
    const next = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const randn = () => { let u = 0, v = 0; while (u === 0) u = next(); while (v === 0) v = next(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    return { next, randn, int: (n) => Math.floor(next() * n), pick: (arr) => arr[Math.floor(next() * arr.length)], range: (a, b) => a + next() * (b - a) };
  }
  const randMat = (r, c, seed, sd = 1) => { const R = rng(seed); return Array.from({ length: r }, () => Array.from({ length: c }, () => R.randn() * sd)); };
  // Top-2 principal components by power iteration (enough for 2-D views).
  function pca2(X) {
    const n = X.length, d = X[0].length;
    const mu = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
    const C = X.map((r) => r.map((v, j) => v - mu[j]));
    const comps = [];
    for (let c = 0; c < 2; c++) {
      let v = Array.from({ length: d }, (_, j) => Math.sin(j * 1.7 + c + 1));
      for (let it = 0; it < 60; it++) {
        const Xv = C.map((r) => dot(r, v));
        let w = Array.from({ length: d }, (_, j) => C.reduce((s, r, i) => s + r[j] * Xv[i], 0));
        for (const p of comps) { const k = dot(w, p); w = w.map((x, j) => x - k * p[j]); }
        const nn = norm(w) || 1; v = w.map((x) => x / nn);
      }
      comps.push(v);
    }
    return { mu, comps, project: (r) => comps.map((p) => dot(r.map((v, j) => v - mu[j]), p)), points: C.map((r) => comps.map((p) => dot(r, p))) };
  }
  const fmtBytes = (b) => { const u = ["B", "KB", "MB", "GB", "TB", "PB"]; let i = 0; while (Math.abs(b) >= 1024 && i < u.length - 1) { b /= 1024; i++; } return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + " " + u[i]; };
  const fmtNum = (n) => { const a = Math.abs(n); if (a >= 1e12) return (n / 1e12).toFixed(a >= 1e13 ? 0 : 1) + "T"; if (a >= 1e9) return (n / 1e9).toFixed(a >= 1e10 ? 0 : 1) + "B"; if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M"; if (a >= 1e3) return (n / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "K"; return String(Math.round(n * 100) / 100); };

  // ------------------------------------------------------------ concept embeddings
  // Hand-designed semantic axes, so similarities and analogies behave the way
  // real embeddings do (synonyms close, king − man + woman ≈ queen) while the
  // numbers stay small enough to inspect. Unknown words get a hashed vector.
  const AXES = ["royal", "male", "female", "person", "young", "animal", "pet", "food", "fruit", "vehicle", "tech", "money", "place", "capital", "country", "france", "japan", "italy", "germany", "india", "health", "sport", "weather", "good", "bad", "action", "text", "ai", "bike", "battery", "ship", "return"];
  const D = AXES.length;
  const F = {};
  const def = (words, feats) => { for (const w of words.split(" ")) F[w] = feats; };
  def("king", { royal: 1, male: 1, person: 1 }); def("queen", { royal: 1, female: 1, person: 1 });
  def("prince", { royal: 1, male: 1, person: 1, young: 1 }); def("princess", { royal: 1, female: 1, person: 1, young: 1 });
  def("man", { male: 1, person: 1 }); def("woman", { female: 1, person: 1 }); def("boy", { male: 1, person: 1, young: 1 }); def("girl", { female: 1, person: 1, young: 1 });
  def("father", { male: 1, person: 1, good: 0.2 }); def("mother", { female: 1, person: 1, good: 0.2 });
  def("cat cats kitten", { animal: 1, pet: 1 }); def("dog dogs puppy", { animal: 1, pet: 1, good: 0.2 }); def("lion tiger", { animal: 1, royal: 0.25 }); def("horse cow", { animal: 1 });
  def("apple banana mango orange", { food: 1, fruit: 1 }); def("bread rice pizza pasta curry sushi", { food: 1 });
  def("car automobile vehicle truck", { vehicle: 1 }); def("bus train", { vehicle: 1, place: 0.2 }); def("bike bicycle ebike e-bike cycle", { vehicle: 0.8, bike: 1, sport: 0.3 });
  def("computer laptop software code", { tech: 1 }); def("gpu chip", { tech: 1, ai: 0.4 }); def("model neural network transformer", { tech: 0.6, ai: 1 }); def("llm llms gpt claude", { tech: 0.5, ai: 1, text: 0.6 });
  def("token tokens word words text sentence", { text: 1 }); def("embedding vector", { text: 0.5, ai: 0.6, tech: 0.4 });
  def("money price cost refund payment pay", { money: 1 }); def("bank loan", { money: 1, place: 0.2 }); def("cheap", { money: 0.6, good: 0.3 }); def("expensive", { money: 0.6, bad: 0.3 });
  def("paris", { place: 1, capital: 1, france: 1 }); def("france", { place: 1, country: 1, france: 1 }); def("tokyo", { place: 1, capital: 1, japan: 1 }); def("japan", { place: 1, country: 1, japan: 1 });
  def("rome", { place: 1, capital: 1, italy: 1 }); def("italy", { place: 1, country: 1, italy: 1 }); def("berlin", { place: 1, capital: 1, germany: 1 }); def("germany", { place: 1, country: 1, germany: 1 });
  def("delhi", { place: 1, capital: 1, india: 1 }); def("india", { place: 1, country: 1, india: 1 }); def("bangalore bengaluru mumbai", { place: 1, india: 1 }); def("city town", { place: 1 });
  def("doctor nurse", { health: 1, person: 1 }); def("medicine hospital", { health: 1 }); def("football cricket tennis", { sport: 1 }); def("rain sunny snow storm weather", { weather: 1 });
  def("happy great excellent love", { good: 1 }); def("sad terrible awful hate broken", { bad: 1 }); def("run ran walk sat eat", { action: 1 });
  def("battery charger charge charging", { battery: 1, tech: 0.3, bike: 0.3 }); def("range km", { battery: 0.6, bike: 0.3 }); def("shipping delivery deliver courier", { ship: 1 });
  def("return returns exchange", { return: 1, money: 0.3 }); def("warranty guarantee", { return: 0.5, good: 0.2, bike: 0.2 }); def("repair fix service servicing serviced mechanic checked", { return: 0.3, bike: 0.3, health: 0.1 });
  def("motor motors", { bike: 0.6, tech: 0.5 }); def("theft stolen steal insurance accident crash crashes", { money: 0.4, bad: 1 }); def("claim claims", { money: 0.6, bad: 0.3 });
  def("trade trade-in credit", { money: 0.7, return: 0.4 }); def("licence license registration", { place: 0.4, vehicle: 0.4 }); def("helmet", { sport: 0.5, health: 0.4 });
  def("contacts fault communication detected detect", { battery: 0.3, tech: 0.6, bad: 0.3 }); def("open hours monday saturday", { place: 0.5 });
  const STOP = new Set("a an the of to in on for and or is are was were be do does did with that this it its as at by from how what why when which who i you we my me can could should would if not no your our their".split(" "));
  const projCache = {};
  function wordVec(w, dims = D + 8) {
    if (dims !== D + 8) {
      const full = wordVec(w);
      const Pm = projCache[dims] || (projCache[dims] = randMat(D + 8, dims, 4242 + dims, 1 / Math.sqrt(dims)));
      return Array.from({ length: dims }, (_, j) => full.reduce((s, x, i) => s + x * Pm[i][j], 0));
    }
    const k = w.toLowerCase().replace(/[^a-z0-9\-]/g, "");
    const f = F[k] || F[k.replace(/s$/, "")];
    const v = new Array(dims).fill(0);
    if (f) { for (const a in f) v[AXES.indexOf(a)] = f[a]; }
    const R = rng(hash(k) % 100000 + 7);
    for (let i = 0; i < dims; i++) v[i] += R.randn() * (f ? 0.06 : 0.35) * (i < D ? (f ? 1 : 0.6) : 1);
    return v;
  }
  const known = (w) => !!(F[w.toLowerCase()] || F[w.toLowerCase().replace(/s$/, "")]);
  function words(text) { return String(text).toLowerCase().match(/[a-z0-9][a-z0-9\-]*/g) || []; }
  // Mean of content-word vectors: a crude but honest sentence embedding.
  // unk < 1 down-weights out-of-vocabulary words (codes, IDs), which is roughly how
  // dense retrievers behave: they blur exact identifiers.
  function embedText(text, { unk = 1, codes = false } = {}) {
    const ws = words(text).filter((w) => !STOP.has(w)).map((w) => (codes && /\d/.test(w) ? "idcode" : w));
    const v = new Array(D + 8).fill(0);
    if (!ws.length) return v;
    let tw = 0;
    for (const w of ws) { const x = wordVec(w); const k = known(w) ? 1 : unk; tw += k; for (let i = 0; i < v.length; i++) v[i] += x[i] * k; }
    return v.map((x) => x / (tw || 1));
  }

  // ------------------------------------------------------------ corpus
  const CORPUS = [
    "the cat sat on the mat", "the dog sat on the rug", "the cat chased the mouse", "the dog chased the cat",
    "a cat is a small animal", "a dog is a loyal animal", "the cat ate the fish", "the dog ate the bone",
    "the king ruled the land", "the queen ruled the land", "the king and the queen sat on the throne",
    "the man walked to the city", "the woman walked to the city", "the prince rode a horse", "the princess rode a horse",
    "paris is the capital of france", "tokyo is the capital of japan", "rome is the capital of italy", "berlin is the capital of germany", "delhi is the capital of india",
    "the model reads the tokens", "the model predicts the next token", "attention mixes the tokens", "the transformer stacks attention layers",
    "i love the warm sun", "i hate the cold rain", "the rain fell on the city", "the sun rose over the sea",
    "the cat sat in the sun", "the dog slept in the rain", "she ate an apple", "he ate a banana", "they ate rice and curry",
  ];
  const BPE_CORPUS = "low low low low low lower lower newest newest newest newest newest newest widest widest widest";

  // ------------------------------------------------------------ RAG documents
  // A fictional e-bike company's help centre: exact codes (where lexical search
  // shines) mixed with paraphrased policies (where semantic search shines).
  const DOCS = [
    { id: "D1", title: "Warranty coverage", text: "Every Nimbus e-bike frame carries a 5-year warranty. Motors and batteries are covered for 2 years or 800 charge cycles, whichever comes first. Wear parts such as tyres, brake pads and chains are not covered." },
    { id: "D2", title: "Returns and refunds", text: "You can return an unused bike within 30 days of delivery for a full refund. Refunds are paid to the original payment method within 7 business days after the bike reaches our warehouse." },
    { id: "D3", title: "Battery care", text: "Store the battery between 20% and 80% charge if you will not ride for a month. Avoid charging below 0°C. A full charge with the standard 4A charger takes about 5 hours." },
    { id: "D4", title: "Model NB-220X specifications", text: "The NB-220X commuter has a 250W hub motor, a 504Wh battery and a rated range of 70 km in eco mode. It weighs 22 kg and supports riders up to 120 kg." },
    { id: "D5", title: "Model NB-410T specifications", text: "The NB-410T trekking bike has a 85Nm mid-drive motor, a 720Wh battery and a rated range of 110 km. It ships with a rear rack and integrated lights." },
    { id: "D6", title: "Shipping to India", text: "We deliver to Bengaluru, Mumbai and Delhi in 3 to 5 days and to other Indian cities in 7 to 10 days. Shipping is free on orders above ₹60,000; otherwise a flat ₹1,500 courier fee applies." },
    { id: "D7", title: "Error code E07", text: "Error E07 means the motor controller detected an over-temperature condition. Stop riding, let the motor cool for 15 minutes, then restart. If E07 returns within a week, book a service appointment." },
    { id: "D8", title: "Error code E12", text: "Error E12 indicates a battery communication fault. Remove the battery, clean the contacts with a dry cloth and reinsert it firmly until it clicks." },
    { id: "D9", title: "Servicing schedule", text: "We recommend a professional service every 1,500 km or 12 months. Service centres in Bengaluru are open Monday to Saturday from 9am to 7pm." },
    { id: "D10", title: "Insurance partner", text: "Theft and accident cover is available through our partner SafeRide for ₹2,400 per year. Claims are filed directly with SafeRide, not with Nimbus." },
    { id: "D11", title: "Trade-in programme", text: "Trade in any working bicycle, electric or not, and receive store credit of up to ₹8,000 toward a new Nimbus. Credit depends on condition and age." },
    { id: "D12", title: "Rider safety", text: "Always wear a helmet. In India, e-bikes with motors up to 250W and a top speed of 25 km/h do not need registration or a licence." },
  ];

  // ------------------------------------------------------------ toy language model
  // Back-off trigram over CORPUS with add-k smoothing. Good enough to give the
  // decoding and speculative-decoding labs realistic, peaked distributions.
  function buildLM(sentences = CORPUS, { k = 0.05, order = 3 } = {}) {
    const vocabSet = new Set(["<s>", "</s>"]);
    const counts = [new Map(), new Map(), new Map()];
    for (const s of sentences) {
      const toks = ["<s>", "<s>", ...s.split(/\s+/), "</s>"];
      toks.forEach((t) => vocabSet.add(t));
      for (let i = 2; i < toks.length; i++) {
        for (let n = 1; n <= order; n++) {
          const ctx = toks.slice(i - n + 1, i).join(" ");
          const m = counts[n - 1];
          if (!m.has(ctx)) m.set(ctx, new Map());
          const c = m.get(ctx); c.set(toks[i], (c.get(toks[i]) || 0) + 1);
        }
      }
    }
    const vocab = [...vocabSet].filter((t) => t !== "<s>");
    function dist(ctxToks, n = order) {
      for (let o = Math.min(n, order); o >= 1; o--) {
        const ctx = ctxToks.slice(ctxToks.length - (o - 1)).join(" ");
        const c = counts[o - 1].get(o === 1 ? "" : ctx);
        if (c && c.size) {
          const tot = [...c.values()].reduce((a, b) => a + b, 0);
          const kk = o === 1 ? k * 4 : k;
          return vocab.map((t) => ((c.get(t) || 0) + kk) / (tot + kk * vocab.length));
        }
      }
      return vocab.map(() => 1 / vocab.length);
    }
    return { vocab, dist, order };
  }

  // ------------------------------------------------------------ byte-level BPE
  // GPT-2-style: regex pre-tokenisation, UTF-8 bytes as the 256 base symbols,
  // greedy merges of the most frequent adjacent pair. Small enough to train in
  // the browser on a few kilobytes of text.
  const PRETOK = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  const enc8 = new TextEncoder();
  const dec8 = new TextDecoder("utf-8", { fatal: true });
  const pretok = (text) => String(text).match(PRETOK) || [];
  function showBytes(bytes) {
    try { const s = dec8.decode(new Uint8Array(bytes)); if (!/[\u0000-\u001f]/.test(s.replace(/\n/g, ""))) return s; } catch (e) {}
    return bytes.map((b) => (b >= 32 && b < 127 ? String.fromCharCode(b) : "\\x" + b.toString(16).padStart(2, "0"))).join("");
  }
  function trainBPE(text, nMerges) {
    const freq = new Map();
    for (const w of pretok(text)) freq.set(w, (freq.get(w) || 0) + 1);
    const words = [...freq.entries()].map(([w, c]) => ({ w, c, s: [...enc8.encode(w)] }));
    const vocab = Array.from({ length: 256 }, (_, i) => [i]);
    const merges = [];
    for (let m = 0; m < nMerges; m++) {
      const pc = new Map();
      for (const o of words) for (let i = 0; i < o.s.length - 1; i++) { const k = o.s[i] + "," + o.s[i + 1]; pc.set(k, (pc.get(k) || 0) + o.c); }
      let best = null, bc = 1;
      for (const [k, c] of pc) if (c > bc) { bc = c; best = k; }
      if (!best) break;
      const [a, b] = best.split(",").map(Number);
      const id = vocab.length;
      vocab.push(vocab[a].concat(vocab[b]));
      merges.push({ a, b, id, count: bc });
      for (const o of words) {
        const out = [];
        for (let i = 0; i < o.s.length; i++) { if (i < o.s.length - 1 && o.s[i] === a && o.s[i + 1] === b) { out.push(id); i++; } else out.push(o.s[i]); }
        o.s = out;
      }
    }
    const rank = new Map(merges.map((m, r) => [m.a + "," + m.b, r]));
    return { merges, vocab, rank, str: (id) => showBytes(vocab[id]) };
  }
  // Encode with the first `limit` merges; returns per-chunk id arrays.
  function encodeBPE(tok, text, limit = Infinity) {
    return pretok(text).map((w) => {
      let s = [...enc8.encode(w)];
      for (;;) {
        let br = Infinity, bi = -1;
        for (let i = 0; i < s.length - 1; i++) { const r = tok.rank.get(s[i] + "," + s[i + 1]); if (r != null && r < br && r < limit) { br = r; bi = i; } }
        if (bi < 0) break;
        const m = tok.merges[br];
        const out = [];
        for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === m.a && s[i + 1] === m.b) { out.push(m.id); i++; } else out.push(s[i]); }
        s = out;
      }
      return s;
    });
  }
  const TOK_TEXT = `Large language models read text as tokens. A tokenizer splits the text into pieces, and the model learns an embedding for every piece in its vocabulary. The most common pieces become single tokens: the, and, ing, tion, model, token. Rare words are built from smaller pieces, so the model can still read words it has never seen before. The training text for the tokenizer decides which pieces are common, which is why English text is cheap and other languages can cost more tokens. Numbers like 2026 and 3.14159 are split into short digit groups. The model predicts the next token, then the next, then the next, until it decides to stop.
When you type a question, the words you write are turned into numbers before the model sees them. The model does not see letters or words; it sees a long list of token ids. Each id points to a row in a large table of vectors, and those vectors are what flow through the layers of the network. At the end, the network produces a score for every token in the vocabulary, and one of them is chosen as the next word of the answer.
A good tokenizer balances two things. A bigger vocabulary means shorter sequences, so the model can read more text at once and generate answers faster. A smaller vocabulary means each token is seen more often during training, so its embedding is learned better. Most modern models use between fifty thousand and two hundred and fifty thousand tokens. They learn their merges from a large sample of the same text the model will be trained on, including code, mathematics and many languages.
def tokenize(text):
    return text.split()  # the simplest tokenizer splits on spaces
for token in tokens:
    print(token)
The tokenizer is trained once and then frozen together with the model. If you change the tokenizer later, every embedding has to be learned again. That is why the tokenizer is one of the first and most important decisions when training a new language model, and why people still argue about the right vocabulary size, the right way to split numbers, and whether we should read raw bytes instead.`;

  // ------------------------------------------------------------ widgets
  // Coloured token strip, tiktokenizer style. tokens: [{t, id?, cls?}] or strings.
  function tokStrip(tokens, { ids = false, sel = null, title = null, space = "·" } = {}) {
    return `<div class="tk-strip">${tokens.map((tk, i) => {
      const o = typeof tk === "string" ? { t: tk } : tk;
      const txt = esc(o.t).replace(/ /g, `<span class="tk-sp">${space}</span>`).replace(/\n/g, "↵");
      return `<span class="tk tk-c${(o.c != null ? o.c : i) % 7}${sel === i ? " on" : ""}${o.cls ? " " + o.cls : ""}" data-i="${i}"${title || o.title ? ` title="${esc(o.title || title(o, i))}"` : ""}>${txt || "&nbsp;"}${ids && o.id != null ? `<sub>${o.id}</sub>` : ""}</span>`;
    }).join("")}</div>`;
  }

  // Sequence diagram. actors: [{id,label,sub}], msgs: [{from,to,label,sub,kind:'req'|'res'|'note'|'self',color}]
  function seq(el, { actors, msgs, upto = msgs.length - 1, hl = upto, w = 720, rowH = 34, top = 50 }) {
    const n = actors.length;
    const h = top + Math.max(1, msgs.length) * rowH + 18;
    const xs = new Map(actors.map((a, i) => [a.id, 60 + (i * (w - 120)) / Math.max(1, n - 1)]));
    let s = `<svg viewBox="0 0 ${w} ${h}" class="seq-svg" role="img" aria-label="sequence diagram">`;
    s += `<defs><marker id="sq-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--text-faint)"/></marker><marker id="sq-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--accent)"/></marker></defs>`;
    for (const a of actors) {
      const x = xs.get(a.id);
      s += `<line x1="${x}" x2="${x}" y1="${top - 8}" y2="${h - 6}" class="seq-life"/>`;
      s += `<rect x="${x - 56}" y="4" width="112" height="${a.sub ? 34 : 26}" rx="6" class="seq-actor"${a.color ? ` style="stroke:${a.color}"` : ""}/>`;
      s += `<text x="${x}" y="${a.sub ? 19 : 21}" text-anchor="middle" class="seq-al">${esc(a.label)}</text>`;
      if (a.sub) s += `<text x="${x}" y="31" text-anchor="middle" class="seq-as">${esc(a.sub)}</text>`;
    }
    msgs.forEach((m, i) => {
      if (i > upto) return;
      const y = top + i * rowH + 16;
      const on = i === hl;
      const x1 = xs.get(m.from), x2 = xs.get(m.to != null ? m.to : m.from);
      const cls = `seq-msg${on ? " on" : ""}${m.kind === "res" ? " res" : ""}`;
      if (m.kind === "note" || x1 === x2) {
        const tw = Math.max(90, Math.min(300, (m.label || "").length * 6.4 + 18));
        s += `<rect x="${x1 - tw / 2}" y="${y - 13}" width="${tw}" height="${m.sub ? 26 : 19}" rx="4" class="seq-note${on ? " on" : ""}"${m.color ? ` style="stroke:${m.color}"` : ""}/>`;
        s += `<text x="${x1}" y="${y}" text-anchor="middle" class="seq-ml">${esc(m.label)}</text>`;
        if (m.sub) s += `<text x="${x1}" y="${y + 10}" text-anchor="middle" class="seq-ms">${esc(m.sub)}</text>`;
      } else {
        s += `<line x1="${x1}" x2="${x2 + (x2 > x1 ? -3 : 3)}" y1="${y}" y2="${y}" class="${cls}" marker-end="url(#${on ? "sq-on" : "sq-a"})"${m.color && !on ? ` style="stroke:${m.color}"` : ""}/>`;
        s += `<text x="${(x1 + x2) / 2}" y="${y - 5}" text-anchor="middle" class="seq-ml${on ? " on" : ""}">${esc(m.label)}</text>`;
        if (m.sub) s += `<text x="${(x1 + x2) / 2}" y="${y + 11}" text-anchor="middle" class="seq-ms">${esc(m.sub)}</text>`;
      }
    });
    s += `</svg>`;
    el.innerHTML = s;
  }

  // Chat transcript. msgs: [{role:'system'|'user'|'assistant'|'tool', text, meta}]
  function chat(msgs, { hl = null } = {}) {
    return `<div class="chat">${msgs.map((m, i) => `<div class="chat-msg r-${m.role}${hl === i ? " on" : ""}${m.dim ? " dim" : ""}"><div class="chat-role">${esc(m.label || m.role)}${m.meta ? `<span class="chat-meta">${esc(m.meta)}</span>` : ""}</div><div class="chat-text">${m.html != null ? m.html : esc(m.text)}</div></div>`).join("")}</div>`;
  }

  // Syntax-coloured JSON.
  function json(obj, indent = 2) {
    const src = typeof obj === "string" ? obj : JSON.stringify(obj, null, indent);
    return `<pre class="json">${esc(src).replace(/(&quot;|")((?:\\.|[^"\\])*?)(&quot;|")(\s*:)?|\b(true|false|null)\b|-?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b/g, (m, q1, body, q2, colon, lit) => {
      if (lit) return `<span class="j-lit">${m}</span>`;
      if (q1) return colon ? `<span class="j-key">"${body}"</span>${colon}` : `<span class="j-str">"${body}"</span>`;
      return `<span class="j-num">${m}</span>`;
    })}</pre>`;
  }

  // Horizontal pipeline of stages. nodes: [{id,label,sub}], state: {active, done:Set}
  function pipe(nodes, { active = null, done = [] } = {}) {
    const D_ = new Set(done);
    return `<div class="pipe">${nodes.map((n, i) => `${i ? `<span class="pipe-arrow">→</span>` : ""}<div class="pipe-node${n.id === active ? " on" : ""}${D_.has(n.id) ? " done" : ""}"><b>${esc(n.label)}</b>${n.sub ? `<span>${esc(n.sub)}</span>` : ""}</div>`).join("")}</div>`;
  }

  // Stacked budget bar. segs: [{label, value, color}], total
  function stack(segs, total, { unit = "tokens", h = 26 } = {}) {
    const used = segs.reduce((s, x) => s + x.value, 0);
    const over = used > total;
    const denom = Math.max(total, used);
    return `<div class="stack${over ? " over" : ""}"><div class="stack-bar" style="height:${h}px">${segs.map((s) => `<span style="width:${(s.value / denom) * 100}%;background:${s.color}" title="${esc(s.label)}: ${fmtNum(s.value)} ${unit}"></span>`).join("")}${over ? "" : `<span class="stack-free" style="width:${((total - used) / denom) * 100}%"></span>`}${over ? `<i class="stack-limit" style="left:${(total / denom) * 100}%"></i>` : ""}</div>
      <div class="stack-legend">${segs.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.label)} <b>${fmtNum(s.value)}</b></span>`).join("")}<span class="stack-tot">${fmtNum(used)} / ${fmtNum(total)} ${unit}${over ? " · over budget" : ""}</span></div></div>`;
  }

  // Horizontal probability bars as HTML (fast to redraw every frame).
  function pbars(items, { max = null, digits = 2, pct = true, w = 160 } = {}) {
    const mx = max != null ? max : Math.max(1e-9, ...items.map((d) => d.v));
    return `<div class="pbars">${items.map((d) => `<div class="pb-row${d.on ? " on" : ""}${d.off ? " off" : ""}"><span class="pb-l" title="${esc(d.l)}">${esc(d.l)}</span><span class="pb-track" style="width:${w}px"><span class="pb-fill" style="width:${clamp(d.v / mx, 0, 1) * 100}%;${d.color ? `background:${d.color}` : ""}"></span></span><span class="pb-v">${d.text != null ? d.text : pct ? (d.v * 100).toFixed(digits === 2 ? 1 : digits) + "%" : (+d.v).toFixed(digits)}</span></div>`).join("")}</div>`;
  }


  // ------------------------------------------------------------ retrieval helpers
  // Light stemming + stop-word removal for lexical search.
  const stem = (w) => (w.length > 4 ? w.replace(/(ing|ies|ed|es|s)$/, (m) => (m === "ies" ? "y" : "")) : w);
  const irTokens = (t) => words(t).filter((w) => !STOP.has(w)).map(stem);
  // Okapi BM25 over an array of {id, text} docs. score(q) returns every doc with its
  // total score and per-term contributions (so labs can show *why* a doc ranks).
  function bm25(docs, { k1 = 1.2, b = 0.75 } = {}) {
    const toks = docs.map((d) => irTokens((d.title ? d.title + " " : "") + d.text));
    const N = docs.length, avgdl = toks.reduce((s, t) => s + t.length, 0) / Math.max(1, N);
    const df = new Map();
    for (const t of toks) for (const w of new Set(t)) df.set(w, (df.get(w) || 0) + 1);
    const idf = (w) => Math.log(1 + (N - (df.get(w) || 0) + 0.5) / ((df.get(w) || 0) + 0.5));
    function score(q) {
      const qt = [...new Set(irTokens(q))];
      return docs.map((d, i) => {
        const terms = {}; let s = 0;
        const dl = toks[i].length;
        for (const w of qt) {
          const tf = toks[i].filter((x) => x === w).length;
          if (!tf) continue;
          const c = idf(w) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * dl) / avgdl));
          terms[w] = c; s += c;
        }
        return { i, id: d.id, s, terms };
      });
    }
    return { score, idf, df, avgdl, toks, qTokens: (q) => [...new Set(irTokens(q))] };
  }
  const denseScores = (docs, q) => { const qv = embedText(q, { unk: 0.3, codes: true }); return docs.map((d, i) => ({ i, id: d.id, s: cos(qv, embedText((d.title ? d.title + " " : "") + d.text, { unk: 0.3, codes: true })) })); };
  // rank map: id -> 1-based rank. With positive=true, zero-score docs get no rank
  // (a lexical retriever returns nothing for them).
  const rankOf = (scores, { positive = false } = {}) => { const r = [...scores].sort((a, b) => b.s - a.s); const m = {}; r.forEach((x, k) => { if (!positive || x.s > 0) m[x.id] = k + 1; }); return { order: r, rank: m }; };
  // Reciprocal rank fusion: sum over rankers of 1/(k + rank).
  function rrf(rankMaps, ids, k = 60) { return ids.map((id) => ({ id, s: rankMaps.reduce((s, m) => s + (m[id] ? 1 / (k + m[id]) : 0), 0) })); }
  const sentences = (text) => String(text).match(/[^.!?]+[.!?]+(\s|$)|[^.!?]+$/g)?.map((x) => x.trim()).filter(Boolean) || [];
  // Evaluation questions over DOCS with gold document ids and a reference answer.
  const QA = [
    { q: "What does E07 mean?", ev: "over-temperature", gold: ["D7"], a: "The motor controller detected an over-temperature condition." },
    { q: "Can I send my bicycle back for my money?", ev: "full refund", gold: ["D2"], a: "Yes, an unused bike within 30 days of delivery, refunded within 7 business days." },
    { q: "How long does a full charge take?", ev: "about 5 hours", gold: ["D3"], a: "About 5 hours with the standard 4A charger." },
    { q: "NB-410T range", ev: "110 km", gold: ["D5"], a: "110 km rated range." },
    { q: "Is the motor covered if it breaks after a year?", ev: "2 years or 800 charge cycles", gold: ["D1"], a: "Yes, motors are covered for 2 years or 800 charge cycles." },
    { q: "Do I need a licence to ride an e-bike in India?", ev: "do not need registration", gold: ["D12"], a: "No, if the motor is up to 250W and top speed 25 km/h." },
    { q: "How much is delivery to Mumbai?", ev: "₹1,500 courier fee", gold: ["D6"], a: "Free above ₹60,000, otherwise ₹1,500." },
    { q: "Battery not detected by the bike, what should I do?", ev: "clean the contacts", gold: ["D8"], a: "Remove the battery, clean the contacts and reinsert it until it clicks." },
    { q: "Who pays out if my bike is stolen?", ev: "filed directly with SafeRide", gold: ["D10"], a: "SafeRide, the insurance partner." },
    { q: "Can I exchange my old cycle for credit?", ev: "store credit of up to ₹8,000", gold: ["D11"], a: "Yes, up to ₹8,000 store credit." },
    { q: "When are service centres in Bengaluru open?", ev: "9am to 7pm", gold: ["D9"], a: "Monday to Saturday, 9am to 7pm." },
    { q: "How often should the bike be serviced?", ev: "every 1,500 km or 12 months", gold: ["D9"], a: "Every 1,500 km or 12 months." },
    { q: "Am I protected if a car crashes into me?", ev: "Theft and accident cover", gold: ["D10"], a: "Accident cover is available through SafeRide for ₹2,400 per year." },
  ];


  // ------------------------------------------------------------ reference diagrams
  // Box-and-arrow SVG for the reference pages. spec: { w, h, nodes: [{id, label, sub, x, y, w, h, c, kind}],
  // edges: [{from, to, label, dash, bend, side}], groups: [{label, x, y, w, h, c}] }. kind: "store" | "gate" | "llm" | "io".
  let diagN = 0;
  function flowDiagram(spec) {
    const id = "fd" + ++diagN, N = Object.fromEntries(spec.nodes.map((n) => [n.id, n]));
    const C = (c) => (typeof Lab !== "undefined" && Lab.col ? Lab.col(c) : `var(--series-${(c % 7) + 1})`);
    const bw = (n) => n.w || Math.min(210, Math.max(104, n.label.length * 7.4 + 26, n.sub ? n.sub.length * 5.4 + 22 : 0)), bh = (n) => n.h || (n.sub ? 42 : 30);
    const W = Math.max(spec.w || 0, ...spec.nodes.map((n) => n.x + bw(n) + 10));
    const H = Math.max(spec.h || 0, ...spec.nodes.map((n) => n.y + bh(n) + 10), ...(spec.groups || []).map((g) => g.y + g.h + 6));
    let s = `<svg class="lab-svg fd-svg" viewBox="0 0 ${W} ${H}" style="width:100%;min-width:min(100%,${Math.min(W, 620)}px);max-width:${W}px;background:transparent;border:0" role="img" aria-label="${esc(spec.caption || "workflow diagram")}"><defs><marker id="${id}a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-dim)"/></marker></defs>`;
    (spec.groups || []).forEach((g) => { s += `<rect x="${g.x}" y="${g.y}" width="${g.w}" height="${g.h}" rx="12" fill="${C(g.c || 6)}" fill-opacity=".07" stroke="${C(g.c || 6)}" stroke-opacity=".6" stroke-dasharray="5 4"/><text x="${g.x + 10}" y="${g.y + 15}" class="lbl" style="font-size:10px;fill:${C(g.c || 6)}">${esc(g.label)}</text>`; });
    const box = (n) => ({ x: n.x, y: n.y, w: bw(n), h: bh(n), cx: n.x + bw(n) / 2, cy: n.y + bh(n) / 2 });
    const edgePt = (b, tx, ty) => { const dx = tx - b.cx, dy = ty - b.cy; const k = Math.min(Math.abs(dx) > 1e-6 ? b.w / 2 / Math.abs(dx) : 1e9, Math.abs(dy) > 1e-6 ? b.h / 2 / Math.abs(dy) : 1e9); return [b.cx + dx * k, b.cy + dy * k]; };
    (spec.edges || []).forEach((e) => {
      if (!N[e.from] || !N[e.to]) return;
      const a = box(N[e.from]), b = box(N[e.to]);
      const [sx, sy] = edgePt(a, b.cx, b.cy), [ex, ey] = edgePt(b, a.cx, a.cy);
      const bend = e.bend || 0, horiz = Math.abs(ex - sx) >= Math.abs(ey - sy);
      const mx = (sx + ex) / 2 + (horiz ? 0 : bend), my = (sy + ey) / 2 + (horiz ? bend : 0);
      s += `<path d="M${sx.toFixed(1)},${sy.toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}" fill="none" stroke="var(--text-dim)" stroke-width="1.3" ${e.dash ? 'stroke-dasharray="5 4"' : ""} marker-end="url(#${id}a)"/>`;
      if (e.label) { const lx = (sx + 2 * mx + ex) / 4, ly = (sy + 2 * my + ey) / 4; s += `<rect x="${(lx - e.label.length * 2.9 - 4).toFixed(1)}" y="${(ly - 9).toFixed(1)}" width="${e.label.length * 5.8 + 8}" height="13" rx="3" fill="var(--bg-raised)" opacity=".94"/><text x="${lx.toFixed(1)}" y="${(ly + 1).toFixed(1)}" text-anchor="middle" class="lbl halo" style="font-size:9.5px">${esc(e.label)}</text>`; }
    });
    spec.nodes.forEach((n) => {
      const b = box(n), c = C(n.c != null ? n.c : 6), k = n.kind;
      const fill = k === "llm" ? `color-mix(in srgb, ${c} 26%, var(--bg-raised))` : k === "gate" ? `color-mix(in srgb, var(--series-4) 18%, var(--bg-raised))` : k === "store" ? `color-mix(in srgb, ${c} 12%, var(--bg-raised))` : k === "io" ? "var(--bg-inset)" : `color-mix(in srgb, ${c} 14%, var(--bg-raised))`;
      s += `<rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="${k === "store" ? 14 : k === "io" ? b.h / 2 : 7}" fill="${fill}" stroke="${k === "gate" ? "var(--series-4)" : c}" stroke-width="1.2" ${k === "store" ? 'stroke-dasharray="4 2"' : ""}/>`;
      s += `<text x="${b.cx}" y="${b.y + (n.sub ? 16 : b.h / 2 + 4)}" text-anchor="middle" class="lbl-strong" style="font-size:10.5px">${esc(n.label)}</text>`;
      if (n.sub) s += `<text x="${b.cx}" y="${b.y + 30}" text-anchor="middle" class="lbl" style="font-size:9px">${esc(n.sub)}</text>`;
    });
    return s + `</svg>`;
  }
  // Shorthand for a reference "extras" block registered next to the lab.
  function extras(id, x) { window.MLExtras[id] = x; }
  const ML_LAB = "https://1mystic.github.io/ML-Algos/";

  return {
    esc, clamp, dot, norm, cos, add, sub, scale, matmul, T, matvec, softmax, logsumexp, entropy, argmax, hash, rng, randMat, pca2, fmtBytes, fmtNum,
    AXES, wordVec, embedText, words, known, STOP, CORPUS, BPE_CORPUS, DOCS, buildLM,
    pretok, trainBPE, encodeBPE, showBytes, TOK_TEXT,
    tokStrip, seq, chat, json, pipe, stack, pbars, extras, ML_LAB,
    stem, irTokens, bm25, denseScores, rankOf, rrf, sentences, QA, flowDiagram,
  };
})();
