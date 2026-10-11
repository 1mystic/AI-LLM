(() => {
  const { ui, col, fmt, esc } = Lab;
  function requests(n, seed) {
    const R = LLM.rng(seed);
    return Array.from({ length: n }, (_, i) => ({ id: i, arrive: Math.floor(i * 1.5 + R.next() * 2), out: 3 + R.int(18), prompt: 20 + R.int(200) }));
  }
  function simulate(reqs, B, mode) {
    // iteration-level simulation; each iteration produces 1 token per active seq; prefill takes 1 iteration
    const slots = Array.from({ length: B }, () => null);
    const queue = reqs.map((r) => ({ ...r, left: r.out, start: null, end: null, slot: null, prefilled: false }));
    const segs = [];
    let t = 0, done = 0;
    const waiting = () => queue.filter((r) => r.start == null && r.arrive <= t);
    while (done < queue.length && t < 400) {
      if (mode === "static") {
        if (slots.every((s) => s == null)) {
          const w = waiting().slice(0, B);
          if (w.length === B || (w.length && queue.filter((r) => r.start == null).length === w.length)) w.forEach((r, i) => { slots[i] = r; r.start = t; r.slot = i; });
        }
      } else {
        for (let i = 0; i < B; i++) if (!slots[i]) { const w = waiting()[0]; if (w) { slots[i] = w; w.start = t; w.slot = i; } }
      }
      const active = slots.filter(Boolean).length;
      for (let i = 0; i < B; i++) {
        const r = slots[i]; if (!r || r.end != null) { segs.push({ t, i, kind: "idle" }); continue; }
        if (!r.prefilled) { r.prefilled = true; segs.push({ t, i, id: r.id, kind: "prefill" }); continue; }
        r.left--; segs.push({ t, i, id: r.id, kind: "decode" });
        if (r.left <= 0) { r.end = t; done++; if (mode !== "static") slots[i] = null; }
      }
      if (mode === "static" && slots.some(Boolean) && slots.every((s) => !s || s.end != null)) { for (let i = 0; i < B; i++) slots[i] = null; }
      t++;
    }
    const lat = queue.map((r) => r.end - r.arrive + 1);
    const toks = queue.reduce((s, r) => s + r.out, 0);
    const busy = segs.filter((s) => s.kind !== "idle").length;
    return { segs, T: t, lat: lat.reduce((a, b) => a + b, 0) / lat.length, tput: toks / t, util: busy / (t * B), queue };
  }
  function buildFrames(P) {
    const reqs = requests(P.n, P.seed);
    const st = simulate(reqs, P.B, "static"), ct = simulate(reqs, P.B, "continuous");
    const frames = [];
    frames.push({ phase: "static", major: true, title: `Static batching: ${P.n} requests, batch size ${P.B}, finishes at iteration ${st.T}`, text: "Classic batching waits to fill a batch, then runs it until the longest sequence finishes. Short requests sit idle (grey) while the longest one keeps going, and new requests wait for the whole batch to end.", tex: "\\text{batch time}=\\max_i\\ \\text{len}_i", st: { v: "gantt", sim: st, other: ct, mode: "static" } });
    frames.push({ phase: "cont", major: true, title: `Continuous batching: same requests finish at iteration ${ct.T} (${fmt(st.T / ct.T, 2)}× faster)`, text: "Iteration-level scheduling (Orca, 2022; vLLM, TGI, SGLang): after every decode step, finished sequences leave and waiting requests join immediately. GPU slots stay busy, throughput and latency both improve.", tex: "\\text{schedule per iteration, not per batch}", st: { v: "gantt", sim: ct, other: st, mode: "continuous" } });
    frames.push({ phase: "mem", major: true, title: "KV memory: contiguous pre-allocation wastes most of it", text: `Early servers reserved a contiguous KV region for each request's maximum length (${P.maxLen} tokens). Requests rarely use it all, so memory was fragmented and reserved-but-empty; the vLLM paper measured only 20–38% of KV memory actually used.`, tex: "\\text{waste}=\\sum_i(\\text{max\\_len}-\\text{len}_i)", st: { v: "mem", paged: false, reqs } });
    frames.push({ phase: "mem", title: "PagedAttention: fixed-size blocks allocated on demand", text: `vLLM (Kwon et al., 2023) splits each sequence's KV cache into blocks of ${P.block} tokens, mapped through a block table like virtual-memory pages. Blocks are allocated only as tokens arrive and need not be contiguous; waste is under one block per sequence, so 2–4× more sequences fit.`, tex: "\\text{blocks}_i=\\lceil\\text{len}_i/\\text{block}\\rceil", st: { v: "mem", paged: true, reqs } });
    frames.push({ phase: "mem", title: "Prefix sharing: identical prompt prefixes share blocks", text: "Requests with the same system prompt or few-shot examples can point to the same physical KV blocks (copy-on-write). SGLang's RadixAttention keeps a tree of cached prefixes across requests, the server-side mechanism behind API prompt caching.", tex: "\\text{shared blocks}=\\lfloor\\text{common prefix}/\\text{block}\\rfloor", st: { v: "mem", paged: true, share: true, reqs } });
    frames.push({ phase: "cost", major: true, title: "Latency metrics and cost per million tokens", text: "Time to first token (TTFT) is dominated by prefill; time per output token (TPOT) by memory bandwidth. Throughput per GPU sets cost. Larger batches raise throughput but also each user's TPOT, the central serving trade-off; disaggregating prefill and decode onto separate GPUs (DistServe, NVIDIA Dynamo, llm-d) lets each be tuned separately.", tex: "\\$/\\text{M tok}=\\frac{\\$/\\text{GPU-hour}}{3600\\cdot\\text{tok/s per GPU}}\\times10^6", st: { v: "cost" } });
    return { frames, st, ct };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "serve", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      legend: ui.legend([["var(--series-5)", "prefill"], ["var(--series-1)", "decode"], ["var(--bg-inset)", "idle slot"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "workload", html: ui.range("n", "requests", 6, 24, 1, 14) + ui.range("B", "batch slots", 2, 8, 1, 4) + ui.range("seed", "seed", 1, 30, 1, 2) },
        { title: "KV memory", html: ui.select("maxLen", "reserved max length", [[256, "256"], [512, "512"], [2048, "2,048"]], 512) + ui.select("block", "block size (tokens)", [[16, "16"], [32, "32"], [64, "64"]], 16) },
        { title: "cost", html: ui.range("gpuh", "GPU price ($/hour)", 1, 10, 0.25, 3) + ui.range("tps", "throughput per GPU (tok/s)", 200, 20000, 100, 3000) },
      ],
      phases: { static: { label: "static batching", color: 1 }, cont: { label: "continuous batching", color: 2 }, mem: { label: "paged KV", color: 4 }, cost: { label: "cost", color: 3 } },
      panels: [{ id: "cmp", title: "static vs continuous", html: `<div data-r="cmp"></div>` }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ n: lab.val("n"), B: lab.val("B"), seed: lab.val("seed"), maxLen: +lab.val("maxLen"), block: +lab.val("block") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); cmp(); }
    function cmp() {
      const s = R.st, c = R.ct;
      lab.R("cmp").innerHTML = `<table class="mini-table"><tr><th></th><th>static</th><th>continuous</th></tr><tr><td>iterations to finish</td><td>${s.T}</td><td>${c.T}</td></tr><tr><td>mean latency (iters)</td><td>${fmt(s.lat, 1)}</td><td>${fmt(c.lat, 1)}</td></tr><tr><td>tokens / iteration</td><td>${fmt(s.tput, 2)}</td><td>${fmt(c.tput, 2)}</td></tr><tr><td>slot utilisation</td><td>${(s.util * 100).toFixed(0)}%</td><td>${(c.util * 100).toFixed(0)}%</td></tr></table>`;
    }
    function render(f) {
      const st = f.st, el = lab.R("st"), p = P();
      if (st.v === "gantt") {
        const sim = st.sim, T = Math.max(R.st.T, R.ct.T);
        const cw = Math.max(4, Math.min(16, 660 / T));
        let svg = `<svg viewBox="0 0 ${70 + T * cw + 10} ${p.B * 26 + 30}" style="width:100%;height:auto">`;
        for (let i = 0; i < p.B; i++) svg += `<text x="4" y="${18 + i * 26}" class="lbl" style="font-size:10px;fill:var(--text-faint)">slot ${i + 1}</text>`;
        for (const sg of sim.segs) svg += `<rect x="${70 + sg.t * cw}" y="${6 + sg.i * 26}" width="${cw - 1}" height="20" rx="2" fill="${sg.kind === "idle" ? "var(--bg-inset)" : sg.kind === "prefill" ? "var(--series-5)" : `color-mix(in srgb, ${col(sg.id)} 75%, transparent)`}"><title>${sg.kind}${sg.id != null ? " · request " + (sg.id + 1) : ""}</title></rect>`;
        svg += `<line x1="${70 + sim.T * cw}" x2="${70 + sim.T * cw}" y1="0" y2="${p.B * 26 + 8}" stroke="var(--accent)" stroke-dasharray="4 3"/><text x="${70 + sim.T * cw + 4}" y="${p.B * 26 + 22}" class="lbl" style="font-size:10px">done @ ${sim.T}</text></svg>`;
        el.innerHTML = `<div class="sub-cap">${st.mode} batching · each cell = one model iteration · colour = request</div>${svg}<div class="g4" style="margin-top:10px"><div class="box"><h5>iterations</h5><div class="big-num">${sim.T}</div></div><div class="box"><h5>mean latency</h5><div class="big-num">${fmt(sim.lat, 1)}</div></div><div class="box"><h5>tokens / iter</h5><div class="big-num">${fmt(sim.tput, 2)}</div></div><div class="box"><h5>utilisation</h5><div class="big-num">${(sim.util * 100).toFixed(0)}%</div></div></div>`;
      } else if (st.v === "mem") {
        const nb = 96, blk = p.block;
        const reqs = st.reqs.slice(0, 6).map((r, i) => ({ ...r, len: r.prompt + r.out * 8 }));
        const cells = new Array(nb).fill(null);
        let used = 0, reserved = 0, fitted = 0;
        if (!st.paged) {
          let pos = 0;
          for (const r of reqs) { const res = Math.ceil(p.maxLen / blk), use = Math.ceil(Math.min(r.len, p.maxLen) / blk); if (pos + res > nb) break; for (let k = 0; k < res; k++) cells[pos + k] = { id: r.id, used: k < use }; pos += res; used += use; reserved += res; fitted++; }
        } else {
          const R2 = LLM.rng(p.seed + 9); const free = Array.from({ length: nb }, (_, i) => i).sort(() => R2.next() - 0.5);
          const shared = st.share ? Math.floor(Math.min(...reqs.map((r) => r.prompt)) / blk) : 0;
          const sharedBlocks = free.splice(0, shared); sharedBlocks.forEach((b) => (cells[b] = { id: "S", used: true }));
          used += shared; reserved += shared;
          for (const r of reqs) { const need = Math.ceil(r.len / blk) - shared; if (need > free.length) break; free.splice(0, need).forEach((b) => (cells[b] = { id: r.id, used: true })); used += need; reserved += need; fitted++; }
        }
        el.innerHTML = `<div class="sub-cap">${nb} KV blocks of ${blk} tokens · ${st.paged ? (st.share ? "paged + shared prefix (striped)" : "paged, non-contiguous") : `contiguous, ${p.maxLen} tokens reserved per request`}</div><div style="display:grid;grid-template-columns:repeat(16,1fr);gap:3px">${cells.map((c) => `<div title="${c ? (c.id === "S" ? "shared prefix" : "request " + (c.id + 1)) + (c.used ? "" : " (reserved, empty)") : "free"}" style="height:22px;border-radius:3px;${c ? (c.id === "S" ? "background:repeating-linear-gradient(45deg,var(--series-4),var(--series-4) 4px,transparent 4px,transparent 8px)" : `background:color-mix(in srgb, ${col(c.id)} ${c.used ? 80 : 18}%, transparent);${c.used ? "" : "border:1px dashed " + col(c.id)}`) : "background:var(--bg-inset)"}"></div>`).join("")}</div><div class="g3" style="margin-top:10px"><div class="box"><h5>requests fitted</h5><div class="big-num">${fitted} / ${reqs.length}</div></div><div class="box"><h5>blocks holding data</h5><div class="big-num">${used}</div></div><div class="box"><h5>reserved but empty</h5><div class="big-num">${reserved - used}</div></div></div>`;
      } else {
        const gph = lab.val("gpuh"), tps = lab.val("tps");
        const cost = (gph / (3600 * tps)) * 1e6;
        el.innerHTML = `<div class="g2"><div class="box"><h5>cost per million output tokens</h5><div class="big-num">$${fmt(cost, 3)}</div><div class="dimtxt" style="font-size:12px">at $${gph}/GPU-hour and ${tps} tok/s per GPU (aggregate over the batch)</div></div><div class="box"><h5>key latency metrics</h5><ul class="info-list" style="font-size:12px"><li><b>TTFT</b>: queueing + prefill of the prompt</li><li><b>TPOT / ITL</b>: time per output token while streaming</li><li><b>end-to-end</b> ≈ TTFT + TPOT × output tokens</li><li>bigger batch → more tok/s per GPU, slower per user</li></ul></div></div>`;
      }
      lab.readout(`<div class="kv"><span>requests</span><b>${p.n}</b><span>slots</span><b>${p.B}</b><span>speed-up (continuous)</span><b>${fmt(R.st.T / R.ct.T, 2)}×</b></div>`);
    }
    lab.watch(["n", "B", "seed", "maxLen", "block"], () => rebuild("end"));
    lab.watch(["gpuh", "tps"], () => lab.player.redraw());
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("serving", {
    traits: { stage: "inference", year: "2023", level: 2, math: 1, prod: 3, trend: false },
    tex: [
      { name: "End-to-end latency", tex: "T_{\\text{e2e}}=\\text{TTFT}+\\text{TPOT}\\cdot(n_{\\text{out}}-1)" },
      { name: "Throughput", tex: "\\text{tok/s}=\\frac{\\text{batch}\\times1}{\\text{TPOT}}" },
      { name: "Cost", tex: "\\$/\\text{M tok}=\\frac{10^6\\cdot\\$/\\text{h}}{3600\\cdot\\text{tok/s}}" },
      { name: "Paged blocks", tex: "\\lceil L/b\\rceil\\ \\text{blocks per sequence}" },
    ],
    complexity: { train: "-", predict: "decode: memory-bound; prefill: compute-bound", memory: "weights + KV(batch × context)", note: "Batching amortises the weight reads across sequences, raising tokens per second until KV reads or compute become the limit." },
    history: [
      { year: "2022", text: "<b>Yu et al.</b>: Orca, iteration-level scheduling (continuous batching)." },
      { year: "2023", text: "<b>Kwon et al.</b>: vLLM and PagedAttention; Hugging Face TGI; TensorRT-LLM." },
      { year: "2024", text: "<b>SGLang</b> (RadixAttention prefix caching); chunked prefill; <b>DistServe</b>/<b>Splitwise</b>: disaggregated prefill and decode." },
      { year: "2025-26", text: "NVIDIA Dynamo, llm-d, KV-cache offloading tiers; wide expert parallelism for serving large MoE models like DeepSeek." },
    ],
    libraries: [["vLLM", "vllm serve <model> --max-num-seqs 256 --enable-prefix-caching"], ["SGLang", "python -m sglang.launch_server --model-path <model>"], ["TensorRT-LLM / Triton", "in-flight batching"], ["llama.cpp / Ollama", "local single-user serving"]],
    related: [{ id: "kv-cache", why: "what's being managed" }, { id: "speculative-decoding", why: "latency" }, { id: "quantization", why: "fit more" }, { id: "cag", why: "prefix caching at scale" }],
  });

  MLApp.register({
    id: "serving",
    name: "Batching, PagedAttention & Serving Cost",
    category: "Inference & Serving",
    tagline: "keep the GPU busy, keep memory dense",
    description: "Simulate an inference server: static batching leaves slots idle until the longest request ends, continuous batching refills them every iteration; contiguous KV allocation wastes memory, PagedAttention's blocks and shared prefixes don't. Finish with TTFT/TPOT and a cost-per-million-tokens calculator.",
    info: {
      type: "Systems - scheduling and memory management for high-throughput LLM inference.",
      scenario: "Any multi-user deployment: APIs, internal assistants, batch processing.",
      inputs: "Incoming requests (prompt and output lengths), GPU memory, model.",
      output: "A schedule that maximises throughput within latency targets.",
      intuition: {
        definition: "One request alone wastes a GPU: decoding reads all weights to produce one token. Batching many requests shares those reads. Continuous batching keeps the batch full as requests come and go, and paged KV memory packs their caches tightly so more requests fit at once.",
        steps: ["Queue requests.", "Each iteration: admit waiting requests into free slots (prefill), decode one token for all active ones.", "Free slots and KV blocks as sequences finish.", "Share KV blocks for common prefixes.", "Monitor TTFT, TPOT, throughput; tune max batch."],
        applications: ["LLM APIs", "Enterprise chat", "Batch summarisation", "Agent backends"],
      },
      math: [
        { title: "Static batch time", formula: "max_i len_i", note: "Short requests wait for the longest." },
        { title: "Continuous", formula: "per-iteration admission", note: "Utilisation near 100% under load." },
        { title: "KV waste (contiguous)", formula: "Σ (max_len − len_i)", note: "Plus fragmentation." },
        { title: "KV waste (paged)", formula: "< block size per sequence", note: "Near-zero internal fragmentation." },
      ],
      pipeline: [{ label: "queue" }, { label: "scheduler" }, { label: "prefill" }, { label: "batched decode" }, { label: "stream out", accent: "green" }],
      decisionFunction: { text: "admit while KV blocks available and latency SLO holds", mechanism: "Memory, not compute, usually decides how many sequences run concurrently." },
      assumptions: [{ name: "Unknown output lengths", why: "Schedulers can't plan exactly.", check: "Pre-emption and swapping handle overruns." }],
      regularization: [{ name: "Chunked prefill", formula: "split long prompts across iterations", note: "Avoid stalling decode for everyone." }, { name: "Disaggregation", formula: "prefill GPUs ↔ decode GPUs", note: "Transfer KV between pools." }, { name: "Priority / fairness", formula: "SLO-aware scheduling", note: "Protect interactive traffic." }],
      hyperparameters: [{ name: "max concurrent sequences", range: "16 - 1024", increasing: "Throughput ↑, per-user speed ↓.", strategy: "Set by KV memory and TPOT target." }, { name: "block size", range: "8 - 64 tokens", increasing: "Less metadata, more waste.", strategy: "16 is vLLM's default." }],
      metrics: ["TTFT (p50/p95)", "TPOT / inter-token latency", "Throughput (tok/s/GPU)", "Cost per million tokens"],
      typicalUses: ["Production inference"],
      diagnostics: ["High TTFT under load → prefill contention; chunked prefill or more prefill capacity.", "OOM / preemptions → too many sequences for KV memory; quantise KV, lower max seqs."],
      advantages: ["Order-of-magnitude throughput gains", "Lower cost per token", "Better latency under load"],
      limitations: [{ name: "Latency/throughput trade-off", note: "", fix: "SLO-aware batching." }, { name: "Complex systems", note: "many knobs", fix: "mature engines (vLLM, SGLang, TensorRT-LLM)." }],
      pitfalls: [{ problem: "Benchmarking with one request at a time", solution: "Measure at realistic concurrency." }],
      workedExample: {
        setup: "One H100 at $3/h serving 3,000 tok/s aggregate.",
        steps: ["Tokens per hour: 3,000 × 3,600 = 10.8M.", "Cost per million tokens: $3 / 10.8 ≈ $0.28.", "Doubling throughput via batching or quantisation halves it.", "Prompt (input) tokens are cheaper: prefill processes many tokens per pass."],
        result: "≈ $0.28 per million output tokens",
      },
      quickRef: [{ name: "Cost", formula: "$/h ÷ (3600·tok/s) × 1e6" }, { name: "Latency", formula: "TTFT + TPOT·n" }],
      code: `# vLLM offline batch inference (continuous batching + PagedAttention under the hood)
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-8B", gpu_memory_utilization=0.9, enable_prefix_caching=True)
outs = llm.generate(prompts, SamplingParams(temperature=0.7, max_tokens=256))`,
      whyChain: [
        { q: "Why does batching help decoding so much?", a: "Weight reads dominate each step; with B sequences, one read of the weights produces B tokens instead of one, until KV reads or compute catch up." },
        { q: "Why does KV memory decide capacity?", a: "Weights are a fixed cost; each active sequence adds KV proportional to its length, so free memory / KV per sequence bounds concurrency." },
      ],
    },
    mount,
  });
})();
