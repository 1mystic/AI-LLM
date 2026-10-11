(() => {
  const { ui, col, fmt, esc } = Lab;
  function setup(N, d, seed) {
    const Q = LLM.randMat(N, d, seed, 1), K = LLM.randMat(N, d, seed + 1, 1), V = LLM.randMat(N, d, seed + 2, 1);
    const S = Q.map((q) => K.map((k) => LLM.dot(q, k) / Math.sqrt(d)));
    const A = S.map((r) => LLM.softmax(r));
    const O = A.map((a) => V[0].map((_, c) => a.reduce((s, w, j) => s + w * V[j][c], 0)));
    return { Q, K, V, S, A, O };
  }
  function buildFrames(P) {
    const { N, d, B } = P;
    const X = setup(N, d, P.seed);
    const nb = Math.ceil(N / B);
    const frames = [];
    frames.push({ phase: "naive", major: true, title: `Standard attention materialises the full ${N}×${N} score matrix`, text: "Compute S = QKᵀ, write it to GPU main memory (HBM), read it back for softmax, write P, read it again to multiply by V. The arithmetic is fine; the memory traffic of O(N²) reads and writes is what makes it slow, and the N² matrix is what runs out of memory.", tex: "S=QK^\\top\\to\\text{HBM},\\ P=\\operatorname{softmax}(S)\\to\\text{HBM},\\ O=PV", st: { v: "naive" } });
    frames.push({ phase: "idea", major: true, title: "FlashAttention: tile Q, K, V so each block fits in fast on-chip SRAM", text: `Split Q into ${nb} row blocks and K, V into ${nb} column blocks of ${B}. For each Q block, stream through the K/V blocks, compute that tile of scores in SRAM, and immediately fold it into the output. The N×N matrix never exists in HBM.`, tex: "\\text{for each }Q_i:\\ \\text{for each }(K_j,V_j):\\ \\text{update }O_i", st: { v: "tiles", i: -1, j: -1 } });
    const row = Math.min(P.row, N - 1);
    const bi = Math.floor(row / B);
    for (let i = 0; i < nb; i++) {
      let m = -Infinity, l = 0, o = new Array(d).fill(0);
      for (let j = 0; j < nb; j++) {
        // online softmax for the tracked row (only when it's in block i)
        let detail = null;
        if (i === bi) {
          const s = X.S[row].slice(j * B, (j + 1) * B);
          const mNew = Math.max(m, ...s);
          const scaleOld = Math.exp(m - mNew);
          const ps = s.map((v) => Math.exp(v - mNew));
          const lNew = scaleOld * l + ps.reduce((a, b) => a + b, 0);
          const oNew = o.map((x, c) => scaleOld * x + ps.reduce((acc, p, t) => acc + p * X.V[j * B + t][c], 0));
          detail = { j, s, mOld: m, mNew, scaleOld, lOld: l, lNew, o: oNew.map((x) => x / lNew) };
          m = mNew; l = lNew; o = oNew;
        }
        if (i === bi || (i === 0 && j === 0) || j === nb - 1)
          frames.push({ phase: "tile", major: i === bi && j === 0, title: `Q block ${i + 1} × K/V block ${j + 1}: score tile in SRAM`, text: detail ? `Tracking query row ${row + 1}. New tile max ${fmt(Math.max(...detail.s), 2)}; running max ${isFinite(detail.mOld) ? fmt(detail.mOld, 2) : "−∞"} → ${fmt(detail.mNew, 2)}. Earlier partial sums are rescaled by e^{m_old − m_new} = ${fmt(detail.scaleOld, 3)} so everything stays consistent with the new max.` : `Load Q block ${i + 1} once, stream K/V blocks past it. Only ${B}×${B} scores exist at a time.`, tex: detail ? "m'=\\max(m,\\max_j s_j),\\quad \\ell'=e^{m-m'}\\ell+\\sum_j e^{s_j-m'},\\quad o'=e^{m-m'}o+\\sum_j e^{s_j-m'}v_j" : "S_{ij}=Q_iK_j^\\top\\ (\\text{in SRAM})", st: { v: "tiles", i, j, detail, row } });
      }
    }
    const last = frames.filter((f) => f.st.detail).pop();
    const maxErr = last ? Math.max(...X.O[row].map((v, c) => Math.abs(v - last.st.detail.o[c]))) : 0;
    frames.push({ phase: "check", major: true, title: `Exact: max difference from standard attention = ${maxErr.toExponential(1)}`, text: "Online softmax gives exactly the same result as computing the full row at once (up to floating-point rounding). FlashAttention is not an approximation; it is a re-ordering of the same arithmetic that is far kinder to the memory hierarchy. The backward pass recomputes tiles instead of storing P.", tex: "O_{\\text{flash}}=\\operatorname{softmax}(QK^\\top/\\sqrt d)\\,V", st: { v: "check", row, o: last ? last.st.detail.o : null } });
    return { frames, X };
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "flash", fps: 1.2, plane: false,
      stageHTML: `<div class="html-stage"><div class="g2" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr)"><div><div class="sub-cap" data-r="cap">score matrix S = QKᵀ</div><svg data-r="grid" viewBox="0 0 320 320" style="width:100%;max-width:340px;height:auto"></svg></div><div data-r="side"></div></div></div>`,
      legend: ui.legend([["var(--series-1)", "tile in SRAM now"], ["var(--series-3)", "done, folded into output"], ["var(--series-4)", "tracked query row"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "tiling", html: ui.range("N", "sequence length N", 8, 32, 4, 16) + ui.range("B", "block size", 2, 8, 2, 4) + ui.range("d", "head dim d", 2, 8, 1, 4) + ui.range("row", "tracked query row", 1, 32, 1, 6) + ui.range("seed", "seed", 1, 20, 1, 1) },
        { title: "memory model", html: ui.select("realN", "real sequence length", [[4096, "4k"], [32768, "32k"], [131072, "128k"]], 32768) + ui.select("sram", "SRAM per SM", [[100e3, "~100 KB (A100)"], [228e3, "~228 KB (H100)"]], 228e3) },
      ],
      phases: { naive: { label: "standard", color: 1 }, idea: { label: "tiling", color: 0 }, tile: { label: "online softmax", color: 0 }, check: { label: "exactness", color: 2 } },
      panels: [{ id: "io", title: "HBM traffic: standard vs FlashAttention", sub: "per head, FP16", html: `<div data-r="io"></div>` }],
      onFrame: render,
    });
    let R = null;
    const P = () => ({ N: lab.val("N"), B: lab.val("B"), d: lab.val("d"), row: lab.val("row") - 1, seed: lab.val("seed") });
    function rebuild(at = "start") { R = buildFrames(P()); lab.load(R.frames, { at, play: at === "start" }); io(); }
    function io() {
      const N = +lab.val("realN"), d = 128, M = +lab.val("sram") / 2;
      const naive = (4 * N * d + 2 * N * N * 2) * 2; // read QKV/write O + write/read S and P
      const flash = (N * N * d * d / M + 4 * N * d) * 2;
      lab.R("io").innerHTML = LLM.pbars([{ l: "standard", v: naive, text: LLM.fmtBytes(naive) }, { l: "flash", v: flash, text: LLM.fmtBytes(flash), on: true }], { w: 200 }) + `<div class="kv" style="margin-top:8px"><span>N×N score matrix (FP16)</span><b>${LLM.fmtBytes(N * N * 2)}</b><span>traffic reduction</span><b>${fmt(naive / flash, 1)}×</b></div><div class="note">Asymptotics from Dao et al. (2022): standard Θ(Nd + N²), Flash Θ(N²d²/M) for SRAM size M. Constants are illustrative.</div>`;
    }
    function render(f) {
      const p = P(), st = f.st, N = p.N, B = p.B, nb = Math.ceil(N / B);
      const svg = d3.select(lab.R("grid")); svg.selectAll("*").remove();
      const c = 300 / N, o = 14;
      const row = Math.min(p.row, N - 1);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const ti = Math.floor(i / B), tj = Math.floor(j / B);
        let fill = "var(--bg-inset)";
        if (st.v === "naive") fill = `rgba(${Lab.palRGB()[1].join(",")},${0.25 + 0.6 * R.X.A[i][j] * N / 4})`;
        else if (st.v === "tiles" && st.i >= 0) {
          if (ti === st.i && tj === st.j) fill = "color-mix(in srgb, var(--series-1) 75%, transparent)";
          else if (ti < st.i || (ti === st.i && tj < st.j)) fill = "color-mix(in srgb, var(--series-3) 35%, transparent)";
        } else if (st.v === "check") fill = "color-mix(in srgb, var(--series-3) 35%, transparent)";
        svg.append("rect").attr("x", o + j * c).attr("y", o + i * c).attr("width", c - 1).attr("height", c - 1).attr("fill", fill);
      }
      for (let t = 0; t <= nb; t++) { svg.append("line").attr("x1", o + t * B * c).attr("x2", o + t * B * c).attr("y1", o).attr("y2", o + N * c).attr("stroke", "var(--text-faint)").attr("stroke-width", 0.8); svg.append("line").attr("y1", o + t * B * c).attr("y2", o + t * B * c).attr("x1", o).attr("x2", o + N * c).attr("stroke", "var(--text-faint)").attr("stroke-width", 0.8); }
      if (st.v !== "naive") svg.append("rect").attr("x", o - 1).attr("y", o + row * c - 1).attr("width", N * c + 2).attr("height", c + 1).attr("fill", "none").attr("stroke", "var(--series-4)").attr("stroke-width", 2);
      svg.append("text").attr("x", o).attr("y", 10).attr("class", "lbl").style("font-size", "9px").text("keys (K/V blocks) →");
      lab.R("cap").textContent = st.v === "naive" ? `full softmax(QKᵀ) written to HBM: ${N}×${N}` : `score tiles (${B}×${B}); only one exists at a time`;
      const side = lab.R("side");
      if (st.detail) {
        const dt = st.detail;
        side.innerHTML = `<div class="sub-cap">online softmax state for row ${row + 1}</div><table class="mini-table"><tr><th></th><th>before</th><th>after block ${dt.j + 1}</th></tr><tr><td>running max m</td><td>${isFinite(dt.mOld) ? fmt(dt.mOld, 3) : "−∞"}</td><td><b>${fmt(dt.mNew, 3)}</b></td></tr><tr><td>rescale e^{m−m′}</td><td colspan="2">${fmt(dt.scaleOld, 4)}</td></tr><tr><td>running sum ℓ</td><td>${fmt(dt.lOld, 3)}</td><td><b>${fmt(dt.lNew, 3)}</b></td></tr></table><div class="sub-cap" style="margin-top:8px">tile scores s (this block)</div>${LLM.pbars(dt.s.map((v, t) => ({ l: "k" + (dt.j * B + t + 1), v: Math.exp(v - dt.mNew), text: fmt(v, 2) })), { max: 1, w: 120 })}<div class="sub-cap" style="margin-top:8px">partial output o / ℓ (first ${Math.min(4, p.d)} dims)</div><div class="mono" style="font-size:12px">[${dt.o.slice(0, 4).map((x) => fmt(x, 3)).join(", ")}]</div>`;
      } else if (st.v === "check") {
        side.innerHTML = `<div class="sub-cap">row ${row + 1}: FlashAttention vs standard</div><table class="mini-table"><tr><th>dim</th><th>flash</th><th>standard</th></tr>${R.X.O[row].slice(0, 6).map((v, c2) => `<tr><td>${c2 + 1}</td><td>${fmt(st.o[c2], 5)}</td><td>${fmt(v, 5)}</td></tr>`).join("")}</table>`;
      } else if (st.v === "naive") {
        side.innerHTML = `<div class="box bad"><h5>standard attention</h5><ol class="info-list" style="font-size:12px"><li>read Q, K → write S (N²)</li><li>read S → write P = softmax(S) (N²)</li><li>read P, V → write O</li><li>backward stores P too</li></ol></div><div class="box" style="margin-top:8px"><h5>GPU memory hierarchy</h5><div style="font-size:12px">SRAM: ~20–50 MB total, ~20+ TB/s<br>HBM: 80–192 GB, ~2–8 TB/s</div></div>`;
      } else side.innerHTML = `<div class="box good"><h5>FlashAttention</h5><ol class="info-list" style="font-size:12px"><li>load Q block into SRAM</li><li>loop over K/V blocks: tile scores, online softmax update</li><li>write the O block once</li><li>backward: recompute tiles from Q, K, V (cheaper than reading P)</li></ol></div>`;
      lab.readout(`<div class="kv"><span>blocks per side</span><b>${nb}</b><span>tiles visited</span><b>${nb * nb}</b><span>largest live score buffer</span><b>${B}×${B}</b><span>full matrix avoided</span><b>${N}×${N}</b></div>`);
    }
    lab.watch(["N", "B", "d", "row", "seed"], () => rebuild("end"));
    lab.watch(["realN", "sram"], io);
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("flash-attention", {
    traits: { stage: "training", year: "2022", level: 3, math: 3, prod: 3, trend: false },
    tex: [
      { name: "Online softmax update", tex: "m'=\\max(m,\\tilde m),\\ \\ell'=e^{m-m'}\\ell+e^{\\tilde m-m'}\\tilde\\ell" },
      { name: "Output rescaling", tex: "O'=\\frac{e^{m-m'}\\ell\\,O+e^{\\tilde m-m'}\\tilde P\\,V_j}{\\ell'}" },
      { name: "HBM accesses", tex: "\\text{standard: }\\Theta(Nd+N^2),\\quad\\text{Flash: }\\Theta\\big(N^2d^2/M\\big)" },
    ],
    complexity: { train: "O(N^2d)\\text{ FLOPs (same)}", predict: "O(N^2d)", memory: "O(N)\\text{ extra (no }N^2\\text{ matrix)}", note: "Same FLOPs as standard attention, far fewer memory reads/writes, and linear rather than quadratic extra memory, which is what made 32k–1M training contexts feasible." },
    history: [
      { year: "2018", text: "<b>Milakov & Gimelshein</b>: online normaliser calculation for softmax." },
      { year: "2021", text: "<b>Rabe & Staats</b>: self-attention does not need O(n²) memory." },
      { year: "2022", text: "<b>Dao et al.</b>: FlashAttention, IO-aware exact attention." },
      { year: "2023", text: "<b>Dao</b>: FlashAttention-2 (better parallelism, ~2× faster); Flash-Decoding for long-context inference." },
      { year: "2024", text: "<b>Shah et al.</b>: FlashAttention-3 for Hopper (asynchrony, FP8)." },
      { year: "2025-26", text: "FlashAttention-4 targets Blackwell GPUs; attention kernels for MLA and sparse patterns (FlashMLA, FlexAttention) follow the same tiling idea." },
    ],
    libraries: [["PyTorch", "F.scaled_dot_product_attention(q, k, v, is_causal=True)", "dispatches to a flash kernel automatically"], ["flash-attn", "flash_attn_func(q, k, v, causal=True)"], ["Hugging Face", "from_pretrained(..., attn_implementation='flash_attention_2')"]],
    related: [{ id: "multi-head-attention", why: "the computation being accelerated" }, { id: "efficient-attention", why: "approximate alternatives" }, { id: "softmax-ce", why: "the log-sum-exp trick" }, { id: "distributed-training", why: "other memory savings" }],
  });

  MLApp.register({
    id: "flash-attention",
    name: "FlashAttention (Tiling & Online Softmax)",
    category: "Attention & Long Context",
    tagline: "same maths, far less memory traffic",
    description: "Watch attention computed tile by tile the way FlashAttention does it: Q blocks stream past K/V blocks in fast on-chip memory, a running max and running sum keep the softmax exact, and the N×N score matrix never touches GPU main memory. A final check confirms the result matches standard attention.",
    info: {
      type: "Systems / kernel optimisation - an IO-aware, exact implementation of attention.",
      scenario: "Default attention kernel in training and inference for virtually every modern LLM (via PyTorch SDPA, flash-attn, vLLM, SGLang).",
      inputs: "Q, K, V matrices for one head (and a causal flag).",
      output: "Exactly softmax(QKᵀ/√d)V, without materialising the score matrix.",
      intuition: {
        definition: "GPUs compute much faster than they move data from main memory. Standard attention writes and re-reads an N×N matrix several times. FlashAttention splits the work into blocks small enough to stay in on-chip SRAM and uses an 'online' softmax that can be updated block by block, so each input is read once and each output written once.",
        steps: ["Partition Q into row blocks, K and V into column blocks.", "For a Q block: initialise max m = −∞, sum ℓ = 0, output O = 0.", "For each K/V block: compute the score tile, update m, rescale ℓ and O, add the tile's contribution.", "Divide O by ℓ and write it out.", "Backward: recompute score tiles rather than storing them."],
        applications: ["LLM pre-training at long context", "Inference prefill", "Flash-Decoding for long-context generation", "Any transformer in PyTorch 2.x"],
      },
      math: [
        { title: "Softmax needs the max", formula: "softmax(s)_j = e^{s_j − m} / Σ e^{s_k − m}", note: "But m depends on the whole row…" },
        { title: "Online update", formula: "m′ = max(m, m̃);  ℓ′ = e^{m−m′}ℓ + Σ e^{s−m′}", note: "…so keep a running max and rescale old partial sums when it changes." },
        { title: "Output update", formula: "o′ = e^{m−m′}o + Σ e^{s_j−m′} v_j", note: "Normalise by ℓ only at the end." },
        { title: "IO complexity", formula: "Θ(N²d²/M) vs Θ(Nd + N²)", note: "M = SRAM size; for typical d and M this is many times fewer bytes moved." },
      ],
      pipeline: [{ label: "load Q_i" }, { label: "stream K_j, V_j" }, { label: "tile scores" }, { label: "online softmax" }, { label: "write O_i", accent: "green" }],
      decisionFunction: { text: "O = softmax(QKᵀ/√d)V computed block-wise", mechanism: "Associativity of the rescaled sums makes the block-wise result identical to the full computation." },
      assumptions: [{ name: "Blocks fit in SRAM", why: "Block sizes are tuned per GPU and head dim.", check: "Kernels support specific head dims (e.g. ≤ 256)." }],
      regularization: [{ name: "FlashAttention-2", formula: "parallelise over sequence, fewer non-matmul ops", note: "~2× over v1." }, { name: "FlashAttention-3", formula: "warp specialisation, FP8", note: "Hopper GPUs." }, { name: "Flash-Decoding", formula: "split K/V across blocks for a single query", note: "Speeds long-context decoding." }],
      hyperparameters: [{ name: "block sizes", range: "64 - 128", increasing: "Better reuse until SRAM overflows.", strategy: "Chosen by the kernel per GPU." }],
      metrics: ["Wall-clock speed-up", "Peak memory", "Max trainable context length"],
      typicalUses: ["All transformer training and inference"],
      diagnostics: ["Unsupported head dim or dtype silently falls back to slow math kernels; check which backend SDPA chose."],
      advantages: ["Exact", "2–4× faster attention, linear extra memory", "Enables much longer contexts"],
      limitations: [{ name: "Still O(N²) FLOPs", note: "only memory traffic is reduced", fix: "sparse/linear attention for very long N." }, { name: "Hardware-specific kernels", note: "new GPUs need new versions", fix: "use library dispatch (SDPA)." }],
      pitfalls: [{ problem: "Requesting attention weights (output_attentions=True)", solution: "Forces materialising the matrix and disables flash kernels." }],
      workedExample: {
        setup: "One row, two blocks: scores (1, 2) then (3, 0).",
        steps: ["Block 1: m = 2, ℓ = e^{−1} + e^0 = 1.368.", "Block 2: tile max 3 → m′ = 3; rescale ℓ by e^{2−3} = 0.368 → 0.503.", "Add block 2: e^0 + e^{−3} = 1.050 → ℓ′ = 1.553.", "Direct: e^{1−3} + e^{2−3} + e^{0} + e^{−3} = 0.135 + 0.368 + 1 + 0.050 = 1.553 ✓."],
        result: "Online sum 1.553 = direct sum 1.553",
      },
      quickRef: [{ name: "m′", formula: "max(m, tile max)" }, { name: "ℓ′", formula: "e^{m−m′}ℓ + Σe^{s−m′}" }, { name: "Extra memory", formula: "O(N)" }],
      code: `import torch.nn.functional as F
# PyTorch picks FlashAttention when dtype/head-dim/hardware allow
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)`,
      whyChain: [
        { q: "If FLOPs are unchanged, why is it faster?", a: "Attention is memory-bound: most time goes to moving the N×N matrix between HBM and the compute units. Removing those transfers removes the bottleneck." },
        { q: "Why recompute in the backward pass?", a: "Storing P costs N² memory and N² reads. Recomputing tiles from Q and K (already needed) is cheaper on modern GPUs than reading P from HBM." },
      ],
    },
    mount,
  });
})();
