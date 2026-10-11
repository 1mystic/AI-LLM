(() => {
  const { ui, col, fmt, esc } = Lab;
  const S = 224; // image side in pixels
  // Procedural 224×224 test images, so the lab ships no binary assets.
  const SCENES = {
    house: {
      name: "house in a field",
      pix(x, y) {
        let c = [110 + 90 * y, 170 + 60 * y, 235];
        if ((x - 0.8) ** 2 + (y - 0.18) ** 2 < 0.008) c = [252, 211, 77];
        if (y > 0.72) c = [74 + 30 * Math.sin(x * 40), 150, 70];
        if (x > 0.25 && x < 0.62 && y > 0.45 && y < 0.8) c = [196, 120, 82];
        if (y > 0.25 && y <= 0.45 && Math.abs(x - 0.435) < (y - 0.25) * 1.05) c = [150, 45, 45];
        if (x > 0.39 && x < 0.47 && y > 0.62 && y < 0.8) c = [80, 50, 30];
        if (x > 0.29 && x < 0.36 && y > 0.52 && y < 0.6) c = [200, 230, 255];
        if (x > 0.52 && x < 0.59 && y > 0.52 && y < 0.6) c = [200, 230, 255];
        return c;
      },
    },
    digit: {
      name: "handwritten-style 7",
      pix(x, y) {
        const bar = y > 0.18 && y < 0.3 && x > 0.22 && x < 0.8;
        const t = (y - 0.3) / 0.55, cx = 0.78 - t * 0.33;
        const stroke = y >= 0.24 && y < 0.86 && Math.abs(x - cx) < 0.065;
        const v = bar || stroke ? 20 : 245;
        return [v, v, v];
      },
    },
    cat: {
      name: "cartoon cat face",
      pix(x, y) {
        let c = [235, 228, 210];
        const head = (x - 0.5) ** 2 / 0.09 + (y - 0.58) ** 2 / 0.075 < 1;
        const earL = y > 0.18 && y < 0.42 && Math.abs(x - 0.3) < (y - 0.18) * 0.55;
        const earR = y > 0.18 && y < 0.42 && Math.abs(x - 0.7) < (y - 0.18) * 0.55;
        if (head || earL || earR) c = [232, 140, 60];
        if ((x - 0.4) ** 2 + (y - 0.52) ** 2 < 0.0016 || (x - 0.6) ** 2 + (y - 0.52) ** 2 < 0.0016) c = [30, 60, 30];
        if (Math.abs(x - 0.5) < 0.025 && Math.abs(y - 0.62) < 0.018) c = [200, 80, 100];
        if (head && Math.abs(y - 0.66 - (x - 0.5) * 0.25 * Math.sign(x - 0.5)) < 0.005 && Math.abs(x - 0.5) > 0.08 && Math.abs(x - 0.5) < 0.3) c = [60, 40, 30];
        return c;
      },
    },
  };
  const imgCache = {};
  function image(scene) {
    if (imgCache[scene]) return imgCache[scene];
    const d = new Uint8ClampedArray(S * S * 4);
    for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) { const c = SCENES[scene].pix(i / S, j / S); const o = (j * S + i) * 4; d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255; }
    return (imgCache[scene] = d);
  }
  // Per-patch statistics → a toy saliency used as an illustrative [CLS] attention map.
  function patchStats(scene, P) {
    const d = image(scene), g = S / P, out = [];
    let gm = [0, 0, 0];
    for (let k = 0; k < S * S; k++) for (let c = 0; c < 3; c++) gm[c] += d[k * 4 + c] / (S * S);
    for (let r = 0; r < g; r++) for (let c = 0; c < g; c++) {
      let m = [0, 0, 0], l2 = 0, l1 = 0;
      for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) { const o = ((r * P + y) * S + c * P + x) * 4; const L = 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2]; l1 += L; l2 += L * L; for (let q = 0; q < 3; q++) m[q] += d[o + q] / (P * P); }
      const n = P * P, sd = Math.sqrt(Math.max(0, l2 / n - (l1 / n) ** 2));
      const dist = Math.hypot(m[0] - gm[0], m[1] - gm[1], m[2] - gm[2]);
      out.push({ r, c, sal: sd / 40 + dist / 120, mean: m });
    }
    const z = LLM.softmax(out.map((p) => p.sal), 0.5);
    out.forEach((p, i) => (p.att = z[i]));
    return out;
  }
  // 2-D sine-cosine position embedding (as in MAE); learned ViT embeddings develop similar row/column structure.
  function posEmb(r, c, g, d = 64) {
    const v = [];
    for (let k = 0; k < d / 4; k++) { const w = 1 / Math.pow(100, (4 * k) / d); v.push(Math.sin(r * w * 8 / g * 3), Math.cos(r * w * 8 / g * 3), Math.sin(c * w * 8 / g * 3), Math.cos(c * w * 8 / g * 3)); }
    return v;
  }

  function buildFrames(P) {
    const g = S / P.p, N = g * g, dim = P.p * P.p * 3;
    const frames = [];
    frames.push({ phase: "pixels", major: true, title: `An image is a ${S}×${S}×3 grid of numbers`, text: `${(S * S * 3).toLocaleString()} values. Treating every pixel as a token would give ${(S * S).toLocaleString()} tokens and ${LLM.fmtNum((S * S) ** 2)} attention scores per head per layer, far too many. ViT's trick: group pixels into patches.`, tex: "x\\in\\mathbb R^{H\\times W\\times C}", st: { show: "img" } });
    frames.push({ phase: "patch", major: true, title: `Cut it into ${g}×${g} = ${N} patches of ${P.p}×${P.p} pixels`, text: `“An image is worth 16×16 words.” Each patch becomes one token. Smaller patches mean more tokens: finer detail, quadratically more attention compute.`, tex: `N=\\frac{HW}{P^2}=\\frac{${S}\\cdot${S}}{${P.p}^2}=${N}`, st: { show: "grid" } });
    frames.push({ phase: "patch", title: `Flatten each patch into a ${dim}-number vector (raster order)`, text: "Patches are read left-to-right, top-to-bottom like words in a sentence. The transformer has no idea they came from a 2-D grid; position embeddings will have to tell it.", tex: `x_p^{(i)}\\in\\mathbb R^{P^2C}=\\mathbb R^{${dim}}`, st: { show: "flat" } });
    frames.push({ phase: "embed", major: true, title: `Linear projection: ${dim} → d = ${P.d}`, text: `One shared matrix E maps every flattened patch to the model width. This is exactly a convolution with kernel size = stride = ${P.p}, which is how it is implemented (Conv2d).`, tex: `z_i=x_p^{(i)}E,\\quad E\\in\\mathbb R^{${dim}\\times ${P.d}}`, st: { show: "proj" } });
    frames.push({ phase: "embed", title: "Prepend a learnable [CLS] token and add position embeddings", text: "The [CLS] token gathers a whole-image summary through attention. Position embeddings are added element-wise. The heat map shows how similar one patch's position embedding is to every other's: nearby rows and columns look alike, so the model can recover 2-D layout.", tex: "z_0=[x_{\\text{cls}};\\,x_p^{(1)}E;\\dots;x_p^{(N)}E]+E_{\\text{pos}}", st: { show: "pos" } });
    frames.push({ phase: "encode", major: true, title: `A standard transformer encoder over ${N + 1} tokens`, text: `The same pre-norm block as text models: multi-head self-attention, then an MLP, with residuals. Every patch can attend to every other patch from layer 1, so ViT has a global receptive field (a CNN has to stack many layers to get one). Attention matrix: ${(N + 1).toLocaleString()}² = ${LLM.fmtNum((N + 1) ** 2)} scores per head.`, tex: "z'_\\ell=\\text{MSA}(\\text{LN}(z_{\\ell-1}))+z_{\\ell-1},\\ z_\\ell=\\text{MLP}(\\text{LN}(z'_\\ell))+z'_\\ell", st: { show: "enc" } });
    frames.push({ phase: "encode", title: "Where does [CLS] look? (illustrative attention map)", text: "Trained ViTs put [CLS] attention on the object rather than the background. Here the map is computed from each patch's contrast and colour distinctiveness, a stand-in for learned attention that shows the idea, not real weights.", tex: "\\alpha_i=\\operatorname{softmax}_i\\big(q_{\\text{cls}}^\\top k_i/\\sqrt{d_h}\\big)", st: { show: "att" } });
    frames.push({ phase: "head", major: true, title: "Use the output: classify, embed, or hand tokens to an LLM", text: "Image classification reads the final [CLS] (or mean-pooled patches) through a linear head. CLIP uses the same vector as an image embedding. Vision-language models keep all patch outputs and project them into the LLM's token space (see the VLM lab).", tex: "\\hat y=\\operatorname{softmax}(W_{\\text{head}}\\,\\text{LN}(z_L^{0}))", st: { show: "head" } });
    frames.push({ phase: "cost", major: true, title: "Resolution is expensive: tokens grow with area, attention with area²", text: `Doubling the side length quadruples the tokens and multiplies attention cost by 16. This is why VLMs merge neighbouring patch tokens, tile big images, or cap resolution.`, tex: "\\text{attn cost}\\propto N^2 d=\\Big(\\tfrac{HW}{P^2}\\Big)^2 d", st: { show: "cost" } });
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "vit", fps: 0.6, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      tools: ui.btn("replay", "replay", true),
      side: [{ title: "input", html: ui.select("scene", "image", Object.entries(SCENES).map(([k, v]) => [k, v.name]), "house") + ui.select("p", "patch size P", [[14, "14 px (ViT-L/14, CLIP, SigLIP)"], [16, "16 px (ViT-B/16)"], [28, "28 px"], [32, "32 px (ViT-B/32)"]], 16) + ui.select("d", "model width d", [[768, "768 (Base)"], [1024, "1024 (Large)"], [1280, "1280 (Huge)"]], 768) }],
      phases: { pixels: { label: "pixels", color: 6 }, patch: { label: "patchify", color: 4 }, embed: { label: "embed", color: 0 }, encode: { label: "encoder", color: 2 }, head: { label: "output", color: 3 }, cost: { label: "cost", color: 1 } },
      panels: [{ id: "cost", title: "tokens & attention cost by resolution", sub: "for the chosen patch size", html: `<div data-r="cost"></div>`, wide: true }],
      onFrame: render,
    });
    const P = () => ({ scene: lab.val("scene"), p: +lab.val("p"), d: +lab.val("d") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); costPanel(); }
    function costPanel() {
      const p = P().p;
      const res = [224, 336, 448, 672, 896];
      const rows = res.map((r) => { const n = (Math.floor(r / p)) ** 2; return { r, n, a: (n + 1) ** 2 }; });
      const mx = Math.log10(rows[rows.length - 1].a);
      lab.R("cost").innerHTML = `<div class="g2"><div><div class="sub-cap">patch tokens (N)</div>${LLM.pbars(rows.map((x) => ({ l: x.r + " px", v: x.n, text: x.n.toLocaleString(), on: x.r === S })), { max: rows[rows.length - 1].n, pct: false, w: 150 })}</div><div><div class="sub-cap">attention scores per head per layer (log)</div>${LLM.pbars(rows.map((x) => ({ l: x.r + " px", v: Math.log10(x.a), text: LLM.fmtNum(x.a), color: col(1), on: x.r === S })), { max: mx, pct: false, w: 150 })}</div></div>`;
    }
    function canvas(w, h, css = "") { return `<canvas width="${w}" height="${h}" style="image-rendering:pixelated;${css}"></canvas>`; }
    function drawImg(cv, scene) { const ctx = cv.getContext("2d"); ctx.putImageData(new ImageData(image(scene), S, S), 0, 0); return ctx; }
    function render(f) {
      const p = P(), st = f.st, el = lab.R("st"), g = S / p.p, N = g * g;
      const stats = patchStats(p.scene, p.p);
      const box = 250;
      if (["img", "grid", "att"].includes(st.show)) {
        el.innerHTML = `<div style="display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap"><div style="position:relative;width:${box}px;height:${box}px">${canvas(S, S, `width:${box}px;height:${box}px;border-radius:4px`)}<svg data-o viewBox="0 0 ${S} ${S}" style="position:absolute;inset:0;width:${box}px;height:${box}px;background:transparent;border:0"></svg></div><div class="box" style="max-width:300px" data-r="side"></div></div>`;
        drawImg(el.querySelector("canvas"), p.scene);
        const svg = d3.select(el.querySelector("[data-o]"));
        if (st.show !== "img") {
          if (st.show === "att") {
            const mx = Math.max(...stats.map((s) => s.att));
            for (const s of stats) svg.append("rect").attr("x", s.c * p.p).attr("y", s.r * p.p).attr("width", p.p).attr("height", p.p).attr("fill", "#000").attr("opacity", 0.7 * (1 - Math.sqrt(s.att / mx)));
          }
          for (let i = 1; i < g; i++) { svg.append("line").attr("x1", i * p.p).attr("x2", i * p.p).attr("y1", 0).attr("y2", S).attr("stroke", "#fff").attr("stroke-opacity", 0.75).attr("stroke-width", 0.6); svg.append("line").attr("y1", i * p.p).attr("y2", i * p.p).attr("x1", 0).attr("x2", S).attr("stroke", "#fff").attr("stroke-opacity", 0.75).attr("stroke-width", 0.6); }
          if (g <= 16 && st.show === "grid") stats.forEach((s, i) => svg.append("text").attr("x", s.c * p.p + 2).attr("y", s.r * p.p + 7).attr("font-size", 6).attr("fill", "#fff").attr("font-family", "var(--mono)").text(i + 1));
        }
        const top = [...stats].sort((a, b) => b.att - a.att).slice(0, 5);
        el.querySelector("[data-r=side]").innerHTML = st.show === "img" ? `<h5>raw input</h5><div class="kv"><span>height × width</span><b>${S} × ${S}</b><span>channels</span><b>3 (RGB)</b><span>numbers</span><b>${(S * S * 3).toLocaleString()}</b><span>pixels as tokens</span><b>${(S * S).toLocaleString()}</b></div>` : st.show === "grid" ? `<h5>patch grid</h5><div class="kv"><span>patch size</span><b>${p.p} × ${p.p}</b><span>grid</span><b>${g} × ${g}</b><span>tokens N</span><b>${N}</b><span>values per patch</span><b>${p.p * p.p * 3}</b></div>` : `<h5>top-attended patches (illustrative)</h5>${LLM.pbars(top.map((s) => ({ l: `#${s.r * g + s.c + 1} r${s.r + 1}c${s.c + 1}`, v: s.att, text: (s.att * 100).toFixed(1) + "%" })), { max: top[0].att, w: 90 })}<div class="note">uniform attention would be ${(100 / N).toFixed(2)}% per patch</div>`;
      } else if (st.show === "flat" || st.show === "proj") {
        const show = Math.min(N, 24);
        el.innerHTML = `<div class="sub-cap">first ${show} of ${N} patches in raster order${st.show === "proj" ? " → each projected by the same matrix E" : ""}</div><div style="display:flex;gap:4px;flex-wrap:wrap" data-r="strip"></div>
          <div style="display:flex;align-items:center;gap:12px;margin-top:14px;flex-wrap:wrap"><div class="box"><h5>patch vector</h5><span class="mono">${p.p}·${p.p}·3 = ${p.p * p.p * 3}</span></div><span class="dimtxt">→</span>${st.show === "proj" ? `<div class="box on"><h5>E (shared)</h5><span class="mono">${p.p * p.p * 3} × ${p.d}</span><div class="dimtxt" style="font-size:11px">${LLM.fmtNum(p.p * p.p * 3 * p.d)} params · = Conv2d(3, ${p.d}, k=${p.p}, s=${p.p})</div></div><span class="dimtxt">→</span><div class="box"><h5>patch token</h5><span class="mono">d = ${p.d}</span></div>` : `<div class="dimtxt">raw pixels; next: project to the model width</div>`}</div>`;
        const strip = el.querySelector("[data-r=strip]");
        const src = document.createElement("canvas"); src.width = S; src.height = S; drawImg(src, p.scene);
        for (let i = 0; i < show; i++) {
          const r = Math.floor(i / g), c = i % g;
          const wrap = document.createElement("div"); wrap.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:2px;font:10px var(--mono);color:var(--text-faint)";
          const cv = document.createElement("canvas"); cv.width = p.p; cv.height = p.p; cv.style.cssText = `width:34px;height:34px;image-rendering:pixelated;border-radius:3px;border:1px solid ${st.show === "proj" ? col(0) : "var(--border-soft)"}`;
          cv.getContext("2d").drawImage(src, c * p.p, r * p.p, p.p, p.p, 0, 0, p.p, p.p);
          wrap.appendChild(cv); wrap.appendChild(document.createTextNode(String(i + 1))); strip.appendChild(wrap);
        }
      } else if (st.show === "pos") {
        const sel = { r: Math.floor(g / 3), c: Math.floor((2 * g) / 3) };
        const ref = posEmb(sel.r, sel.c, g);
        const M = Array.from({ length: g }, (_, r) => Array.from({ length: g }, (_, c) => LLM.cos(ref, posEmb(r, c, g))));
        el.innerHTML = `<div class="tk-strip" style="margin-bottom:10px">${[`<span class="tk tk-c3 special">[CLS]</span>`].concat(Array.from({ length: Math.min(N, 14) }, (_, i) => `<span class="tk tk-c0">p${i + 1}<sub>+pos${i + 1}</sub></span>`)).join("")}<span class="tk ghost">… ${N} patch tokens</span></div><div class="g2"><div><div class="sub-cap">cosine similarity of position embedding (row ${sel.r + 1}, col ${sel.c + 1}) to all others</div><div data-r="pm"></div></div><div class="box"><h5>why this matters</h5><div style="font-size:12px">Without position embeddings a ViT sees a <b>bag of patches</b>: shuffling them would not change its output. With them, “this patch is above that one” becomes learnable. At a new resolution the grid changes size, so position embeddings are interpolated (or RoPE-2D is used, as in many recent VLM encoders).</div></div></div>`;
        Lab.matrix(lab.R("pm"), { cell: Math.max(10, Math.min(22, Math.floor(260 / g))), labelW: 4, labelH: 4, showValues: false }).set(M, { rowL: [], colL: [], hl: { cells: [[sel.r, sel.c]] } });
      } else if (st.show === "enc") {
        el.innerHTML = `<div class="sub-cap">ViT encoder (${p.d === 768 ? "Base: 12 layers, 12 heads" : p.d === 1024 ? "Large: 24 layers, 16 heads" : "Huge: 32 layers, 16 heads"})</div>` + LLM.pipe([{ label: "[CLS] + patch tokens", sub: `${N + 1} × ${p.d}` }, { id: "msa", label: "LayerNorm → MSA", sub: "global attention" }, { label: "+ residual" }, { label: "LayerNorm → MLP", sub: `${p.d} → ${4 * p.d} → ${p.d}` }, { label: "+ residual", sub: "× L layers" }], { active: "msa" }) + `<div class="g3" style="margin-top:12px"><div class="box"><h5>tokens</h5><div class="big-num">${N + 1}</div></div><div class="box"><h5>attention scores / head</h5><div class="big-num">${LLM.fmtNum((N + 1) ** 2)}</div></div><div class="box"><h5>vs a text model</h5><div style="font-size:12px">Same block, no causal mask: every patch sees every patch.</div></div></div>`;
      } else if (st.show === "head") {
        el.innerHTML = `<div class="g3"><div class="box on"><h5>classification</h5><div style="font-size:12px">LN(z<sub>L</sub><sup>cls</sup>) → linear → softmax over classes (ImageNet: 1,000).</div></div><div class="box"><h5>embedding (CLIP / SigLIP)</h5><div style="font-size:12px">Project [CLS] or a pooled vector into a shared image-text space. See the CLIP lab.</div></div><div class="box"><h5>visual tokens for an LLM</h5><div style="font-size:12px">Keep all ${N} patch outputs, project to the LLM width, interleave with text. See the VLM lab.</div></div></div><div class="note" style="margin-top:10px">ViTs need lots of data: on ImageNet-1k alone they trail CNNs, but pre-trained on hundreds of millions of images (JFT-300M in the original paper) they overtake them.</div>`;
      } else if (st.show === "cost") {
        el.innerHTML = `<div class="sub-cap">tokens per image at patch size ${p.p}</div>` + LLM.pbars([224, 336, 448, 672, 896].map((r) => { const n = Math.floor(r / p.p) ** 2; return { l: `${r}×${r}`, v: n, text: `${n.toLocaleString()} tokens`, on: r === S }; }), { max: Math.floor(896 / p.p) ** 2, pct: false, w: 300 }) + `<div class="note" style="margin-top:8px">Mitigations: merge 2×2 neighbouring tokens after the encoder (4× fewer), tile large images into crops plus a thumbnail, or let the encoder run at native aspect ratio with a token budget.</div>`;
      }
      lab.readout(`<div class="kv"><span>patch size</span><b>${p.p} px</b><span>tokens (+CLS)</span><b>${N + 1}</b><span>patch-embed params</span><b>${LLM.fmtNum(p.p * p.p * 3 * p.d + p.d)}</b><span>attn scores / head</span><b>${LLM.fmtNum((N + 1) ** 2)}</b></div>`);
    }
    lab.watch(["scene", "p", "d"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("vit", {
    traits: { stage: "model", year: "2020", level: 1, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Patch count", tex: "N=\\frac{HW}{P^2}" },
      { name: "Patch embedding", tex: "z_0=[x_{\\text{cls}};\\,x_p^{1}E;\\dots;x_p^{N}E]+E_{\\text{pos}},\\ E\\in\\mathbb R^{(P^2C)\\times d}" },
      { name: "Encoder block", tex: "z'=\\text{MSA}(\\text{LN}(z))+z,\\quad z''=\\text{MLP}(\\text{LN}(z'))+z'" },
      { name: "Head", tex: "\\hat y=W\\,\\text{LN}(z_L^{0})" },
    ],
    complexity: { train: "O(L(N^2d+Nd^2))", predict: "O(L(N^2d+Nd^2))", memory: "O(N^2)\\ \\text{attention (O(N) with FlashAttention)}", note: "N = HW/P². Halving the patch size quadruples N and multiplies attention cost by 16." },
    history: [
      { year: "2017", text: "<b>Vaswani et al.</b>: the transformer (text)." },
      { year: "2020", text: "<b>Dosovitskiy et al.</b>: “An Image is Worth 16x16 Words”: ViT matches or beats CNNs when pre-trained at scale." },
      { year: "2021", text: "<b>DeiT</b> (data-efficient training with distillation), <b>Swin</b> (windowed hierarchical attention), <b>DINO</b> (self-supervised ViTs), <b>CLIP</b> uses ViT image encoders." },
      { year: "2021-22", text: "<b>MAE</b>: masked-autoencoder pre-training (mask 75% of patches)." },
      { year: "2023", text: "<b>SigLIP</b>, <b>DINOv2</b>, <b>NaViT</b> (native resolution via patch packing)." },
      { year: "2024-26", text: "ViT-family encoders (SigLIP 2, custom encoders with 2-D RoPE and dynamic resolution) are the default vision front-end of VLMs." },
    ],
    libraries: [["timm", "timm.create_model('vit_base_patch16_224', pretrained=True)"], ["transformers", "ViTModel.from_pretrained('google/vit-base-patch16-224')"], ["PyTorch", "nn.Conv2d(3, d, kernel_size=P, stride=P)  # patch embedding"]],
    related: [{ id: "transformer-block", why: "the same encoder block" }, { id: "clip", why: "ViT as an image-text embedder" }, { id: "vlm", why: "patch tokens fed to an LLM" }, { id: "positional-encoding", why: "1-D vs 2-D positions" }, { id: "flash-attention", why: "keeps high-res attention affordable" }],
  });

  MLApp.register({
    id: "vit",
    name: "Vision Transformer (ViT)",
    category: "Multimodal Models",
    tagline: "an image is worth 16×16 words",
    description: "Watch an image become a sequence: cut it into patches, flatten and project each one, add a [CLS] token and position embeddings, and run a standard transformer encoder. Change the patch size and see token counts and attention cost explode with resolution.",
    info: {
      type: "Neural architecture - transformer encoder applied to a sequence of image patches.",
      scenario: "Image classification and, more importantly today, the image encoder inside CLIP-style embedders and vision-language models.",
      inputs: "An H×W×3 image, patch size P.",
      output: "N + 1 contextual vectors (one per patch plus [CLS]).",
      intuition: {
        definition: "A ViT treats an image like a sentence. Square patches play the role of words: each is flattened and linearly projected to a vector, position embeddings say where it came from, and a plain transformer encoder lets every patch attend to every other.",
        steps: ["Split the image into P×P patches.", "Flatten and project each patch (a stride-P convolution).", "Prepend [CLS]; add position embeddings.", "Run L transformer encoder blocks.", "Read [CLS] (or pooled patches) for the task."],
        applications: ["Image classification", "Image encoders for CLIP / SigLIP", "Vision encoders in VLMs", "Detection and segmentation backbones (with adaptations)"],
      },
      math: [
        { title: "Token count", formula: "N = HW / P²", note: "224 px at P = 16 → 196 tokens." },
        { title: "Projection", formula: "E ∈ ℝ^{(P²·3) × d}", note: "768 × 768 for ViT-B/16." },
        { title: "Cost", formula: "O(N²d) attention + O(Nd²) MLP", note: "Attention dominates at high resolution." },
      ],
      pipeline: [{ label: "image" }, { label: "patchify" }, { label: "project + pos" }, { label: "encoder × L" }, { label: "[CLS] / tokens", accent: "green" }],
      assumptions: [{ name: "Lots of pre-training data", why: "ViT lacks CNN inductive biases (locality, translation equivariance).", check: "Small datasets → use a pre-trained ViT, strong augmentation or distillation." }],
      hyperparameters: [{ name: "patch size P", range: "14 - 32", increasing: "Fewer tokens, coarser detail, cheaper.", strategy: "14 or 16 for VLM encoders." }, { name: "resolution", range: "224 - 1000+", increasing: "Better detail (text, charts); quadratic cost.", strategy: "Fine-tune at higher res; interpolate position embeddings." }],
      metrics: ["Top-1 accuracy (classification)", "Zero-shot accuracy (as CLIP encoder)", "Throughput (images/s)"],
      typicalUses: ["Backbone for vision and multimodal models"],
      diagnostics: ["Poor accuracy on small data → pre-trained weights, DeiT-style distillation.", "OOM at high resolution → larger patches, token merging, FlashAttention."],
      advantages: ["Global receptive field from layer 1", "Scales very well with data and compute", "Same architecture and tooling as text transformers"],
      limitations: [{ name: "Data hungry", note: "weak inductive bias", fix: "large-scale or self-supervised pre-training" }, { name: "Quadratic in resolution", note: "", fix: "windowed attention (Swin), token merging, tiling" }],
      pitfalls: [{ problem: "Running at a new resolution without interpolating position embeddings", solution: "Interpolate the 2-D grid of position embeddings (or use RoPE-2D)." }],
      workedExample: {
        setup: "224×224 RGB image, ViT-B/16 (d = 768).",
        steps: ["N = (224/16)² = 14² = 196 patches.", "Each patch: 16 × 16 × 3 = 768 numbers.", "Projection E: 768 × 768 ≈ 590k parameters.", "Sequence length 197 with [CLS] → 197² ≈ 38.8k attention scores per head per layer."],
        result: "197 tokens of width 768",
      },
      quickRef: [{ name: "Tokens", formula: "HW/P²" }, { name: "Patch embed", formula: "Conv2d(k=P, s=P)" }, { name: "Output", formula: "[CLS] or mean-pool" }],
      code: `import torch, torch.nn as nn
class PatchEmbed(nn.Module):
    def __init__(self, P=16, d=768):
        super().__init__(); self.proj = nn.Conv2d(3, d, kernel_size=P, stride=P)
    def forward(self, x):                      # (B, 3, 224, 224)
        return self.proj(x).flatten(2).transpose(1, 2)   # (B, 196, 768)
cls = nn.Parameter(torch.zeros(1, 1, 768)); pos = nn.Parameter(torch.zeros(1, 197, 768))
z = torch.cat([cls.expand(B, -1, -1), PatchEmbed()(imgs)], 1) + pos
z = nn.TransformerEncoder(nn.TransformerEncoderLayer(768, 12, 3072, batch_first=True, norm_first=True), 12)(z)`,
      whyChain: [
        { q: "Why patches instead of pixels?", a: "Attention is quadratic in sequence length. 50k pixel tokens would need 2.5 billion scores per head per layer; 196 patches need 38k." },
        { q: "Why does ViT need more data than a CNN?", a: "Convolutions hard-code locality and weight sharing across positions. ViT must learn these from data, which pays off only at large scale, where its flexibility wins." },
      ],
    },
    mount,
  });
})();
