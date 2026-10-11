(() => {
  const { ui, col, fmt, esc } = Lab;
  const ACT = {
    tanh: { f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2, tex: "\\tanh(z)", dtex: "1-\\tanh^2(z)" },
    relu: { f: (z) => Math.max(0, z), d: (z) => (z > 0 ? 1 : 0), tex: "\\max(0,z)", dtex: "\\mathbb 1[z>0]" },
    sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), d: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); }, tex: "\\sigma(z)", dtex: "\\sigma(z)(1-\\sigma(z))" },
  };
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const DATA = {
    xor: () => [[-1, -1, 0], [-1, 1, 1], [1, -1, 1], [1, 1, 0]],
    and: () => [[-1, -1, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 1]],
    moons: (n) => Lab.generate("moons", { n, noise: 0.15, seed: 3 }).map((p) => [p.x / 7, p.y / 7, p.label]),
    circles: (n) => Lab.generate("circles", { n, noise: 0.1, seed: 5 }).map((p) => [p.x / 8, p.y / 8, p.label]),
  };

  function init(H, seed) {
    const R = LLM.rng(seed);
    return { W1: Array.from({ length: H }, () => [R.randn() * 0.9, R.randn() * 0.9]), b1: Array.from({ length: H }, () => R.randn() * 0.1), W2: Array.from({ length: H }, () => R.randn() * 0.9), b2: 0 };
  }
  const clone = (P) => ({ W1: P.W1.map((r) => r.slice()), b1: P.b1.slice(), W2: P.W2.slice(), b2: P.b2 });
  function forward(P, x, act) {
    const z1 = P.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + P.b1[j]);
    const h = z1.map(ACT[act].f);
    const z2 = h.reduce((s, v, j) => s + v * P.W2[j], P.b2);
    return { z1, h, z2, yh: sig(z2) };
  }
  function backward(P, x, y, fw, act) {
    const dz2 = fw.yh - y;
    const dW2 = fw.h.map((v) => dz2 * v), db2 = dz2;
    const dh = P.W2.map((w) => dz2 * w);
    const dz1 = dh.map((g, j) => g * ACT[act].d(fw.z1[j]));
    const dW1 = dz1.map((g) => [g * x[0], g * x[1]]), db1 = dz1.slice();
    return { dz2, dW2, db2, dh, dz1, dW1, db1 };
  }
  const bce = (yh, y) => -(y * Math.log(Math.max(yh, 1e-9)) + (1 - y) * Math.log(Math.max(1 - yh, 1e-9)));

  function buildFrames(data, cfg) {
    const { H, act, lr, epochs, seed } = cfg;
    let P = init(H, seed);
    const frames = [];
    const ex = data[1 % data.length];
    const x = [ex[0], ex[1]], y = ex[2];
    const fw = forward(P, x, act), bw = backward(P, x, y, fw, act);
    const L0 = bce(fw.yh, y);
    const snap = { P: clone(P), x, y, fw, bw };
    const W = (o) => ({ ...snap, ...o });
    const A = ACT[act];
    frames.push({ phase: "fwd", major: true, arch: ["in"], title: `Forward pass on one example: x = (${x[0]}, ${x[1]}), target y = ${y}`, text: "A multi-layer perceptron is a chain of simple functions. We push one training example through it, keeping every intermediate value, because the backward pass will need them all.", tex: "x=(x_1,x_2)", st: W({ show: "in" }) });
    frames.push({ phase: "fwd", arch: ["in", "lin1"], title: "Hidden pre-activations: weighted sum plus bias", text: `Each hidden unit computes a dot product of its weights with the input. Unit 1: ${fmt(P.W1[0][0], 2)}·${x[0]} + ${fmt(P.W1[0][1], 2)}·${x[1]} + ${fmt(P.b1[0], 2)} = <b>${fmt(fw.z1[0], 3)}</b>.`, tex: "z^{(1)}=W^{(1)}x+b^{(1)}", st: W({ show: "z1" }) });
    frames.push({ phase: "fwd", arch: ["lin1", "act"], title: `Non-linearity: h = ${act}(z)`, text: "Without a non-linearity, stacked linear layers collapse into one linear map and could never solve XOR. The activation bends the space.", tex: `h=${A.tex.replace("z", "z^{(1)}")}`, st: W({ show: "h" }) });
    frames.push({ phase: "fwd", arch: ["act", "lin2"], title: "Output logit: another weighted sum", text: `The output unit mixes the hidden activations: z₂ = ${fmt(fw.z2, 3)}.`, tex: "z^{(2)}=w^{(2)\\top}h+b^{(2)}", st: W({ show: "z2" }) });
    frames.push({ phase: "fwd", arch: ["lin2", "out"], title: `Sigmoid turns the logit into a probability: ŷ = ${fmt(fw.yh, 3)}`, text: "For one binary output the sigmoid plays the role softmax plays over a vocabulary: it maps any real number to (0, 1).", tex: "\\hat y=\\sigma(z^{(2)})=\\frac{1}{1+e^{-z^{(2)}}}", st: W({ show: "yh" }) });
    frames.push({ phase: "loss", major: true, arch: ["out", "loss"], title: `Loss: binary cross-entropy = ${fmt(L0, 3)}`, text: `The target is ${y}; the model said ${fmt(fw.yh, 3)}. Cross-entropy punishes confident wrong answers heavily (−log of the probability given to the truth).`, tex: "\\mathcal L=-\\big[y\\log\\hat y+(1-y)\\log(1-\\hat y)\\big]", st: W({ show: "loss" }) });
    frames.push({ phase: "bwd", major: true, arch: ["loss", "out", "lin2"], title: `Backward: ∂L/∂z₂ = ŷ − y = ${fmt(bw.dz2, 3)}`, text: "Sigmoid and cross-entropy combine into the cleanest gradient in deep learning: prediction minus target. The same identity holds for softmax + cross-entropy over a vocabulary.", tex: "\\frac{\\partial\\mathcal L}{\\partial z^{(2)}}=\\hat y-y", st: W({ show: "loss", g: "dz2" }) });
    frames.push({ phase: "bwd", arch: ["lin2"], title: "Gradients for the output weights", text: `Each output weight's gradient is the upstream gradient times the activation it multiplied: ∂L/∂w₂ⱼ = ${fmt(bw.dz2, 3)} · hⱼ.`, tex: "\\frac{\\partial\\mathcal L}{\\partial w^{(2)}_j}=\\frac{\\partial\\mathcal L}{\\partial z^{(2)}}\\,h_j", st: W({ show: "loss", g: "dW2" }) });
    frames.push({ phase: "bwd", arch: ["lin2", "act"], title: "Send the gradient back to the hidden units", text: "The chain rule routes the error to each hidden activation in proportion to the weight that connected it to the output.", tex: "\\frac{\\partial\\mathcal L}{\\partial h_j}=\\frac{\\partial\\mathcal L}{\\partial z^{(2)}}\\,w^{(2)}_j", st: W({ show: "loss", g: "dh" }) });
    frames.push({ phase: "bwd", arch: ["act", "lin1"], title: `Through the activation: multiply by ${act}′(z)`, text: act === "relu" ? "ReLU passes gradient where z > 0 and blocks it elsewhere: a unit that is off for every example gets no learning signal (a 'dead' unit)." : "Saturating activations (tanh, sigmoid) shrink the gradient where |z| is large. Stack many such layers and gradients vanish, which residual connections and normalisation later fix.", tex: `\\frac{\\partial\\mathcal L}{\\partial z^{(1)}_j}=\\frac{\\partial\\mathcal L}{\\partial h_j}\\cdot ${A.dtex.replace(/z/g, "z^{(1)}_j")}`, st: W({ show: "loss", g: "dz1" }) });
    frames.push({ phase: "bwd", arch: ["lin1", "in"], title: "Gradients for the first-layer weights", text: "Same rule as before: upstream gradient times the input that weight multiplied. Every parameter now knows which way to move.", tex: "\\frac{\\partial\\mathcal L}{\\partial W^{(1)}_{jk}}=\\frac{\\partial\\mathcal L}{\\partial z^{(1)}_j}\\,x_k", st: W({ show: "loss", g: "dW1" }) });
    frames.push({ phase: "update", major: true, arch: ["in", "lin1", "act", "lin2", "out"], title: `Gradient-descent step with learning rate η = ${lr}`, text: "Subtract a small multiple of each gradient. In practice we average gradients over a batch of examples first, which is what the training run below does.", tex: "\\theta\\leftarrow\\theta-\\eta\\,\\nabla_\\theta\\mathcal L", st: W({ show: "loss", g: "all" }) });
    // full-batch training
    const marks = new Set(Lab.checkpoints(epochs, 48));
    for (let e = 0; e <= epochs; e++) {
      let L = 0, acc = 0;
      const G = { W1: P.W1.map(() => [0, 0]), b1: P.b1.map(() => 0), W2: P.W2.map(() => 0), b2: 0 };
      for (const d of data) {
        const xx = [d[0], d[1]], f = forward(P, xx, act), b = backward(P, xx, d[2], f, act);
        L += bce(f.yh, d[2]); acc += (f.yh > 0.5) === (d[2] === 1) ? 1 : 0;
        for (let j = 0; j < H; j++) { G.W1[j][0] += b.dW1[j][0]; G.W1[j][1] += b.dW1[j][1]; G.b1[j] += b.db1[j]; G.W2[j] += b.dW2[j]; }
        G.b2 += b.db2;
      }
      L /= data.length; acc /= data.length;
      if (marks.has(e)) {
        const f2 = forward(P, x, act);
        frames.push({ phase: "train", major: e === 0, arch: ["in", "lin1", "act", "lin2", "out", "loss"], title: `Epoch ${e}: mean loss ${fmt(L, 3)}, accuracy ${(acc * 100).toFixed(0)}%`, text: e === 0 ? "Now repeat forward + backward for every example, average the gradients, and step. The panel shows the decision surface the network carves out." : acc === 1 ? "All examples are on the right side. The loss keeps falling as the network grows more confident." : "Watch the hidden units bend the boundary; the edges in the graph thicken as weights grow.", tex: "\\nabla_\\theta\\mathcal L=\\frac1N\\sum_{i=1}^N\\nabla_\\theta\\mathcal L_i", m: { loss: L, acc }, st: { P: clone(P), x, y, fw: f2, show: "loss", train: true } });
      }
      const n = data.length;
      for (let j = 0; j < H; j++) { P.W1[j][0] -= (lr * G.W1[j][0]) / n; P.W1[j][1] -= (lr * G.W1[j][1]) / n; P.b1[j] -= (lr * G.b1[j]) / n; P.W2[j] -= (lr * G.W2[j]) / n; }
      P.b2 -= (lr * G.b2) / n;
    }
    return frames;
  }

  function mount(root) {
    const lab = Lab.studio(root, {
      id: "mlp", fps: 3, plane: false,
      stageHTML: `<svg data-r="svg" class="lab-svg" viewBox="0 0 720 340" role="img" aria-label="computational graph of a small MLP"></svg>`,
      legend: ui.legend([["var(--text)", "forward value"], ["var(--series-2)", "gradient ∂L/∂·"], ["var(--series-1)", "positive weight"], ["var(--series-7)", "negative weight"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "network", html: ui.select("data", "task", [["xor", "XOR (4 points)"], ["and", "AND (4 points)"], ["moons", "two moons (40)"], ["circles", "circles (40)"]], "xor") + ui.range("H", "hidden units", 2, 5, 1, 3) + ui.select("act", "activation", [["tanh", "tanh"], ["relu", "ReLU"], ["sigmoid", "sigmoid"]], "tanh") },
        { title: "training", html: ui.range("lr", "learning rate η", 0.1, 3, 0.1, 1.2) + ui.range("ep", "epochs", 50, 800, 50, 400) + ui.range("seed", "init seed", 1, 20, 1, 4) },
      ],
      arch: {
        w: 380, h: 120,
        nodes: [
          { id: "in", label: "x", sub: "input", x: 34, y: 60, w: 50, kind: "data" },
          { id: "lin1", label: "W₁x+b₁", sub: "linear", x: 104, y: 60, kind: "op" },
          { id: "act", label: "act", sub: "non-linear", x: 180, y: 60, w: 58, kind: "op" },
          { id: "lin2", label: "w₂·h+b₂", sub: "linear", x: 252, y: 60, kind: "op" },
          { id: "out", label: "σ", sub: "ŷ", x: 314, y: 60, w: 40, kind: "out" },
          { id: "loss", label: "BCE", sub: "loss", x: 352, y: 104, w: 46, h: 26, kind: "loss" },
        ],
        edges: [{ from: "in", to: "lin1" }, { from: "lin1", to: "act" }, { from: "act", to: "lin2" }, { from: "lin2", to: "out" }, { from: "out", to: "loss" }],
      },
      phases: { fwd: { label: "forward", color: 0 }, loss: { label: "loss", color: 1 }, bwd: { label: "backward", color: 1 }, update: { label: "update", color: 2 }, train: { label: "training", color: 2 } },
      panels: [{ id: "bd", title: "decision surface", sub: "P(y = 1 | x) over the input plane", html: `<svg data-r="bd" class="lab-svg" style="max-height:260px"></svg>` }],
      charts: [{ id: "loss", title: "training curves", series: [{ key: "loss", label: "loss", color: col(1) }, { key: "acc", label: "accuracy", color: col(2) }] }],
      onFrame: render,
    });
    const bd = Lab.plane(lab.R("bd"), { w: 360, h: 260, xd: [-1.5, 1.5], yd: [-1.5, 1.5], pad: 22 });
    let data = [];
    const cfg = () => ({ H: lab.val("H"), act: lab.val("act"), lr: lab.val("lr"), epochs: lab.val("ep"), seed: lab.val("seed") });
    function rebuild(at = "start") {
      data = DATA[lab.val("data")](40);
      lab.load(buildFrames(data, cfg()), { at, play: at === "start" });
    }
    function render(f) {
      const st = f.st, P = st.P, H = P.W1.length, act = lab.val("act");
      const svg = d3.select(lab.R("svg")); svg.selectAll("*").remove();
      const X0 = 80, X1 = 320, X2 = 540, X3 = 660;
      const R = H >= 4 ? 21 : 26;
      const yIn = [120, 220], yH = Array.from({ length: H }, (_, j) => 170 + (j - (H - 1) / 2) * Math.min(76, 260 / H));
      const show = ["in", "z1", "h", "z2", "yh", "loss"].indexOf(st.show);
      const g = st.g, bw = st.bw;
      const gOn = (k) => g && (g === "all" || g === k || (k === "dz2" && g) || (k === "dW2" && ["dW2", "dh", "dz1", "dW1", "all"].includes(g)) || (k === "dh" && ["dh", "dz1", "dW1", "all"].includes(g)) || (k === "dz1" && ["dz1", "dW1", "all"].includes(g)) || (k === "dW1" && ["dW1", "all"].includes(g)));
      const wmax = Math.max(1e-6, ...P.W1.flat().map(Math.abs), ...P.W2.map(Math.abs));
      const edge = (x1, y1, x2, y2, w, lbl, grad, on, below) => {
        svg.append("line").attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2).attr("stroke", w >= 0 ? "var(--series-1)" : "var(--series-7)").attr("stroke-width", 0.6 + 4.2 * Math.abs(w) / wmax).attr("stroke-opacity", on ? 0.95 : 0.45);
        const t = 0.78, mx = x1 + (x2 - x1) * t, my = y1 + (y2 - y1) * t + (below ? 11 : -4);
        if (st.train) return;
        if (grad != null) svg.append("text").attr("x", mx).attr("y", my).attr("text-anchor", "middle").style("font-size", "9.5px").attr("fill", "var(--series-2)").text("∂" + lbl + "=" + fmt(grad, 3));
        else svg.append("text").attr("x", mx).attr("y", my).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9.5px").text(lbl + "=" + fmt(w, 2));
      };
      for (let j = 0; j < H; j++) for (let k = 0; k < 2; k++) edge(X0 + 26, yIn[k], X1 - R - 4, yH[j], P.W1[j][k], `w${j + 1}${k + 1}`, gOn("dW1") && bw ? bw.dW1[j][k] : null, show >= 1, k === 1);
      for (let j = 0; j < H; j++) edge(X1 + R + 4, yH[j], X2 - 30, 170, P.W2[j], `v${j + 1}`, gOn("dW2") && bw ? bw.dW2[j] : null, show >= 3, yH[j] > 170);
      svg.append("line").attr("x1", X2 + 30).attr("y1", 170).attr("x2", X3 - 28).attr("y2", 170).attr("stroke", "var(--text-faint)").attr("stroke-width", 1.4);
      const node = (x, y, top, val, sub, grad, on, r = 26, side = false) => {
        svg.append("circle").attr("cx", x).attr("cy", y).attr("r", r).attr("fill", "var(--bg-inset)").attr("stroke", on ? "var(--accent)" : "var(--border)").attr("stroke-width", on ? 2 : 1);
        if (side) {
          svg.append("text").attr("x", x + r + 6).attr("y", y - 4).attr("class", "lbl").text(top);
          if (sub) svg.append("text").attr("x", x + r + 6).attr("y", y + 8).attr("class", "lbl").style("font-size", "9.5px").text(sub);
          if (grad != null) svg.append("text").attr("x", x + r + 6).attr("y", y + 20).style("font-size", "10px").attr("fill", "var(--series-2)").text("∂L=" + fmt(grad, 3));
        } else {
          svg.append("text").attr("x", x).attr("y", y - r - 6).attr("text-anchor", "middle").attr("class", "lbl").text(top);
          if (sub) svg.append("text").attr("x", x).attr("y", y + r + 12).attr("text-anchor", "middle").attr("class", "lbl").style("font-size", "9.5px").text(sub);
          if (grad != null) svg.append("text").attr("x", x).attr("y", y + r + (sub ? 24 : 13)).attr("text-anchor", "middle").style("font-size", "10px").attr("fill", "var(--series-2)").text("∂L=" + fmt(grad, 3));
        }
        if (val != null) svg.append("text").attr("x", x).attr("y", y + 4).attr("text-anchor", "middle").attr("class", "lbl-strong").style("font-size", r < 24 ? "10px" : null).text(fmt(val, 3));
      };
      node(X0, yIn[0], "x₁", st.x[0], null, null, show === 0);
      node(X0, yIn[1], "x₂", st.x[1], null, null, show === 0);
      const fw = st.fw;
      for (let j = 0; j < H; j++) {
        const zTxt = show >= 1 ? `z=${fmt(fw.z1[j], 2)}` : null;
        node(X1, yH[j], `h${j + 1}`, show >= 2 ? fw.h[j] : null, zTxt, gOn("dz1") && bw ? bw.dz1[j] : gOn("dh") && bw ? bw.dh[j] : null, show === 1 || show === 2 || (g && ["dh", "dz1"].includes(g)), R, true);
      }
      node(X2, 170, "ŷ = σ(z₂)", show >= 4 ? fw.yh : null, show >= 3 ? `z₂=${fmt(fw.z2, 2)}` : null, gOn("dz2") && bw ? bw.dz2 : null, show === 3 || show === 4 || g === "dz2");
      const L = bce(fw.yh, st.y);
      node(X3, 170, `loss (y=${st.y})`, show >= 5 ? L : null, null, null, show === 5 && !g, 24);
      if (g === "all" && !st.train) svg.append("text").attr("x", 360).attr("y", 330).attr("text-anchor", "middle").attr("class", "lbl").text("every weight now has a gradient: θ ← θ − η·∂L/∂θ");
      // decision surface
      bd.layers.bg.selectAll("*").remove();
      Lab.field(bd.layers.bg, bd, (a, b) => forward(P, [a, b], act).yh, (p) => Lab.probColor(p, 0.75), { res: 60 });
      const pts = bd.layers.pts.selectAll("circle").data(data);
      pts.exit().remove();
      pts.enter().append("circle").merge(pts).attr("cx", (d) => bd.x(d[0])).attr("cy", (d) => bd.y(d[1])).attr("r", data.length > 8 ? 3.5 : 6).attr("fill", (d) => col(d[2])).attr("stroke", "var(--bg)").attr("stroke-width", 1.2);
      const ring = bd.layers.top.selectAll("circle").data(st.train ? [] : [st.x]);
      ring.exit().remove();
      ring.enter().append("circle").merge(ring).attr("cx", (d) => bd.x(d[0])).attr("cy", (d) => bd.y(d[1])).attr("r", 10).attr("fill", "none").attr("stroke", "var(--accent)").attr("stroke-width", 1.6);
      const nParams = H * 2 + H + H + 1;
      lab.readout(`<div class="kv"><span>parameters</span><b>${nParams}</b><span>example loss</span><b>${fmt(L, 3)}</b>${f.m ? `<span>mean loss</span><b>${fmt(f.m.loss, 3)}</b><span>accuracy</span><b>${(f.m.acc * 100).toFixed(0)}%</b>` : ""}</div><div class="note">A GPT-style model is this same forward/backward loop with ~10⁹–10¹² parameters and a softmax over ~10⁵ tokens at the end.</div>`);
    }
    lab.watch(["data", "H", "act", "lr", "ep", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("mlp-backprop", {
    traits: { stage: "foundations", year: "1986", level: 1, math: 2, prod: 3, trend: false },
    tex: [
      { name: "Layer", tex: "h^{(\\ell)}=\\phi\\big(W^{(\\ell)}h^{(\\ell-1)}+b^{(\\ell)}\\big)" },
      { name: "Chain rule (backprop)", tex: "\\delta^{(\\ell)}=\\big(W^{(\\ell+1)\\top}\\delta^{(\\ell+1)}\\big)\\odot\\phi'\\big(z^{(\\ell)}\\big)" },
      { name: "Weight gradient", tex: "\\frac{\\partial\\mathcal L}{\\partial W^{(\\ell)}}=\\delta^{(\\ell)}\\,h^{(\\ell-1)\\top}" },
      { name: "Sigmoid + BCE", tex: "\\frac{\\partial\\mathcal L}{\\partial z}=\\hat y-y" },
    ],
    complexity: { train: "O(P)\\text{ per example}", predict: "O(P)", memory: "O(P + \\text{activations})", note: "The backward pass costs about twice the forward pass, so one training step is ≈ 3× a forward pass. For a transformer with N parameters this gives the famous ≈ 6N FLOPs per training token." },
    history: [
      { year: "1958", text: "<b>Rosenblatt</b>'s perceptron: one learnable linear unit." },
      { year: "1969", text: "<b>Minsky & Papert</b> show a single layer cannot learn XOR." },
      { year: "1970", text: "<b>Linnainmaa</b> describes reverse-mode automatic differentiation." },
      { year: "1986", text: "<b>Rumelhart, Hinton & Williams</b> popularise backpropagation for multi-layer networks." },
      { year: "1989", text: "<b>Cybenko</b> and <b>Hornik</b>: one hidden layer is a universal approximator." },
      { year: "2015", text: "Autodiff frameworks (TensorFlow, then PyTorch in 2016) make backprop a one-line <code>loss.backward()</code>." },
    ],
    libraries: [["PyTorch", "nn.Sequential(nn.Linear(2,3), nn.Tanh(), nn.Linear(3,1)); loss.backward()"], ["JAX", "jax.grad(loss_fn)(params, x, y)"], ["micrograd", "Value(2.0) * Value(3.0); .backward()", "Karpathy's 100-line scalar autograd, ideal for learning"]],
    related: [{ id: "softmax-ce", why: "the output layer of every LM" }, { id: "gradient-descent", why: "what to do with the gradients" }, { id: "transformer-block", why: "an MLP lives in every block" }],
  });

  MLApp.register({
    id: "mlp-backprop",
    name: "MLP & Backpropagation",
    category: "Foundations",
    tagline: "forward values, backward gradients",
    description: "A neuron is a weighted sum plus a non-linearity; an MLP stacks them. Watch one example flow forward through a tiny network, then watch the chain rule carry the error back to every weight, then train the network on XOR or moons.",
    info: {
      type: "Foundation - the computational unit (neuron), the model (multi-layer perceptron) and the learning algorithm (backpropagation = reverse-mode automatic differentiation).",
      scenario: "Inside every neural network: the feed-forward (MLP) sublayer of each transformer block holds about two thirds of an LLM's parameters, and every parameter is trained by backprop.",
      inputs: "A feature vector x; weights W and biases b per layer; a loss comparing the output with a target.",
      output: "A prediction ŷ, and, after the backward pass, the gradient of the loss with respect to every parameter.",
      intuition: {
        definition: "A neuron takes a weighted sum of its inputs, adds a bias and passes the result through a non-linear function. Layers of neurons compose into a flexible function. Backpropagation applies the chain rule from the loss backwards, reusing each intermediate result, so the gradient for all parameters costs only about as much as two forward passes.",
        steps: ["Forward: compute and cache z = Wx + b and h = φ(z) layer by layer.", "Compute the loss at the output.", "Backward: start with ∂L/∂ŷ and multiply by local derivatives layer by layer.", "Each weight's gradient = upstream gradient × the input it multiplied.", "Update every parameter a small step against its gradient."],
        applications: ["The FFN sublayer of every transformer block", "Classification heads on top of embeddings", "Reward models and value heads in RLHF", "Router networks in mixture-of-experts layers"],
      },
      math: [
        { title: "Neuron", formula: "h = φ(w·x + b)", note: "A dot product, a shift, a squash. φ is tanh, ReLU, GELU, SiLU…" },
        { title: "Layer (vectorised)", formula: "h = φ(Wx + b),  W ∈ ℝ^{m×n}", note: "m neurons at once; this is one matrix multiply, which is why GPUs matter." },
        { title: "Why non-linearity", formula: "W₂(W₁x) = (W₂W₁)x", note: "Without φ, any depth collapses to one linear map that cannot separate XOR." },
        { title: "Chain rule", formula: "∂L/∂z⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀ ∂L/∂z⁽ˡ⁺¹⁾) ⊙ φ′(z⁽ˡ⁾)", note: "Errors flow backwards through the transposed weights and get gated by the activation's slope." },
        { title: "Weight gradient", formula: "∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ h⁽ˡ⁻¹⁾ᵀ", note: "An outer product of the backward error and the forward input." },
        { title: "Cost", formula: "backward ≈ 2 × forward", note: "Reverse-mode AD reuses cached activations; memory for those activations is the real price." },
      ],
      pipeline: [{ label: "x" }, { label: "Wx + b" }, { label: "φ" }, { label: "… ŷ" }, { label: "loss" }, { label: "backprop", accent: "red" }, { label: "update", accent: "green" }],
      decisionFunction: { text: "ŷ = σ(w₂ · φ(W₁x + b₁) + b₂)", mechanism: "Each hidden unit draws one bent line (a ridge) in input space; the output combines the ridges, so a few hidden units can carve out XOR's four quadrants." },
      lossFunction: { text: "L = −[y log ŷ + (1 − y) log(1 − ŷ)],   ∂L/∂z₂ = ŷ − y", mechanism: "Cross-entropy is the negative log-likelihood of the target. Paired with sigmoid (or softmax) its gradient is simply prediction minus target." },
      optimization: [{ title: "Full-batch GD (this lab)", formula: "θ ← θ − η · mean ∇L", note: "Fine for 4 points; real training uses mini-batches." }, { title: "Mini-batch SGD / AdamW", formula: "see Gradient Descent lab", note: "Noise from mini-batches helps generalisation and scales to trillions of tokens." }],
      assumptions: [{ name: "Differentiable almost everywhere", why: "Backprop needs local derivatives.", check: "ReLU's kink at 0 is handled by picking a subgradient." }, { name: "Sensible initialisation", why: "Too-large weights saturate tanh/sigmoid; too-small vanish.", check: "Use Xavier/He init scaled by fan-in." }],
      hyperparameters: [
        { name: "hidden width", range: "2 - 16,384+", increasing: "More capacity; LLM FFNs use 4× (or 8/3× with SwiGLU) the model width.", strategy: "Scale with the model dimension." },
        { name: "activation", range: "tanh, ReLU, GELU, SiLU", increasing: "-", strategy: "GELU/SiLU in transformers; tanh here because it is smooth and zero-centred." },
        { name: "learning rate η", range: "1e-4 - 3", increasing: "Faster until it diverges.", strategy: "Largest value that still decreases the loss smoothly." },
        { name: "init seed", range: "any", increasing: "-", strategy: "Small networks can get stuck; try several seeds (a real effect of non-convexity)." },
      ],
      metrics: ["Training loss (cross-entropy)", "Accuracy on held-out data", "Gradient norm per layer (spot vanishing/exploding)"],
      typicalUses: ["Building block of transformers", "Classifier heads", "Small tabular models"],
      diagnostics: ["Loss flat at ln 2 ≈ 0.693 → the network outputs 0.5 everywhere; try another seed or larger η.", "ReLU units that never activate → dead units; lower η or use leaky ReLU/GELU.", "Gradient check: compare backprop with finite differences (L(θ+ε) − L(θ−ε))/2ε."],
      advantages: ["Universal function approximator with enough width", "Backprop gives exact gradients at ≈ 3× forward cost", "Maps perfectly onto GPU matrix multiplies"],
      limitations: [{ name: "Non-convex", note: "can land in poor local minima on tiny problems", fix: "overparameterise, use good init and momentum." }, { name: "Vanishing gradients in deep stacks", note: "products of small derivatives", fix: "residual connections and normalisation (see Transformer Block)." }, { name: "Activation memory", note: "every intermediate must be stored for the backward pass", fix: "activation checkpointing (recompute instead of store)." }],
      pitfalls: [{ problem: "Forgetting the non-linearity", solution: "Linear layers stacked are still linear; XOR stays at 50%." }, { problem: "Accumulating gradients across steps", solution: "Call optimizer.zero_grad() each step (PyTorch accumulates by design)." }, { problem: "Loss NaN", solution: "Clamp log arguments or use the fused BCEWithLogits/cross_entropy on logits." }],
      workedExample: {
        setup: "One tanh unit: x = 1, w = 0.5, b = 0, output σ(v·h) with v = 2, target y = 1.",
        steps: ["Forward: z = 0.5, h = tanh(0.5) = 0.462, z₂ = 0.924, ŷ = σ(0.924) = 0.716.", "Loss = −log 0.716 = 0.334.", "∂L/∂z₂ = ŷ − y = −0.284; ∂L/∂v = −0.284 × 0.462 = −0.131.", "∂L/∂h = −0.284 × 2 = −0.568; ∂L/∂z = −0.568 × (1 − 0.462²) = −0.447.", "∂L/∂w = −0.447 × x = −0.447. Both gradients are negative, so gradient descent increases w and v, pushing ŷ toward 1."],
        result: "∂L/∂w = −0.447, ∂L/∂v = −0.131",
      },
      quickRef: [{ name: "Neuron", formula: "φ(w·x+b)" }, { name: "δ output", formula: "ŷ − y" }, { name: "δ hidden", formula: "(Wᵀδ) ⊙ φ′(z)" }, { name: "∂L/∂W", formula: "δ hᵀ" }],
      code: `import torch, torch.nn as nn
X = torch.tensor([[-1.,-1],[-1,1],[1,-1],[1,1]]); y = torch.tensor([[0.],[1],[1],[0]])
net = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1))
opt = torch.optim.SGD(net.parameters(), lr=1.2)
for step in range(400):
    loss = nn.functional.binary_cross_entropy_with_logits(net(X), y)
    opt.zero_grad(); loss.backward(); opt.step()   # backprop + update`,
      whyChain: [
        { q: "Why is backprop efficient?", a: "It is reverse-mode automatic differentiation: one backward sweep yields gradients for all parameters by reusing the forward pass's cached values. Forward-mode would need one sweep per parameter." },
        { q: "Why does ŷ − y appear?", a: "The derivative of −log σ(z) and of the sigmoid cancel almost perfectly. The same cancellation happens for softmax + cross-entropy, which is why LMs train on logits with a fused loss." },
        { q: "Why do deep plain networks train badly?", a: "The backward pass multiplies many Jacobians; if their scale is below 1 the gradient shrinks exponentially (vanishing), above 1 it explodes. Residual connections give gradients an identity path." },
        { q: "Where is the MLP in a transformer?", a: "Every block has an attention sublayer (mixes information across tokens) and an MLP sublayer (processes each token independently, 4× wider). Interpretability work suggests MLPs store much of the factual knowledge." },
      ],
    },
    mount,
  });
})();
