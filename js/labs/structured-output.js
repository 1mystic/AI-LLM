(() => {
  const { ui, col, fmt, esc } = Lab;
  // A tiny vocabulary of JSON-ish tokens plus prose the model might prefer.
  const VOCAB = ["Sure", "!", " Here", " is", " the", " JSON", ":", "```", "{", "}", "\"name\"", "\"age\"", "\"city\"", "\"", "Anshul", " Kumar", "Priya", ",", "29", "31", "\"Bengaluru\"", "\"Mumbai\"", "\"Delhi\"", "\"Pune\"", "twenty", "null", "\n"];
  const SCHEMA = { type: "object", properties: { name: { type: "string" }, age: { type: "integer" }, city: { enum: ["Bengaluru", "Mumbai", "Delhi"] } }, required: ["name", "age", "city"] };
  // state machine: each state lists allowed token ids and the next state per token
  const S = (allowed, next) => ({ allowed, next });
  const id = (t) => VOCAB.indexOf(t);
  const MACHINE = {
    start: S(["{"], () => "key_name"),
    key_name: S(["\"name\""], () => "colon1"),
    colon1: S([":"], () => "q_open"),
    q_open: S(["\""], () => "str"),
    str: S(["Anshul", " Kumar", "Priya", "\""], (t) => (t === "\"" ? "comma1" : "str")),
    comma1: S([","], () => "key_age"),
    key_age: S(["\"age\""], () => "colon2"),
    colon2: S([":"], () => "int"),
    int: S(["29", "31"], () => "comma2"),
    comma2: S([","], () => "key_city"),
    key_city: S(["\"city\""], () => "colon3"),
    colon3: S([":"], () => "enum"),
    enum: S(["\"Bengaluru\"", "\"Mumbai\"", "\"Delhi\""], () => "close"),
    close: S(["}"], () => "done"),
  };
  // what an unconstrained model "wants" to write at each step (logit preferences)
  const PREF = [
    { Sure: 3, "```": 2, "{": 1.5 }, { "\"name\"": 2, "!": 1 }, { ":": 3 }, { "\"": 3, Anshul: 1 }, { Anshul: 3, Priya: 1 }, { " Kumar": 2.2, "\"": 2 }, { "\"": 3 }, { ",": 3, "}": 1 }, { "\"age\"": 3 }, { ":": 3 }, { twenty: 2.2, "29": 2, null: 0.5 }, { ",": 3 }, { "\"city\"": 3 }, { ":": 3 }, { "\"Pune\"": 2.5, "\"Bengaluru\"": 2.2, "\"Mumbai\"": 0.5 }, { "}": 2, "\n": 1, "```": 1 },
  ];
  function buildFrames(P) {
    const frames = [];
    frames.push({ phase: "problem", major: true, title: "The problem: prose where a program expects JSON", text: "Asked for JSON, an unconstrained model may add a preamble ('Sure! Here is the JSON:'), wrap it in code fences, write \"twenty\" for an integer, or pick a city outside the allowed list. Prompting reduces this; it cannot guarantee it.", tex: "\\Pr[\\text{valid}]<1\\ \\text{without constraints}", st: { v: "free" } });
    let state = "start", out = [], step = 0, prefIdx = 0;
    while (state !== "done" && step < 30) {
      const m = MACHINE[state];
      const pref = PREF[Math.min(prefIdx, PREF.length - 1)];
      const logits = VOCAB.map((t) => (pref[t] != null ? pref[t] : -1 + ((t.length * 7) % 5) * 0.2));
      const p = LLM.softmax(logits);
      const allowed = new Set(m.allowed.map(id));
      const masked = p.map((v, i) => (allowed.has(i) ? v : 0)); const z = masked.reduce((a, b) => a + b, 0) || 1;
      const q = masked.map((v) => v / z);
      const pick = P.greedy ? LLM.argmax(q) : (() => { const R = LLM.rng(P.seed + step); let u = R.next(); for (let i = 0; i < q.length; i++) { u -= q[i]; if (u <= 0) return i; } return LLM.argmax(q); })();
      const wanted = LLM.argmax(p);
      frames.push({ phase: "decode", major: step === 0, title: `Step ${step + 1} · grammar state “${state}”: ${allowed.size} token${allowed.size > 1 ? "s" : ""} allowed → “${VOCAB[pick]}”`, text: wanted !== pick ? `The model's favourite was “${esc(VOCAB[wanted])}” (${(p[wanted] * 100).toFixed(0)}%), which the grammar forbids here. Its logit is set to −∞ and the remaining allowed tokens are renormalised.` : "The model's preferred token is already allowed; the mask changes nothing at this step.", tex: "\\tilde p_i=\\frac{p_i\\,\\mathbb 1[i\\in\\mathcal A(s)]}{\\sum_{j\\in\\mathcal A(s)}p_j}", st: { v: "step", p, q, allowed, pick, wanted, out: out.slice(), state } });
      out.push(VOCAB[pick]);
      state = m.next(VOCAB[pick]);
      prefIdx++;
      step++;
    }
    frames.push({ phase: "done", major: true, title: "Valid by construction: the output parses and matches the schema", text: "Libraries compile a JSON Schema (or regex / context-free grammar) into an automaton over the tokenizer's vocabulary and apply a token mask at every step. Production engines (XGrammar, llguidance, Outlines) precompute masks so the overhead is tiny; major APIs expose this as 'structured outputs' or strict tool schemas.", tex: "\\text{output}\\in L(\\text{grammar})\\ \\text{with probability }1", st: { v: "final", out } });
    return frames;
  }
  function mount(root) {
    const lab = Lab.studio(root, {
      id: "struct", fps: 1.2, plane: false,
      stageHTML: `<div class="html-stage" data-r="st"></div>`,
      legend: ui.legend([["var(--series-3)", "allowed by grammar"], ["var(--text-faint)", "masked (−∞)"]]),
      tools: ui.btn("replay", "replay", true),
      side: [
        { title: "decoding", html: ui.check("greedy", "greedy (otherwise sample)", true) + ui.range("seed", "seed", 1, 30, 1, 4) },
        { title: "schema", html: LLM.json(SCHEMA) },
      ],
      phases: { problem: { label: "problem", color: 1 }, decode: { label: "constrained decoding", color: 2 }, done: { label: "result", color: 0 } },
      panels: [{ id: "ways", title: "ways to get structured output", html: `<table class="mini-table"><tr><th>approach</th><th>guarantee</th></tr><tr><td>prompt + examples</td><td>none (usually works)</td></tr><tr><td>JSON mode</td><td>valid JSON, any shape</td></tr><tr><td>structured outputs / strict schemas</td><td>valid against your JSON Schema</td></tr><tr><td>tool / function calling</td><td>arguments as JSON (strict mode: schema-valid)</td></tr><tr><td>grammar-constrained decoding (local)</td><td>any regex / CFG (Outlines, XGrammar, llguidance, llama.cpp GBNF)</td></tr></table>` }],
      onFrame: render,
    });
    const P = () => ({ greedy: lab.val("greedy"), seed: lab.val("seed") });
    function rebuild(at = "start") { lab.load(buildFrames(P()), { at, play: at === "start" }); }
    function render(f) {
      const st = f.st, el = lab.R("st");
      if (st.v === "free") {
        el.innerHTML = `<div class="g2"><div><div class="sub-cap">unconstrained output</div><pre class="json">Sure! Here is the JSON:
\`\`\`json
{"name": "Anshul Kumar", "age": "twenty-nine", "city": "Pune"}
\`\`\`</pre><div class="chip-row" style="margin-top:6px"><span class="pill bad">preamble</span><span class="pill bad">code fence</span><span class="pill bad">age not integer</span><span class="pill bad">city not in enum</span></div></div><div><div class="sub-cap">what the program needs</div>${LLM.json(SCHEMA)}</div></div>`;
      } else if (st.v === "step") {
        const order = st.p.map((v, i) => i).sort((a, b) => st.p[b] - st.p[a]).slice(0, 10);
        el.innerHTML = `<div class="sub-cap">output so far</div><pre class="json" style="min-height:34px">${esc(st.out.join(""))}<span style="background:var(--series-3);color:var(--bg)">${esc(VOCAB[st.pick])}</span></pre><div class="g2" style="margin-top:10px"><div><div class="sub-cap">model's raw distribution (top 10)</div>${LLM.pbars(order.map((i) => ({ l: VOCAB[i].replace("\n", "↵"), v: st.p[i], off: !st.allowed.has(i), on: i === st.wanted })), { w: 110 })}</div><div><div class="sub-cap">after grammar mask</div>${LLM.pbars([...st.allowed].sort((a, b) => st.q[b] - st.q[a]).map((i) => ({ l: VOCAB[i], v: st.q[i], on: i === st.pick, color: "var(--series-3)" })), { w: 110 })}</div></div>`;
      } else {
        let parsed = null, err = null; try { parsed = JSON.parse(st.out.join("")); } catch (e) { err = e.message; }
        const valid = parsed && typeof parsed.name === "string" && Number.isInteger(parsed.age) && SCHEMA.properties.city.enum.includes(parsed.city);
        el.innerHTML = `<div class="sub-cap">constrained output</div>${LLM.json(st.out.join(""))}<div class="chip-row" style="margin-top:8px"><span class="pill ${parsed ? "good" : "bad"}">${parsed ? "JSON.parse ✓" : "parse error: " + esc(err)}</span><span class="pill ${valid ? "good" : "bad"}">${valid ? "schema ✓" : "schema ✗"}</span></div>`;
      }
      lab.readout(`<div class="kv"><span>vocabulary (toy)</span><b>${VOCAB.length}</b><span>grammar states</span><b>${Object.keys(MACHINE).length}</b></div><div class="note">Real tokenizers have 100k+ tokens; engines precompute which tokens are valid in each automaton state.</div>`);
    }
    lab.watch(["greedy", "seed"], () => rebuild("end"));
    lab.q('[data-b="replay"]').onclick = () => rebuild();
    rebuild();
    return lab.destroy;
  }

  LLM.extras("structured-output", {
    traits: { stage: "application", year: "2023", level: 2, math: 1, prod: 3, trend: false },
    tex: [
      { name: "Masked sampling", tex: "\\tilde p(x_t)\\propto p(x_t\\mid x_{<t})\\,\\mathbb 1[x_{<t}x_t\\ \\text{is a valid prefix}]" },
      { name: "Allowed set", tex: "\\mathcal A(s)=\\{v\\in V:\\delta^*(s,v)\\neq\\varnothing\\}" },
    ],
    complexity: { train: "none", predict: "O(|V|)\\text{ mask per step (precomputed)}", memory: "automaton + mask cache", note: "Naive per-step checks over 100k+ tokens are slow; modern engines precompile token masks per grammar state and overlap them with the GPU forward pass." },
    history: [
      { year: "2023", text: "<b>Willard & Louf</b>: Outlines, efficient guided generation via finite-state machines; llama.cpp GBNF grammars; OpenAI function calling and JSON mode." },
      { year: "2024", text: "OpenAI structured outputs (strict JSON Schema); <b>XGrammar</b> (CMU/MLC) and <b>llguidance</b> (Microsoft) for fast CFG constraints; vLLM/SGLang integrate guided decoding." },
      { year: "2025-26", text: "Strict schema modes become standard across major APIs and agent frameworks; MCP tool schemas use JSON Schema 2020-12." },
    ],
    libraries: [["Outlines", "outlines.generate.json(model, PydanticModel)"], ["vLLM", "guided_decoding=GuidedDecodingParams(json=schema)"], ["Pydantic + API", "response_format / tool input_schema from model_json_schema()"], ["llama.cpp", "--grammar-file json.gbnf"]],
    related: [{ id: "tool-calling", why: "tool arguments are structured output" }, { id: "decoding", why: "masking the distribution" }, { id: "tokenization", why: "grammars over tokens" }, { id: "mcp", why: "JSON Schema tool definitions" }],
  });

  MLApp.register({
    id: "structured-output",
    name: "Structured Output & Constrained Decoding",
    category: "Prompting & Context",
    tagline: "JSON Schema → grammar → token mask",
    description: "Watch a model that would rather write 'Sure! Here is the JSON:' be forced, token by token, to emit JSON that matches a schema: at every step a grammar state decides which tokens are allowed, everything else is masked to −∞, and the output parses and validates by construction.",
    info: {
      type: "Inference technique - constraining generation to a formal language (JSON Schema, regex, context-free grammar).",
      scenario: "Extraction pipelines, tool/function calling, agents, any code that parses model output.",
      inputs: "A schema or grammar; the model's next-token distributions.",
      output: "Text guaranteed to match the grammar.",
      intuition: {
        definition: "The decoder keeps track of where it is in the grammar (inside a string, expecting a colon, choosing an enum value…). At each step only tokens that keep the output a valid prefix are allowed; the model still chooses among them by probability, so content stays sensible while the format is guaranteed.",
        steps: ["Compile the schema into an automaton over tokens.", "At each step, compute the allowed token set for the current state.", "Mask the rest; renormalise; pick.", "Advance the automaton with the chosen token.", "Stop when the grammar accepts."],
        applications: ["Information extraction to JSON", "Tool call arguments", "SQL / DSL generation", "Classification with fixed labels"],
      },
      math: [
        { title: "Constraint", formula: "p̃ ∝ p · 1[valid prefix]", note: "A projection of the model's distribution onto the language." },
        { title: "Guarantee", formula: "every finished output ∈ L(G)", note: "Provided generation reaches an accepting state." },
      ],
      pipeline: [{ label: "schema" }, { label: "automaton" }, { label: "token masks" }, { label: "masked decode" }, { label: "valid JSON", accent: "green" }],
      decisionFunction: { text: "x_t ∼ normalise(p_t ⊙ mask(state_t))", mechanism: "Hard constraints on form, model preferences on content." },
      assumptions: [{ name: "Grammar reflects intent", why: "Valid ≠ correct.", check: "Still validate semantics (e.g. age range)." }],
      regularization: [{ name: "Field ordering", formula: "reasoning fields before answer fields", note: "Lets the model 'think' inside the JSON." }, { name: "Enums and patterns", formula: "restrict values", note: "Eliminates whole classes of errors." }],
      hyperparameters: [{ name: "schema strictness", range: "-", increasing: "Fewer invalid outputs, possible quality loss if over-constrained.", strategy: "Constrain format, not reasoning." }],
      metrics: ["Parse success rate (→ 100%)", "Schema validity", "Field-level accuracy"],
      typicalUses: ["Pipelines and agents"],
      diagnostics: ["Garbage values that are technically valid → the model was forced into tokens it didn't want; add a free-text reasoning field first or improve the prompt."],
      advantages: ["Eliminates parsing failures", "Simplifies downstream code", "Works with any model at decoding time"],
      limitations: [{ name: "Can hurt quality", note: "forced tokens may derail content", fix: "keep schemas natural; allow reasoning." }, { name: "Grammar engine support", note: "complex schemas (recursion) may be unsupported", fix: "simplify schema." }],
      pitfalls: [{ problem: "Asking for JSON only in the prompt and parsing with regex", solution: "Use structured-output modes or tool schemas." }],
      workedExample: {
        setup: "State 'enum' allows \"Bengaluru\", \"Mumbai\", \"Delhi\"; model prefers \"Pune\" (0.5), \"Bengaluru\" (0.3), \"Mumbai\" (0.05), \"Delhi\" (0.02).",
        steps: ["Mask \"Pune\" and all other tokens.", "Renormalise: 0.3, 0.05, 0.02 → 0.81, 0.14, 0.05.", "Greedy picks \"Bengaluru\".", "The schema is satisfied while following the model's remaining preference."],
        result: "\"Bengaluru\" (81%)",
      },
      quickRef: [{ name: "Mask", formula: "logit = −∞ if invalid" }, { name: "Engines", formula: "Outlines, XGrammar, llguidance" }],
      code: `from pydantic import BaseModel
from typing import Literal
class Person(BaseModel):
    name: str
    age: int
    city: Literal["Bengaluru", "Mumbai", "Delhi"]
# vLLM
from vllm.sampling_params import GuidedDecodingParams, SamplingParams
sp = SamplingParams(guided_decoding=GuidedDecodingParams(json=Person.model_json_schema()))`,
      whyChain: [
        { q: "Why not just validate and retry?", a: "Retries add latency and cost and can still fail; constrained decoding guarantees validity in one pass." },
        { q: "Does constraining hurt reasoning?", a: "It can if the schema forces an answer before the model has reasoned. Put a free-text reasoning field before the answer fields, or reason first and format second." },
      ],
    },
    mount,
  });
})();
