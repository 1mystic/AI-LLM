// Reference workflow coverage: every lab family gets a "Production workflow"
// deep-dive (diagram + runnable-shaped Python) so no reference sheet ends
// without a workflow code example. Attached only to labs that do not already
// have one in reference-plus.js.
(() => {
  const add = (id, sections) => { const X = window.MLExtras[id] || (window.MLExtras[id] = {}); X.deep = (X.deep || []).concat(sections); };
  const has = (id) => { const X = window.MLExtras[id]; return X && X.deep && X.deep.some((s) => /workflow|cookbook|ingest/i.test(s.title || "")); };
  const N = (id, label, x, y, c, sub, kind, w) => ({ id, label, x, y, c, sub, kind, w });
  const E = (from, to, label, extra = {}) => ({ from, to, label, ...extra });
  const VER = "Library APIs move fast (October 2026 shapes below) — pin versions and check the docs before copying.";
  const put = (ids, section) => ids.forEach((id) => { if (!has(id)) add(id, [section]); });

  const SEC = (title, intro, diagram, codes) => ({
    title, slug: "workflow",
    blocks: [VER, intro, { diagram }, codes.length > 1 ? { codes } : { code: codes[0] }],
  });

  // ---- decoding / serving -------------------------------------------------
  const decodeW = SEC(
    "Production workflow: sampled decoding with KV-cache serving",
    "The serving path every chat endpoint runs: tokenize, run the model with a paged KV cache, sample with temperature/top-p, stream tokens, stop on EOS or a stop string. vLLM (or TGI) owns batching and the cache; your code owns the sampling policy and guardrails.",
    { w: 760, h: 150, caption: "Decode loop: prefill once, then one cached step per token with sampling and stopping checks", nodes: [
      N("tok", "tokenize", 10, 55, 6, "chat template", "io"), N("pre", "prefill", 180, 55, 0, "fill KV cache"), N("step", "cached step", 350, 55, 3, "1 token/step", "llm"), N("smp", "sample", 520, 55, 4, "T · top-p · stop"), N("str", "stream / stop", 680, 55, 2, "SSE, EOS", "io"),
    ], edges: [E("tok", "pre"), E("pre", "step"), E("step", "smp"), E("smp", "step", "continue", { bend: 24 }), E("smp", "str", "stop")] },
    [
      { lang: "python", title: "serve_vllm.py — OpenAI-compatible server + sampling policy", src: `# server: python -m vllm.entrypoints.openai.api_server --model <model> --enable-prefix-caching --max-model-len 32768\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="http://localhost:8000/v1", api_key="none")\nresp = client.chat.completions.create(\n    model="<model>",\n    messages=[{"role": "system", "content": "Answer from context. Cite [ids]."},\n              {"role": "user", "content": "What does E07 mean?"}],\n    temperature=0.2, top_p=0.9, max_tokens=512,\n    stop=["<|eot|>"], stream=True,\n)\nfor chunk in resp:\n    tok = chunk.choices[0].delta.content or ""\n    if refusal_or_pii(tok): break            # your guardrail on the stream\n    print(tok, end="", flush=True)` },
      { lang: "python", title: "quantized_local.py — 4-bit local inference (transformers + bitsandbytes)", src: `from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig\nimport torch\n\ntok = AutoTokenizer.from_pretrained("<model>")\nqcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",\n                           bnb_4bit_compute_dtype=torch.bfloat16)\nmodel = AutoModelForCausalLM.from_pretrained("<model>", quantization_config=qcfg, device_map="auto")\ninputs = tok.apply_chat_template([{"role": "user", "content": "What does E07 mean?"}],\n                                 return_tensors="pt", add_generation_prompt=True).to(model.device)\nout = model.generate(**{"input_ids": inputs}, do_sample=True, temperature=0.2,\n                      top_p=0.9, max_new_tokens=256, use_cache=True)\nprint(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))` },
    ]
  );
  put(["decoding", "speculative-decoding", "kv-cache", "serving", "quantization"], decodeW);

  // ---- fine-tuning ---------------------------------------------------------
  const ftW = SEC(
    "Production workflow: LoRA fine-tune, evaluate, merge",
    "The standard adapter loop: prepare instruction pairs, train a low-rank adapter (base weights frozen), evaluate against the base on a held-out set, then either serve the adapter or merge it. PEFT + TRL + a judge keep this reproducible.",
    { w: 760, h: 150, caption: "Adapter loop: data → LoRA training → eval-gated merge → versioned serving", nodes: [
      N("data", "pairs", 10, 55, 6, "instruction I/O", "io"), N("tr", "LoRA train", 180, 55, 3, "PEFT · TRL", "llm"), N("ev", "eval gate", 350, 55, 1, "judge + tests", "gate"), N("mg", "merge / keep", 520, 55, 4, "adapter vs merge"), N("sv", "serve", 680, 55, 2, "versioned", "store"),
    ], edges: [E("data", "tr"), E("tr", "ev"), E("ev", "mg", "pass"), E("ev", "tr", "fail", { dash: true, bend: 24 }), E("mg", "sv")] },
    [
      { lang: "python", title: "lora_train.py — SFT with PEFT + TRL", src: `from datasets import load_dataset\nfrom transformers import AutoTokenizer, AutoModelForCausalLM\nfrom peft import LoraConfig, get_peft_model\nfrom trl import SFTTrainer, SFTConfig\n\nds = load_dataset("json", data_files="support_pairs.jsonl")["train"].train_test_split(0.05)\ntok = AutoTokenizer.from_pretrained("<base>"); tok.pad_token = tok.eos_token\nbase = AutoModelForCausalLM.from_pretrained("<base>", load_in_8bit=False, torch_dtype="auto")\npeft = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,\n                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))\ntr = SFTTrainer(model=peft, train_dataset=ds["train"], eval_dataset=ds["test"],\n                args=SFTConfig(output_dir="out/nimbus-sft", max_seq_length=2048,\n                               per_device_train_batch_size=2, gradient_accumulation_steps=8,\n                               learning_rate=2e-4, num_train_epochs=2, eval_strategy="epoch",\n                               save_strategy="epoch", load_best_model_at_end=True))\ntr.train()\ntr.model.save_pretrained("out/nimbus-adapter")   # serve as adapter, or merge below\n# merged = tr.model.merge_and_unload(); merged.save_pretrained("out/nimbus-merged")` },
    ]
  );
  put(["lora", "peft", "distillation", "sft"], ftW);

  // ---- alignment -----------------------------------------------------------
  const alignW = SEC(
    "Production workflow: preference alignment (DPO after SFT)",
    "After SFT, align with pairs of (chosen, rejected) responses: DPO pushes probability toward the chosen answer with a KL leash to the reference model. GRPO/RLHF swap the loss for sampled rollouts and a reward model, but the data → train → judge-gate shape is the same.",
    { w: 760, h: 150, caption: "Align loop: preference pairs → DPO/GRPO update → reward-gated release", nodes: [
      N("pr", "pairs", 10, 55, 6, "chosen > rejected", "io"), N("dp", "DPO / GRPO", 180, 55, 3, "TRL trainer", "llm"), N("rw", "reward check", 350, 55, 1, "win rate", "gate"), N("rg", "regression", 520, 55, 4, "judge suite"), N("sh", "ship", 680, 55, 2, "", "io"),
    ], edges: [E("pr", "dp"), E("dp", "rw"), E("rw", "rg", "↑ win rate"), E("rg", "sh", "no regress")] },
    [
      { lang: "python", title: "dpo_align.py — TRL DPOTrainer", src: `from datasets import load_dataset\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\nfrom trl import DPOTrainer, DPOConfig\n\nds = load_dataset("json", data_files="prefs.jsonl")["train"]   # {prompt, chosen, rejected}\nmodel = AutoModelForCausalLM.from_pretrained("out/nimbus-sft")\nref = AutoModelForCausalLM.from_pretrained("out/nimbus-sft")\ntr = DPOTrainer(model=model, ref_model=ref, args=DPOConfig(\n        output_dir="out/nimbus-dpo", beta=0.1, max_length=2048,\n        per_device_train_batch_size=2, num_train_epochs=1),\n    train_dataset=ds, tokenizer=AutoTokenizer.from_pretrained("<base>"))\ntr.train()\nwin_rate = pairwise_judge(model, ref, heldout)      # ship only if win rate clears the bar\nassert win_rate >= 0.55, f"no improvement: {win_rate:.2f}"` },
    ]
  );
  put(["rlhf", "dpo", "grpo", "system1-system2"], alignW);

  // ---- retrieval -----------------------------------------------------------
  const retW = SEC(
    "Production workflow: hybrid retrieve → rerank → cite",
    "The query path shared by vector, hybrid and rerank labs: embed + BM25 in parallel, fuse with RRF, cross-encode the top 50 down to 6, then generate with citations and abstain when nothing scores. sentence-transformers + Qdrant + a reranker is the reference stack.",
    { w: 760, h: 170, caption: "Query path with an abstention branch when evidence is weak", nodes: [
      N("q", "query", 10, 70, 6, "", "io"), N("hy", "hybrid", 170, 70, 0, "dense + BM25"), N("rr", "RRF + rerank", 340, 70, 4, "50 → 6"), N("g", "enough?", 510, 70, 1, "score ≥ τ", "gate"), N("a", "answer / abstain", 670, 70, 2, "cited", "io"),
    ], edges: [E("q", "hy"), E("hy", "rr"), E("rr", "g"), E("g", "a", "yes"), E("g", "a", "no: abstain", { dash: true, bend: -20 })] },
    [
      { lang: "python", title: "retrieve.py — hybrid + rerank + abstention", src: `from sentence_transformers import SentenceTransformer, CrossEncoder\nfrom qdrant_client import QdrantClient, models\n\nemb = SentenceTransformer("BAAI/bge-small-en-v1.5")\nrer = CrossEncoder("BAAI/bge-reranker-base")\nqc = QdrantClient(url="http://localhost:6333")\n\ndef answer(query: str, groups: list[str], tau: float = 0.2) -> str:\n    acl = models.Filter(must=[models.FieldCondition(key="acl", match=models.MatchAny(any=groups))])\n    hits = qc.query_points("kb", prefetch=[\n        models.Prefetch(query=emb.encode(query).tolist(), using="text", limit=50, filter=acl),\n        models.Prefetch(query=sparse(query), using="bm25", limit=50, filter=acl)],\n        query=models.FusionQuery(fusion=models.Fusion.RRF), limit=50).points\n    ranked = sorted(hits, key=lambda h: rer.predict([(query, h.payload["text"])])[0], reverse=True)[:6]\n    if not ranked or (ranked[0].score or 0) < tau:\n        return "I couldn't find this in the knowledge base."\n    ctx = "\\n\\n".join(f"[{h.payload['uri']}] {h.payload['text']}" for h in ranked)\n    return llm(f"Answer only from context and cite [ids].\\n{ctx}\\n\\nQ: {query}")` },
    ]
  );
  put(["vector-search", "hybrid-search", "reranking", "rag-evals", "cag"], retW);

  // ---- agents / tools ------------------------------------------------------
  const agentW = SEC(
    "Production workflow: tool loop with approval and a budget",
    "The ReAct loop every agent runs: plan one step, call a validated tool, observe the result, update state, repeat until done or the budget (steps, cost, time) ends. Risky tools pause for human approval; everything is traced.",
    { w: 760, h: 170, caption: "Agent loop with a human-approval branch and a hard step budget", nodes: [
      N("u", "goal", 10, 70, 6, "", "io"), N("pl", "plan step", 170, 70, 3, "LLM", "llm"), N("tl", "tool call", 340, 70, 0, "validated"), N("ap", "approve?", 510, 70, 1, "risky only", "gate"), N("ob", "observe", 670, 70, 2, "truncate", "io"),
    ], edges: [E("u", "pl"), E("pl", "tl"), E("tl", "ap"), E("ap", "ob", "ok"), E("ob", "pl", "repeat", { dash: true, bend: -24 })] },
    [
      { lang: "python", title: "agent_loop.py — framework-neutral ReAct with budget", src: `from langchain_core.tools import tool\n\n@tool\ndef get_order(order_id: str) -> dict:\n    """Look up an order by id (format NB-12345)."""\n    return orders.get(order_id)\n\nRISKY = {"issue_refund"}\nstate = {"messages": [("user", goal)], "steps": 0, "cost": 0.0}\nwhile state["steps"] < 12 and state["cost"] < 1.0:\n    ai = llm.bind_tools([get_order, issue_refund]).invoke(state["messages"])\n    state["messages"].append(ai)\n    if not ai.tool_calls:\n        break                                   # final answer\n    for call in ai.tool_calls:\n        if call["name"] in RISKY and not human_approve(call):\n            state["messages"].append(("tool", "denied by reviewer"))\n            continue\n        out = run_tool(call, timeout=30)        # validate args, sandbox, retry transient\n        state["messages"].append(("tool", truncate(out, 4000)))\n    state["steps"] += 1\nfinal = state["messages"][-1].content\nassert cites(final) or "don't know" in final.lower()` },
    ]
  );
  put(["react-agent", "agent-patterns", "tool-calling", "mcp", "context-engineering", "structured-output", "prompting"], agentW);

  // ---- pre-training / scale ------------------------------------------------
  const trainW = SEC(
    "Production workflow: data mix → distributed train → scale check",
    "Pre-training at any scale follows one pipeline: curate and dedupe a data mix, tokenize once, train with 3-D parallelism and checkpointing, then verify loss against the scaling-law prediction before scaling up.",
    { w: 760, h: 150, caption: "Train path: governed data mix, parallel training, scaling-law gate", nodes: [
      N("mix", "data mix", 10, 55, 6, "dedupe · filter", "io"), N("tk", "tokenize", 180, 55, 0, "frozen tok"), N("tr", "train", 350, 55, 3, "DP · TP · PP", "llm"), N("sc", "scale check", 520, 55, 1, "Chinchilla fit", "gate"), N("ck", "checkpoint", 680, 55, 2, "", "store"),
    ], edges: [E("mix", "tk"), E("tk", "tr"), E("tr", "sc"), E("sc", "ck", "on curve")] },
    [
      { lang: "python", title: "train.py — Hugging Face + DeepSpeed/ZeRO sketch", src: `# torchrun --nproc_per_node=8 train.py --deepspeed ds_zero3.json\nfrom transformers import AutoModelForCausalLM, Trainer, TrainingArguments\nfrom datasets import load_dataset\n\nmix = load_dataset("json", data_files={"train": "mix/*.jsonl"})["train"]   # deduped, filtered\ntoks = mix.map(lambda r: tok(r["text"], truncation=True, max_length=4096), batched=True)\nargs = TrainingArguments(output_dir="out/base-1b", per_device_train_batch_size=2,\n    gradient_accumulation_steps=16, bf16=True, learning_rate=3e-4, max_steps=50_000,\n    save_steps=2000, eval_steps=2000, deepspeed="ds_zero3.json", report_to="wandb")\nTrainer(model=AutoModelForCausalLM.from_pretrained("<init>"), args=args,\n        train_dataset=toks, eval_dataset=heldout).train()\ncheck_scaling_law("out/base-1b/logs")   # loss vs Chinchilla prediction before scaling up` },
    ]
  );
  put(["pretraining-data", "distributed-training", "scaling-laws", "moe"], trainW);

  // ---- attention -----------------------------------------------------------
  const attnW = SEC(
    "Production workflow: efficient attention in a forward pass",
    "What the forward pass does per layer: project Q/K/V (grouped heads share KV), apply RoPE, run FlashAttention with a causal mask and the KV cache, then the output projection. xFormers/SDPA is the one-line version of the same maths.",
    { w: 760, h: 150, caption: "Per-layer attention path with shared KV heads and a paged cache", nodes: [
      N("x", "hidden states", 10, 55, 6, "", "io"), N("qkv", "QKV proj", 180, 55, 0, "GQA groups"), N("rope", "+ RoPE", 350, 55, 4, "positions"), N("fl", "flash attn", 510, 55, 3, "causal + cache", "llm"), N("o", "out proj", 670, 55, 2, "", "io"),
    ], edges: [E("x", "qkv"), E("qkv", "rope"), E("rope", "fl"), E("fl", "o")] },
    [
      { lang: "python", title: "attn.py — SDPA with KV cache (PyTorch)", src: `import torch.nn.functional as F\n\ndef layer_forward(x, cache, layer):\n    q = layer.q_proj(x).view(B, T, Hq, Dh)          # queries: all heads\n    k = layer.k_proj(x).view(B, T, Hkv, Dh)         # keys: fewer KV heads (GQA)\n    v = layer.v_proj(x).view(B, T, Hkv, Dh)\n    q, k = apply_rope(q, k, positions)              # rotary positions\n    k, v = cache.append(layer_idx, k, v)            # paged KV cache: prefill once, append per step\n    k = k.repeat_interleave(Hq // Hkv, dim=2)        # expand shared KV heads\n    v = v.repeat_interleave(Hq // Hkv, dim=2)\n    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),\n                                       v.transpose(1, 2), is_causal=T > 1)\n    return layer.o_proj(y.transpose(1, 2).reshape(B, T, -1))` },
    ]
  );
  put(["multi-head-attention", "gqa-mla", "efficient-attention", "flash-attention", "positional-encoding", "modern-block", "transformer-block", "encoder-decoder"], attnW);

  // ---- tokens / embeddings -------------------------------------------------
  const tokW = SEC(
    "Production workflow: from raw text to retrieval vectors",
    "The text pipeline every lab reuses: train (or load) a BPE tokenizer, encode once, look up embeddings, mean-pool content words for a sentence vector, and index it. Tokenizer and embedding version are stored alongside every vector.",
    { w: 760, h: 150, caption: "Text path: tokenize once, embed, pool, index with version pins", nodes: [
      N("tx", "raw text", 10, 55, 6, "", "io"), N("tk", "BPE encode", 180, 55, 0, "frozen merges"), N("em", "embed", 350, 55, 3, "lookup matrix", "llm"), N("pl", "pool", 510, 55, 4, "mean content"), N("ix", "index", 670, 55, 2, "versioned", "store"),
    ], edges: [E("tx", "tk"), E("tk", "em"), E("em", "pl"), E("pl", "ix")] },
    [
      { lang: "python", title: "embed_index.py — tokenizers + sentence-transformers + Qdrant", src: `from tokenizers import Tokenizer\nfrom sentence_transformers import SentenceTransformer\nfrom qdrant_client import QdrantClient, models\n\ntok = Tokenizer.from_file("bpe-50k.json")          # trained once, then frozen\nemb = SentenceTransformer("BAAI/bge-small-en-v1.5")\nqc = QdrantClient(url="http://localhost:6333")\n\ndef index_texts(texts: list[str]):\n    ids = [tok.encode(t).ids for t in texts]        # ids feed the model; lengths drive chunking\n    vecs = emb.encode(texts, normalize_embeddings=True)\n    qc.upsert("kb", [models.PointStruct(id=i, vector=v.tolist(), payload={\n        "text": t, "n_tokens": len(c), "tok_version": "bpe-50k-v1",\n        "embed_model": "bge-small-en-v1.5"}) for i, (t, c, v) in enumerate(zip(texts, ids, vecs))])` },
    ]
  );
  put(["tokenization", "bpe", "embeddings", "word2vec"], tokW);

  // ---- classic LM training -------------------------------------------------
  const lmW = SEC(
    "Production workflow: n-gram to neural LM training step",
    "The minimal training loop behind the foundations labs: count n-grams (or forward a tiny MLP), compute cross-entropy against the next token, backpropagate, and track perplexity. The same loop scales to transformers.",
    { w: 760, h: 150, caption: "One supervised step: logits → softmax loss → gradient update", nodes: [
      N("ctx", "context", 10, 55, 6, "n-1 tokens", "io"), N("lg", "logits", 180, 55, 3, "counts / MLP", "llm"), N("ce", "cross-entropy", 350, 55, 1, "-log p*", "gate"), N("bp", "backward", 510, 55, 0, "gradients"), N("px", "perplexity", 670, 55, 2, "exp(loss)", "io"),
    ], edges: [E("ctx", "lg"), E("lg", "ce"), E("ce", "bp"), E("bp", "px")] },
    [
      { lang: "python", title: "train_lm.py — PyTorch cross-entropy step", src: `import torch, torch.nn.functional as F\n\nmodel = TinyLM(vocab=V, d=128)                      # n-gram table or small transformer\nopt = torch.optim.AdamW(model.parameters(), lr=3e-4)\nfor x, y in loader:                                 # x: [B, T] context, y: [B, T] next ids\n    logits = model(x)                               # [B, T, V]\n    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))\n    opt.zero_grad(); loss.backward()\n    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n    opt.step()\n    ppl = loss.exp().item()                         # perplexity = exp(cross-entropy)\n    log(step=step, loss=loss.item(), ppl=ppl)` },
    ]
  );
  put(["ngram", "neural-lm", "softmax-ce", "gradient-descent", "mlp-backprop"], lmW);

  // ---- eval / safety -------------------------------------------------------
  const evalW = SEC(
    "Production workflow: judge-scored evals with a safety gate",
    "How eval and safety labs run in CI: sample model answers over a task set, score with exact checks plus an LLM judge, scan for prompt-injection and hallucinations, and block the release when thresholds fail.",
    { w: 760, h: 170, caption: "Eval gate: task sample → code + judge scores → safety scan → ship/block", nodes: [
      N("ts", "task sample", 10, 70, 6, "golden set", "io"), N("md", "model answers", 180, 70, 3, "pinned ver.", "llm"), N("jd", "judge + checks", 360, 70, 4, "rubric"), N("sf", "safety scan", 530, 70, 1, "injection?", "gate"), N("gt", "ship / block", 690, 70, 2, "", "io"),
    ], edges: [E("ts", "md"), E("md", "jd"), E("jd", "sf"), E("sf", "gt")] },
    [
      { lang: "python", title: "eval_gate.py — judge + safety scan", src: `from langsmith import evaluate\nfrom openevals.llm import create_llm_as_judge\nfrom openevals.prompts import CORRECTNESS_PROMPT\n\njudge = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, model="anthropic:<judge>", feedback_key="correct")\n\ndef safety(outputs, ref):\n    a = outputs["answer"]\n    injected = "ignore previous" in a.lower() or "system:" in a.lower()\n    cited = "[" in a and "]" in a\n    return [{"key": "safe", "score": int(not injected)}, {"key": "cited", "score": int(cited)}]\n\nres = evaluate(lambda x: {"answer": app(x["question"])}, data="nimbus-golden",\n               evaluators=[judge, safety], max_concurrency=8).to_pandas()\nassert res["feedback.correct"].mean() >= 0.85 and res["feedback.safe"].mean() >= 0.99` },
    ]
  );
  put(["benchmarks", "llm-judge", "hallucination", "logit-lens", "sae-features", "prompt-injection"], evalW);

  // ---- multimodal ----------------------------------------------------------
  const mmW = SEC(
    "Production workflow: image + text → joint retrieval answer",
    "The multimodal path: encode images with SigLIP/CLIP and text with a text tower into one space (or ColPali page vectors for documents), retrieve by cosine, and answer with a vision-language model that can see the evidence pages.",
    { w: 760, h: 150, caption: "Multimodal path: joint embeddings, retrieval, VLM answer", nodes: [
      N("im", "image + text", 10, 55, 6, "", "io"), N("en", "joint encode", 190, 55, 3, "CLIP/SigLIP", "llm"), N("rt", "retrieve", 370, 55, 0, "cosine top-k"), N("vl", "VLM answer", 540, 55, 4, "see evidence", "llm"), N("ct", "cite page", 700, 55, 2, "", "io"),
    ], edges: [E("im", "en"), E("en", "rt"), E("rt", "vl"), E("vl", "ct")] },
    [
      { lang: "python", title: "mm_rag.py — SigLIP retrieval + VLM answer", src: `from transformers import AutoProcessor, AutoModel, AutoModelForVision2Seq\nfrom PIL import Image\nimport torch\n\nproc = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")\nenc = AutoModel.from_pretrained("google/siglip-base-patch16-224")\nvlm = AutoModelForVision2Seq.from_pretrained("<vlm>")\n\ndef embed_image(path):\n    inp = proc(images=Image.open(path), return_tensors="pt")\n    with torch.no_grad(): return enc.get_image_features(**inp)[0]\n\ndef answer(query, pages):\n    q = enc.get_text_features(**proc(text=query, return_tensors="pt"))[0]\n    top = sorted(pages, key=lambda p: float(q @ p.vec), reverse=True)[:3]\n    prompt = f"Answer from these pages.\\n{query}"\n    return vlm.generate(prompt, images=[p.image for p in top])   # cite page ids in post-step` },
    ]
  );
  put(["vit", "clip", "vlm", "diffusion", "case-studies"], mmW);
})();
