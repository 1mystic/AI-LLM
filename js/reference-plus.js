// Reference-page upgrades: deep-dive sections (comparisons, ingestion guide, industry
// workflows with diagrams and syntax-highlighted code) attached to existing labs.
(() => {
  const add = (id, sections) => { const X = window.MLExtras[id] || (window.MLExtras[id] = {}); X.deep = (X.deep || []).concat(sections); };
  const N = (id, label, x, y, c, sub, kind, w) => ({ id, label, x, y, c, sub, kind, w });
  const E = (from, to, label, extra = {}) => ({ from, to, label, ...extra });

  // =====================================================================
  // RAG: types compared
  // =====================================================================
  const RAG_TYPES = {
    title: "Types of RAG compared (2026)", slug: "rag-types",
    blocks: [
      "“RAG” now names a family of architectures. They differ in what they retrieve from, how many times they retrieve, and who decides (code or the model). Most production systems start at advanced RAG and add one other pattern where evals show a specific failure.",
      { table: { headers: ["Type", "How it works", "Best for", "Cost / latency", "Typical failure", "Common tooling"], rows: [
        ["<b>Naive (vanilla) RAG</b>", "Embed query → top-k vector search → stuff chunks into the prompt", "FAQs, small clean corpora, prototypes", "Lowest: 1 embed + 1 search + 1 LLM call", "Misses exact identifiers; distractor chunks; no abstention", "any vector DB, LangChain/LlamaIndex quick-starts"],
        ["<b>Advanced RAG</b>", "Query rewriting, hybrid BM25 + dense with RRF, cross-encoder reranking, contextual chunks, citations", "The production default", "+ reranker (tens of ms) + optional rewrite call", "Still single-shot: weak on multi-hop questions", "Elasticsearch/OpenSearch, Qdrant, Weaviate, Vespa; Cohere/BGE/Jina rerankers"],
        ["<b>Modular / routed RAG</b>", "A router sends each query to the right source: docs index, SQL, web, API, or no retrieval", "Heterogeneous sources", "+ 1 small routing call", "Misrouting; overlapping source descriptions", "LlamaIndex RouterQueryEngine, LangGraph conditional edges"],
        ["<b>Structured RAG</b> (text-to-SQL / Cypher)", "LLM writes a query against a database or knowledge graph; results are verbalised", "Numbers, aggregates, joins, “how many / which”", "DB query time; extra validation", "Wrong joins, hallucinated columns, injection; needs schema docs and read-only roles", "Vanna, LangChain SQL toolkits, Neo4j GraphRAG"],
        ["<b>GraphRAG</b>", "LLM extracts entities/relations; community detection and summaries; local (graph walk) and global (map-reduce) search", "Multi-hop facts across documents; “what are the themes?”", "Heavy indexing (LLM call per chunk), moderate queries", "Extraction errors, graph staleness, cost of re-indexing", "Microsoft GraphRAG, LightRAG, Neo4j"],
        ["<b>Agentic RAG</b>", "An agent plans sub-questions, retrieves iteratively, judges sufficiency, and stops when it can answer", "Research and complex questions", "Several LLM calls; variable latency", "Loops, cost blow-ups, over-retrieval", "LangGraph, LlamaIndex Workflows, agent SDKs"],
        ["<b>Corrective / Self-RAG</b>", "Grade retrieved chunks; if weak, rewrite the query or fall back to web search; optionally critique the answer", "Noisy or incomplete corpora", "+ grader calls per query", "Grader false negatives discard good context", "CRAG / Self-RAG recipes in LangGraph"],
        ["<b>Multimodal RAG</b>", "Retrieve images, tables, page images, audio/video segments (ColPali, CLIP/SigLIP embeddings, transcripts) and answer with a VLM", "PDFs with tables/charts, slides, manuals, video archives", "Large indexes (multi-vector per page); VLM inference", "OCR errors, modality gaps, tables flattened into text", "ColPali/ColQwen, Docling, Unstructured, Whisper-class ASR"],
        ["<b>Long-context / CAG</b>", "Put the whole knowledge base in context and reuse its KV / prompt cache", "Small, stable, hot knowledge", "Per-query attention over everything (cached discount)", "Context-length limit; long-context quality drop", "provider prompt caching, vLLM prefix caching"],
        ["<b>Memory-augmented RAG</b>", "Retrieve from user/session memory (facts, past episodes) alongside documents", "Assistants and personalisation", "Small", "Stale or wrong memories, privacy", "agent memory stores, LangGraph store, Mem0-style services"],
        ["<b>Permission-aware / federated RAG</b>", "Query several tenant- or ACL-scoped indexes and filter by the user's entitlements at retrieval time", "Enterprise search", "Filter cost; fan-out", "Data leakage if ACLs are wrong or applied after generation", "metadata filters in vector DBs, enterprise search connectors"],
      ] } },
      { branch: { q: "Which RAG pattern should I start with?", arms: [
        { when: "facts are in documents and questions are single-hop", then: "advanced RAG", note: "hybrid + rerank + citations", accent: "green" },
        { when: "answers need counting, filtering or joins", then: "structured RAG", note: "text-to-SQL with read-only access" },
        { when: "answers span several documents or need planning", then: "agentic or GraphRAG", note: "budget the loop; evaluate multi-hop" },
        { when: "documents are visually rich (tables, charts, scans)", then: "multimodal RAG", note: "page-image retrieval + VLM", accent: "red" },
      ] } },
      { h: "Reference architecture (October 2026)" },
      { diagram: { w: 780, h: 300, caption: "Typical advanced/agentic RAG system: an offline ingestion path and an online query path sharing one governed index", groups: [{ label: "offline: ingestion", x: 8, y: 8, w: 300, h: 284, c: 0 }, { label: "online: query", x: 322, y: 8, w: 450, h: 284, c: 3 }], nodes: [
        N("src", "sources", 30, 36, 6, "docs · DB · web · media", "io"), N("parse", "parse + normalise", 30, 96, 0, "layout, OCR, ASR"), N("enrich", "enrich + chunk", 30, 156, 0, "captions, context, metadata"), N("embed", "embed", 30, 216, 0, "dense · sparse · image"),
        N("idx", "governed index", 180, 216, 4, "vectors + BM25 + ACL", "store", 118),
        N("q", "user query", 344, 36, 6, "", "io"), N("route", "rewrite / route", 344, 96, 3, "small LLM", "llm"), N("ret", "hybrid retrieve", 344, 156, 2, "RRF + ACL filter"), N("rr", "rerank", 344, 216, 2, "cross-encoder"),
        N("gen", "generate + cite", 560, 156, 3, "LLM", "llm"), N("chk", "enough evidence?", 560, 96, 1, "grader", "gate"), N("ans", "answer / abstain", 560, 216, 6, "", "io"), N("sql", "SQL / tools", 560, 36, 5, "structured data"),
      ], edges: [E("src", "parse"), E("parse", "enrich"), E("enrich", "embed"), E("embed", "idx"), E("q", "route"), E("route", "ret"), E("route", "sql", "numbers"), E("idx", "ret", "", { bend: -10 }), E("ret", "rr"), E("rr", "gen"), E("gen", "chk"), E("chk", "route", "no: re-query", { dash: true, bend: -30 }), E("gen", "ans"), E("sql", "gen", "", { dash: true })] } },
      { code: { lang: "python", title: "Routed RAG: choose between documents, SQL and 'no retrieval' per query", src: `from typing import Literal
from pydantic import BaseModel

class Route(BaseModel):
    source: Literal["docs", "sql", "none"]
    reason: str

ROUTER = """Pick the source for the user's question.
docs: policies, how-to, troubleshooting text.  sql: counts, totals, order/customer records.
none: greetings or general knowledge that needs no company data."""

def answer(question: str, user) -> str:
    route = llm.with_structured_output(Route).invoke([("system", ROUTER), ("user", question)])
    if route.source == "sql":
        sql = text_to_sql(question, schema=SCHEMA_DOCS)            # read-only role, validated
        rows = run_readonly(sql, limit=200)
        return llm.invoke(f"Answer from these rows, cite the query.\\nSQL: {sql}\\nRows: {rows}\\nQ: {question}").content
    if route.source == "docs":
        chunks = rerank(question, hybrid_search(question, k=50, acl=user.groups))[:6]
        if not chunks or chunks[0].score < 0.2:
            return "I couldn't find this in the knowledge base."      # abstain path
        ctx = "\\n\\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)
        return llm.invoke(f"Answer only from context and cite [ids].\\n{ctx}\\n\\nQ: {question}").content
    return llm.invoke(question).content`, note: "The router is a cheap structured-output call; log its decision so misroutes show up in traces." } },
    ],
  };

  // =====================================================================
  // RAG: unified multimodal ingestion
  // =====================================================================
  const INGEST = {
    title: "Ingesting many media types into one RAG index", slug: "ingestion",
    blocks: [
      "Retrieval quality is decided at ingestion. The goal is one <b>canonical element schema</b> for every source and media type, so retrieval, filtering, permissions and citations work the same whether the answer lives in a PDF table, a slide, a call recording or a database row. Each element keeps its provenance, its modality, its access-control list and one or more representations (text, sparse terms, image or page embeddings).",
      { lanes: [
        { name: "Connect & sync", items: ["connectors per source (drives, wikis, tickets, DBs, buckets)", "incremental sync via change feeds or webhooks", "content hash per file to skip unchanged items", "capture ACLs and ownership at the source"] },
        { name: "Parse by modality", items: ["layout-aware PDF/DOCX parsing (headings, tables, reading order)", "OCR or VLM-OCR for scans", "ASR + speaker diarisation for audio", "shot detection + keyframes for video", "boilerplate removal for HTML", "AST splitting for code"] },
        { name: "Normalise", items: ["map everything to Element {type, text, page/ts, bbox, heading path}", "tables as Markdown/HTML plus a structured copy", "language detection, PII redaction", "deduplicate (exact hash, MinHash for near-dupes)"] },
        { name: "Enrich", items: ["VLM captions for images, charts and diagrams", "table and section summaries", "contextual prefix per chunk", "entities, keywords, dates for filters"], accent: "green" },
        { name: "Chunk", items: ["structure-aware per type: sections, slides, table row groups, transcript windows on speaker turns, functions", "keep parent/child links for context expansion"] },
        { name: "Embed & index", items: ["dense text embedding + sparse/BM25", "image or page embeddings (CLIP/SigLIP, ColPali multi-vector)", "named vectors per element in one collection", "store embedding model + version for re-embedding"] },
        { name: "Govern", items: ["ACL filters enforced at query time", "tombstones and hard deletes", "freshness timestamps", "lineage back to the source file"], accent: "red" },
      ] },
      { h: "Per-source playbook" },
      { table: { headers: ["Source / media", "Parse with", "Retrieval unit", "Representations indexed", "Key metadata"], rows: [
        ["Born-digital PDF, DOCX, HTML pages", "layout parsers (Docling, Unstructured, LlamaParse, PyMuPDF); trafilatura for web", "heading-bounded section, 300-800 tokens", "text dense + BM25 + contextual prefix", "doc_id, page, heading path, bbox, URL, crawl date"],
        ["Scanned PDFs, photos of documents", "OCR (Tesseract or cloud OCR) or VLM-based OCR", "page or region", "OCR text + page-image embedding (ColPali-style)", "page, OCR confidence"],
        ["Tables and spreadsheets", "table extraction; keep cells, headers and units", "table or row group + generated summary", "summary embedding for search; rows in a SQL store for numeric questions", "table_id, columns, units, sheet"],
        ["Slide decks", "per-slide text + rendered slide image + speaker notes", "one slide", "text + slide-image embedding", "deck, slide number"],
        ["Images, charts, diagrams", "VLM caption + OCR of labels", "one image or figure", "caption text + image embedding (CLIP/SigLIP)", "parent document, figure number, alt text"],
        ["Audio (calls, meetings, podcasts)", "ASR (Whisper-class) + diarisation", "30-90 s window aligned to speaker turns", "transcript text (+ optional audio embedding)", "start/end timestamps, speaker, call id"],
        ["Video", "ASR + shot/scene detection + keyframe captions", "scene or segment", "transcript + keyframe captions/embeddings", "timestamps, shot id"],
        ["Code repositories", "tree-sitter / AST splitting", "function, class or file section", "code embedding + BM25 over identifiers", "repo, path, symbol, commit"],
        ["Databases and APIs", "keep in place; describe schemas; optionally verbalise key rows", "row/entity, or none (query live)", "embedded schema descriptions for routing", "table, freshness, owner"],
        ["Email, tickets, chat", "thread reconstruction, quote and signature stripping", "message or whole thread", "text dense + BM25", "participants, date, labels, ACL"],
      ] } },
      { diagram: { w: 780, h: 290, caption: "Unified ingestion: modality-specific parsers converge on one element schema, then shared enrichment, chunking, embedding and a governed index", nodes: [
        N("pdf", "PDF / DOCX / HTML", 10, 20, 0, "layout parser"), N("scan", "scans / images", 10, 72, 1, "OCR · VLM"), N("tab", "tables / sheets", 10, 124, 4, "table extractor"), N("aud", "audio / video", 10, 176, 5, "ASR · keyframes"), N("code", "code / DBs / tickets", 10, 228, 2, "AST · schema · threads"),
        N("norm", "Element schema", 215, 124, 3, "type · text · loc · ACL", "llm", 150),
        N("enr", "enrich", 390, 64, 4, "captions · context"), N("chk", "chunk", 390, 124, 4, "structure-aware"), N("emb", "embed", 390, 184, 4, "dense · sparse · image"),
        N("vdb", "vector + BM25", 590, 64, 2, "named vectors", "store"), N("sqlx", "SQL / tables", 590, 124, 2, "numeric facts", "store"), N("obj", "object store", 590, 184, 2, "originals, page images", "store"), N("acl", "ACL + lineage", 590, 244, 1, "enforced at query", "gate"),
      ], edges: [E("pdf", "norm"), E("scan", "norm"), E("tab", "norm"), E("aud", "norm"), E("code", "norm"), E("norm", "enr"), E("enr", "chk"), E("chk", "emb"), E("emb", "vdb"), E("norm", "sqlx", "table copy", { bend: 18 }), E("norm", "obj", "", { bend: 30, dash: true }), E("emb", "acl", "", { dash: true })] } },
      { callout: { tone: "red", title: "Ingestion rules that prevent the classic incidents", text: "Attach ACLs at ingestion and filter at retrieval, never after generation. Key upserts by (source_id, chunk_hash) so re-runs are idempotent. Write tombstones when sources are deleted. Store the embedding model and version on every vector so you can re-embed safely. Keep page/timestamp locations so citations can deep-link." } },
      { h: "Implementation" },
      { codes: [
        { lang: "python", title: "1 · Canonical element and chunk schema", src: `from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

Modality = Literal["text", "table", "image", "slide", "audio", "video", "code", "record"]

class Element(BaseModel):
    source_id: str                      # stable id of the file / row / message
    source_uri: str                     # where a citation should link
    modality: Modality
    text: str                           # extracted, transcribed or captioned text
    heading_path: list[str] = []        # ["Manual", "Battery", "Charging"]
    page: int | None = None
    t_start: float | None = None        # seconds, for audio/video
    t_end: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    image_ref: str | None = None        # object-store key of a page/frame/figure image
    acl: list[str] = Field(default_factory=list)   # groups allowed to read
    lang: str = "en"
    updated_at: datetime

class Chunk(BaseModel):
    chunk_id: str                       # hash(source_id, text, model_version)
    elements: list[Element]
    text: str                           # what goes to BM25 / text embedding
    context_prefix: str = ""            # "From the NB-410T spec sheet, section Range: ..."
    parent_id: str | None = None        # for parent-document expansion
    embed_model: str = "text-embed-v3@2026-06"` },
        { lang: "python", title: "2 · Modality router: parse anything into Elements", src: `import hashlib, mimetypes
from docling.document_converter import DocumentConverter      # layout-aware PDF/DOCX/PPTX/HTML
import whisper                                                 # any Whisper-class ASR works

converter = DocumentConverter()
asr = whisper.load_model("small")

def parse(path: str, acl: list[str]) -> list[Element]:
    mime = mimetypes.guess_type(path)[0] or ""
    if mime.startswith("audio") or mime.startswith("video"):
        out = asr.transcribe(path)
        return [Element(source_id=sha(path), source_uri=path, modality="audio", text=s["text"],
                        t_start=s["start"], t_end=s["end"], acl=acl, updated_at=now())
                for s in merge_segments(out["segments"], target_s=60)]          # ~60 s windows
    if mime.startswith("image"):
        cap = vlm_caption(path, prompt="Describe this figure. Transcribe all labels and numbers.")
        return [Element(source_id=sha(path), source_uri=path, modality="image", text=cap,
                        image_ref=upload(path), acl=acl, updated_at=now())]
    doc = converter.convert(path).document                                      # PDF, DOCX, PPTX, HTML
    els = []
    for item, heading_path, page in walk_items(doc):                            # your walker over doc items
        if item.label == "table":
            els.append(Element(source_id=sha(path), source_uri=f"{path}#page={page}", modality="table",
                               text=item.export_to_markdown(), heading_path=heading_path, page=page,
                               acl=acl, updated_at=now()))
            save_table_rows(item, table_id=f"{sha(path)}:{page}")               # numeric copy for text-to-SQL
        elif item.label == "picture":
            els.append(Element(source_id=sha(path), source_uri=f"{path}#page={page}", modality="image",
                               text=vlm_caption(render(item)), heading_path=heading_path, page=page,
                               image_ref=upload(render(item)), acl=acl, updated_at=now()))
        else:
            els.append(Element(source_id=sha(path), source_uri=f"{path}#page={page}", modality="text",
                               text=item.text, heading_path=heading_path, page=page, acl=acl, updated_at=now()))
    return els

def sha(s: str) -> str: return hashlib.sha256(s.encode()).hexdigest()[:16]`, note: "walk_items, merge_segments, vlm_caption, upload and render are small helpers you write around your parser, ASR and VLM of choice." },
        { lang: "python", title: "3 · One collection, several named vectors, hybrid query with ACL filter (Qdrant)", src: `from qdrant_client import QdrantClient, models

qc = QdrantClient(url="http://localhost:6333")
qc.create_collection(
    "kb",
    vectors_config={
        "text":  models.VectorParams(size=1024, distance=models.Distance.COSINE),
        "image": models.VectorParams(size=768,  distance=models.Distance.COSINE),
    },
    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
)

def upsert(chunk: Chunk):
    vecs = {"text": embed_text(chunk.context_prefix + chunk.text), "bm25": sparse(chunk.text)}
    if (img := chunk.elements[0].image_ref):
        vecs["image"] = embed_image(img)                       # CLIP/SigLIP-family encoder
    qc.upsert("kb", [models.PointStruct(id=chunk.chunk_id, vector=vecs, payload={
        "text": chunk.text, "acl": chunk.elements[0].acl, "modality": chunk.elements[0].modality,
        "uri": chunk.elements[0].source_uri, "embed_model": chunk.embed_model})])

def search(query: str, groups: list[str], k: int = 10):
    acl = models.Filter(must=[models.FieldCondition(key="acl", match=models.MatchAny(any=groups))])
    return qc.query_points(
        "kb",
        prefetch=[
            models.Prefetch(query=embed_text(query), using="text", limit=50, filter=acl),
            models.Prefetch(query=sparse(query), using="bm25", limit=50, filter=acl),
            models.Prefetch(query=embed_text_for_image_space(query), using="image", limit=20, filter=acl),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),    # reciprocal rank fusion
        limit=k,
    ).points` },
        { lang: "python", title: "4 · Incremental sync: idempotent upserts and deletions", src: `def sync(source):
    seen = set()
    for item in source.changed_since(state.last_sync(source.name)):     # change feed / webhook backlog
        if item.deleted:
            qc.delete("kb", points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="source_id", match=models.MatchValue(value=item.id))])))
            continue
        content_hash = item.content_hash()
        if state.hash(item.id) == content_hash:
            continue                                                       # unchanged: skip parse + embed
        chunks = chunk(parse(item.path, acl=item.acl))
        old = state.chunk_ids(item.id)
        for c in chunks: upsert(c); seen.add(c.chunk_id)
        stale = old - seen
        if stale: qc.delete("kb", points_selector=models.PointIdsList(points=list(stale)))
        state.save(item.id, content_hash, {c.chunk_id for c in chunks})
    state.mark_synced(source.name)` },
      ] },
    ],
  };
  add("rag-pipeline", [RAG_TYPES, INGEST]);
  add("advanced-rag", [RAG_TYPES]);
  add("chunking", [INGEST]);

  // =====================================================================
  // Frameworks: industry workflows (diagram → code) + cookbook
  // =====================================================================
  const wf = (title, text, diagram, codes) => [{ h: title }, text, { diagram }, ...(codes.length > 1 ? [{ codes }] : [{ code: codes[0] }])];
  const VER = "API shapes follow the v1.x releases current in October 2026; pin versions and check the docs before copying.";

  // ---------------- LangChain
  add("langchain", [
    { title: "Common LangChain workflows (October 2026), with code", slug: "workflows", blocks: [
      VER,
      ...wf("1 · RAG chain with citations", "Retriever fills the prompt; structured output forces the model to return the ids it used, so citations are checkable in code.",
        { w: 720, h: 120, nodes: [N("q", "question", 10, 40, 6, "", "io"), N("r", "retriever", 150, 40, 0, "k = 6"), N("p", "prompt", 290, 40, 4, "context + rules"), N("m", "chat model", 430, 40, 3, "structured output", "llm"), N("o", "answer + cited ids", 580, 40, 2, "validated", "io", 130)], edges: [E("q", "r"), E("r", "p"), E("p", "m"), E("m", "o")] },
        [{ lang: "python", title: "rag_chain.py", src: `from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.runnables import RunnablePassthrough

class Answer(BaseModel):
    answer: str
    cited_ids: list[str] = Field(description="ids of the passages actually used")

model = init_chat_model("anthropic:<model>", temperature=0)
store = InMemoryVectorStore.from_documents(docs, embedding=embeddings)     # any embeddings class
retriever = store.as_retriever(search_kwargs={"k": 6})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the passages. Cite their ids. Say you don't know if unsupported.\\n\\n{context}"),
    ("user", "{question}"),
])
fmt = lambda ds: "\\n\\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in ds)

chain = {"context": retriever | fmt, "question": RunnablePassthrough()} | prompt | model.with_structured_output(Answer)
out = chain.invoke("What does error E07 mean?")
assert set(out.cited_ids) <= {d.metadata["id"] for d in retriever.invoke("What does error E07 mean?")}` }]),
      ...wf("2 · Tool-calling agent with middleware (human approval + summarisation)", "create_agent runs the tool loop on LangGraph. Middleware intercepts the loop: pause before risky tools for approval, and summarise old turns when the context grows.",
        { w: 720, h: 150, nodes: [N("u", "user", 10, 55, 6, "", "io"), N("a", "agent loop", 160, 55, 3, "create_agent", "llm"), N("mw", "middleware", 160, 0, 4, "summarise · HITL"), N("t", "tools", 330, 55, 0, "lookup · refund"), N("h", "human approval", 330, 110, 1, "for refund", "gate"), N("o", "reply", 520, 55, 2, "", "io")], edges: [E("u", "a"), E("mw", "a", "", { dash: true }), E("a", "t", "call"), E("t", "a", "result", { bend: 14 }), E("a", "h", "risky", { dash: true }), E("a", "o")] },
        [{ lang: "python", title: "support_agent.py", src: `from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, SummarizationMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

@tool
def get_order(order_id: str) -> dict:
    """Look up an order by id (format NB-12345)."""
    return orders.get(order_id)

@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order. Requires human approval."""
    return payments.refund(order_id, amount)

agent = create_agent(
    model="anthropic:<model>",
    tools=[get_order, issue_refund],
    system_prompt="You are Nimbus support. Verify the order before any refund.",
    middleware=[
        SummarizationMiddleware(model="anthropic:<small-model>", max_tokens_before_summary=8000),
        HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True}),
    ],
    checkpointer=InMemorySaver(),                 # needed to pause and resume
)
cfg = {"configurable": {"thread_id": "ticket-981"}}
res = agent.invoke({"messages": [{"role": "user", "content": "Refund NB-58213, it arrived broken"}]}, cfg)
# ...a reviewer inspects res["__interrupt__"], then:
agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)` }]),
      ...wf("3 · Extraction pipeline with validation and fallbacks", "Batch documents through a structured-output chain; retry on validation errors and fall back to a second provider on outages.",
        { w: 720, h: 120, nodes: [N("d", "documents", 10, 40, 6, "", "io"), N("e", "extract", 150, 40, 3, "with_structured_output", "llm"), N("v", "validate", 330, 40, 1, "Pydantic + rules", "gate"), N("f", "fallback model", 330, 90, 5, "with_fallbacks"), N("s", "store rows", 510, 40, 2, "", "store")], edges: [E("d", "e"), E("e", "v"), E("v", "s"), E("e", "f", "on error", { dash: true })] },
        [{ lang: "python", title: "extract.py", src: `from pydantic import BaseModel, field_validator
from langchain.chat_models import init_chat_model

class Invoice(BaseModel):
    invoice_no: str
    total_inr: float
    gst_included: bool
    @field_validator("total_inr")
    def positive(cls, v):
        if v <= 0: raise ValueError("total must be positive")
        return v

primary = init_chat_model("anthropic:<model>", temperature=0).with_structured_output(Invoice)
backup  = init_chat_model("openai:<model>", temperature=0).with_structured_output(Invoice)
extract = primary.with_retry(stop_after_attempt=2).with_fallbacks([backup])

results = extract.batch([f"Extract the invoice fields:\\n{t}" for t in texts], config={"max_concurrency": 8})` }]),
    ] },
    { title: "LangChain code cookbook", slug: "cookbook", blocks: [
      { codes: [
        { lang: "bash", title: "Install (core + one provider + vector store)", src: `pip install -U langchain langchain-anthropic langchain-openai langgraph langsmith
export ANTHROPIC_API_KEY=...  LANGSMITH_TRACING=true  LANGSMITH_API_KEY=...` },
        { lang: "python", title: "Streaming tokens and agent progress", src: `for chunk in model.stream("Explain RRF in two sentences"):
    print(chunk.content, end="", flush=True)

for step in agent.stream({"messages": [{"role": "user", "content": "Where is NB-58213?"}]}, stream_mode="updates"):
    print(step)                        # one dict per node update: model call, tool result, ...` },
        { lang: "python", title: "Swap providers without touching the chain", src: `fast  = init_chat_model("openai:<small-model>")
smart = init_chat_model("anthropic:<large-model>")
route = lambda x: smart if len(x["question"]) > 400 or "why" in x["question"].lower() else fast
chain = prompt | RunnableLambda(lambda x: route(x).invoke(prompt.invoke(x)))` },
        { lang: "python", title: "Unit-test a chain with a fake model", src: `from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

fake = GenericFakeChatModel(messages=iter([AIMessage(content="E07 means motor over-temperature [D7].")]))
chain = prompt | fake
assert "[D7]" in chain.invoke({"context": "...", "question": "E07?"}).content` },
      ] },
    ] },
  ]);

  // ---------------- LangGraph
  add("langgraph", [
    { title: "Common LangGraph workflows (October 2026), with code", slug: "workflows", blocks: [
      VER,
      ...wf("1 · Corrective (agentic) RAG graph", "Retrieve, grade the evidence, rewrite and retry when it's weak, then generate. A bounded loop with explicit state: the most common production LangGraph shape after the plain tool loop.",
        { w: 740, h: 170, nodes: [N("s", "START", 10, 70, 6, "", "io", 70), N("r", "retrieve", 110, 70, 0, "hybrid + rerank"), N("g", "grade docs", 270, 70, 1, "relevant?", "gate"), N("w", "rewrite query", 270, 135, 4, "attempts < 2", "llm"), N("gen", "generate", 440, 70, 3, "with citations", "llm"), N("x", "END", 600, 70, 6, "", "io", 70), N("ab", "abstain", 440, 135, 2, "no evidence")], edges: [E("s", "r"), E("r", "g"), E("g", "gen", "yes"), E("g", "w", "no"), E("w", "r", "", { bend: 20 }), E("gen", "x"), E("g", "ab", "give up", { dash: true }), E("ab", "x", "", { dash: true })] },
        [{ lang: "python", title: "crag_graph.py", src: `from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

class S(TypedDict):
    question: str
    query: str
    docs: list
    attempts: int
    answer: str

def retrieve(s: S):
    return {"docs": rerank(s["query"], hybrid_search(s["query"], k=40))[:6]}

def grade(s: S) -> Literal["generate", "rewrite", "abstain"]:
    good = [d for d in s["docs"] if grader.invoke({"q": s["question"], "doc": d.text}).relevant]
    if good: return "generate"
    return "rewrite" if s["attempts"] < 2 else "abstain"

def rewrite(s: S):
    q = llm.invoke(f"Rewrite as a precise search query: {s['question']}").content
    return {"query": q, "attempts": s["attempts"] + 1}

def generate(s: S):
    ctx = "\\n".join(f"[{d.id}] {d.text}" for d in s["docs"])
    return {"answer": llm.invoke(f"Answer from context, cite ids.\\n{ctx}\\nQ: {s['question']}").content}

def abstain(s: S):
    return {"answer": "I couldn't find this in the documentation."}

g = StateGraph(S)
for name, fn in [("retrieve", retrieve), ("rewrite", rewrite), ("generate", generate), ("abstain", abstain)]:
    g.add_node(name, fn)
g.add_edge(START, "retrieve")
g.add_conditional_edges("retrieve", grade)          # returns the next node's name
g.add_edge("rewrite", "retrieve")
g.add_edge("generate", END); g.add_edge("abstain", END)
app = g.compile()
app.invoke({"question": "Battery not detected, what now?", "query": "Battery not detected", "attempts": 0})` }]),
      ...wf("2 · Human-in-the-loop approval with interrupt()", "Pause inside a node, persist state, let a person approve or edit, resume later (even in another process) with Command(resume=...).",
        { w: 720, h: 120, nodes: [N("a", "draft action", 10, 40, 3, "LLM proposes", "llm"), N("i", "interrupt()", 190, 40, 1, "state checkpointed", "gate"), N("h", "human", 360, 40, 6, "approve / edit / reject", "io", 150), N("x", "execute", 550, 40, 2, "Command(resume)")], edges: [E("a", "i"), E("i", "h", "payload"), E("h", "x", "resume")] },
        [{ lang: "python", title: "approval.py", src: `from langgraph.types import interrupt, Command
from langgraph.checkpoint.postgres import PostgresSaver      # durable; InMemorySaver for dev

def propose(state):
    return {"email": llm.invoke(f"Draft a reply to: {state['ticket']}").content}

def review(state):
    decision = interrupt({"draft": state["email"], "question": "Send this email?"})
    if decision["action"] == "edit":
        return {"email": decision["text"]}
    if decision["action"] == "reject":
        return Command(goto=END)
    return {}

def send(state):
    mailer.send(state["to"], state["email"])
    return {"sent": True}

builder.add_node("propose", propose); builder.add_node("review", review); builder.add_node("send", send)
builder.add_edge(START, "propose"); builder.add_edge("propose", "review"); builder.add_edge("review", "send")
with PostgresSaver.from_conn_string(DB_URL) as saver:
    graph = builder.compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "ticket-42"}}
    graph.invoke({"ticket": t, "to": addr}, cfg)                      # stops at review
    graph.invoke(Command(resume={"action": "approve"}), cfg)          # later, after a click` }]),
      ...wf("3 · Supervisor with sub-agents (agents as tools)", "A supervisor agent delegates to specialised sub-agents, each with its own tools and a clean context, and composes their answers. The 2026 default for multi-agent systems: simple to reason about and trace.",
        { w: 720, h: 170, nodes: [N("u", "user", 10, 70, 6, "", "io"), N("sup", "supervisor", 160, 70, 3, "plans + delegates", "llm"), N("r", "research agent", 380, 10, 0, "search, read"), N("d", "data agent", 380, 70, 4, "SQL, charts"), N("w", "writer agent", 380, 130, 5, "drafts report"), N("o", "final answer", 580, 70, 2, "", "io")], edges: [E("u", "sup"), E("sup", "r", "task"), E("sup", "d", "task"), E("sup", "w", "task"), E("r", "sup", "", { dash: true, bend: 18 }), E("sup", "o")] },
        [{ lang: "python", title: "supervisor.py", src: `from langchain.agents import create_agent
from langchain.tools import tool

research = create_agent("anthropic:<model>", tools=[web_search, fetch_page],
                        system_prompt="Find and summarise evidence. Return bullet points with URLs.")
data     = create_agent("anthropic:<model>", tools=[run_sql],
                        system_prompt="Answer quantitative questions with read-only SQL. Show the query.")

@tool
def ask_research(task: str) -> str:
    """Delegate a research question; returns a cited summary."""
    return research.invoke({"messages": [{"role": "user", "content": task}]})["messages"][-1].content

@tool
def ask_data(task: str) -> str:
    """Delegate a numbers question to the analytics agent."""
    return data.invoke({"messages": [{"role": "user", "content": task}]})["messages"][-1].content

supervisor = create_agent("anthropic:<model>", tools=[ask_research, ask_data],
                          system_prompt="Break the request into sub-tasks, delegate, then write the final answer.")
supervisor.invoke({"messages": [{"role": "user", "content": "Did e-bike returns rise after the July price change? Why?"}]})` }]),
      ...wf("4 · Map-reduce fan-out with Send", "Process N items in parallel branches (summaries, extractions, evaluations) and reduce the results; the number of branches is decided at run time.",
        { w: 720, h: 150, nodes: [N("s", "split", 10, 55, 6, "N documents"), N("m1", "summarise #1", 200, 0, 3, "", "llm"), N("m2", "summarise #2", 200, 55, 3, "", "llm"), N("m3", "summarise #N", 200, 110, 3, "", "llm"), N("r", "reduce", 420, 55, 4, "operator.add"), N("o", "report", 580, 55, 2, "", "io")], edges: [E("s", "m1", "Send"), E("s", "m2", "Send"), E("s", "m3", "Send"), E("m1", "r"), E("m2", "r"), E("m3", "r"), E("r", "o")] },
        [{ lang: "python", title: "map_reduce.py", src: `import operator
from typing import Annotated, TypedDict
from langgraph.types import Send

class Overall(TypedDict):
    docs: list[str]
    summaries: Annotated[list[str], operator.add]      # reducer: concatenate branch outputs
    report: str

def fan_out(state: Overall):
    return [Send("summarise", {"doc": d}) for d in state["docs"]]

def summarise(item: dict):
    return {"summaries": [llm.invoke(f"Summarise in 3 bullets:\\n{item['doc']}").content]}

def reduce(state: Overall):
    return {"report": llm.invoke("Combine into one brief:\\n" + "\\n".join(state["summaries"])).content}

g = StateGraph(Overall)
g.add_node("summarise", summarise); g.add_node("reduce", reduce)
g.add_conditional_edges(START, fan_out, ["summarise"])
g.add_edge("summarise", "reduce"); g.add_edge("reduce", END)
g.compile().invoke({"docs": tickets}, {"max_concurrency": 10})` }]),
    ] },
    { title: "LangGraph code cookbook", slug: "cookbook", blocks: [
      { codes: [
        { lang: "python", title: "Stream state updates and tokens to a UI", src: `async for mode, chunk in app.astream(inputs, cfg, stream_mode=["updates", "messages"]):
    if mode == "messages":
        token, meta = chunk; ui.append(token.content)          # LLM tokens as they arrive
    else:
        ui.status(chunk)                                         # which node just finished` },
        { lang: "python", title: "Time travel: inspect and fork from a past checkpoint", src: `history = list(app.get_state_history(cfg))           # newest first
before_tool = next(h for h in history if h.next == ("tools",))
app.update_state(before_tool.config, {"messages": [fixed_message]})   # edit the past
app.invoke(None, before_tool.config)                                  # re-run from there` },
        { lang: "python", title: "Long-term memory across threads (store)", src: `from langgraph.store.memory import InMemoryStore
store = InMemoryStore()
def remember(state, config, *, store):
    uid = config["configurable"]["user_id"]
    store.put(("prefs", uid), "units", {"value": "metric"})
    prefs = store.search(("prefs", uid))
    return {"messages": [llm.invoke(f"User prefs: {prefs}. {state['messages'][-1].content}")]}
app = builder.compile(checkpointer=saver, store=store)` },
        { lang: "python", title: "Guard the loop: recursion limit and step budget", src: `try:
    app.invoke(inputs, {"configurable": {"thread_id": "t1"}, "recursion_limit": 25})
except GraphRecursionError:
    notify("agent exceeded 25 steps; escalating to a human")` },
      ] },
    ] },
  ]);

  // ---------------- LlamaIndex
  add("llamaindex", [
    { title: "Common LlamaIndex workflows (October 2026), with code", slug: "workflows", blocks: [
      VER,
      ...wf("1 · Production ingestion pipeline", "Parse complex documents, split, extract metadata, embed and upsert into a vector store with a docstore for de-duplication, so re-runs only process changed files.",
        { w: 720, h: 120, nodes: [N("f", "files", 10, 40, 6, "PDF · PPTX · HTML", "io"), N("p", "parse", 130, 40, 0, "LlamaParse / readers"), N("t", "transformations", 290, 40, 4, "split · extract · embed"), N("d", "docstore", 470, 0, 1, "dedupe by hash", "store"), N("v", "vector store", 470, 80, 2, "upsert", "store")], edges: [E("f", "p"), E("p", "t"), E("t", "d"), E("t", "v")] },
        [{ lang: "python", title: "ingest.py", src: `from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline, DocstoreStrategy
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.extractors import TitleExtractor
from llama_index.core.storage.docstore import SimpleDocumentStore

docs = SimpleDirectoryReader("manuals/", recursive=True, filename_as_id=True).load_data()
pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=64), TitleExtractor(), embed_model],
    vector_store=vector_store,                         # Qdrant, pgvector, Pinecone, ...
    docstore=SimpleDocumentStore(),
    docstore_strategy=DocstoreStrategy.UPSERTS,        # re-ingest only changed documents
)
nodes = pipeline.run(documents=docs, show_progress=True)` }]),
      ...wf("2 · Router + sub-question query engine", "Route between indexes (manuals, policies, SQL) and decompose comparative questions into sub-questions answered by the right engine, then synthesise.",
        { w: 720, h: 150, nodes: [N("q", "question", 10, 55, 6, "", "io"), N("sq", "sub-question engine", 150, 55, 3, "decompose", "llm", 140), N("a", "manuals engine", 380, 0, 0), N("b", "policies engine", 380, 55, 4), N("c", "SQL engine", 380, 110, 5), N("s", "synthesise", 570, 55, 2, "cited answer")], edges: [E("q", "sq"), E("sq", "a"), E("sq", "b"), E("sq", "c"), E("a", "s"), E("b", "s"), E("c", "s")] },
        [{ lang: "python", title: "sub_question.py", src: `from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import SubQuestionQueryEngine

tools = [
    QueryEngineTool.from_defaults(manuals_index.as_query_engine(similarity_top_k=5),
                                  name="manuals", description="Product specs, error codes, maintenance"),
    QueryEngineTool.from_defaults(policy_index.as_query_engine(),
                                  name="policies", description="Warranty, returns, shipping, insurance"),
]
engine = SubQuestionQueryEngine.from_defaults(query_engine_tools=tools)
resp = engine.query("Compare warranty cover for the NB-220X and NB-410T motors and batteries")
for n in resp.source_nodes: print(n.node.metadata.get("file_name"), n.score)` }]),
      ...wf("3 · Event-driven Workflow with a retry loop", "Workflows are steps connected by typed events, which makes loops, branches and concurrency explicit. Here: retrieve, check, retry with a rewritten query, synthesise.",
        { w: 720, h: 150, nodes: [N("st", "StartEvent", 10, 55, 6, "", "io"), N("r", "retrieve step", 160, 55, 0, "→ RetrievedEvent"), N("c", "check step", 340, 55, 1, "enough?", "gate"), N("rw", "rewrite", 340, 115, 4, "→ QueryEvent", "llm"), N("sy", "synthesize", 520, 55, 3, "→ StopEvent", "llm")], edges: [E("st", "r"), E("r", "c"), E("c", "sy", "yes"), E("c", "rw", "no"), E("rw", "r", "", { bend: 18 })] },
        [{ lang: "python", title: "workflow.py", src: `from llama_index.core.workflow import Workflow, step, Event, StartEvent, StopEvent, Context

class QueryEvent(Event):
    query: str
class RetrievedEvent(Event):
    query: str
    nodes: list

class RAGFlow(Workflow):
    @step
    async def start(self, ctx: Context, ev: StartEvent) -> QueryEvent:
        await ctx.store.set("question", ev.query); await ctx.store.set("tries", 0)
        return QueryEvent(query=ev.query)

    @step
    async def retrieve(self, ev: QueryEvent) -> RetrievedEvent:
        return RetrievedEvent(query=ev.query, nodes=retriever.retrieve(ev.query))

    @step
    async def check(self, ctx: Context, ev: RetrievedEvent) -> QueryEvent | StopEvent:
        tries = await ctx.store.get("tries")
        if max((n.score or 0) for n in ev.nodes) < 0.5 and tries < 2:
            await ctx.store.set("tries", tries + 1)
            return QueryEvent(query=(await llm.acomplete(f"Rewrite as a search query: {ev.query}")).text)
        question = await ctx.store.get("question")
        return StopEvent(result=await synthesizer.asynthesize(question, ev.nodes))

result = await RAGFlow(timeout=60).run(query="Battery not detected after cleaning, what next?")` }]),
      ...wf("4 · Multi-agent AgentWorkflow with handoffs", "Agents with their own tools hand control to each other; the workflow keeps shared state and streams events.",
        { w: 720, h: 120, nodes: [N("u", "user", 10, 40, 6, "", "io"), N("tr", "triage agent", 150, 40, 3, "root", "llm"), N("tech", "tech agent", 340, 0, 0, "manual tools"), N("bill", "billing agent", 340, 80, 4, "orders, refunds"), N("o", "reply", 540, 40, 2, "", "io")], edges: [E("u", "tr"), E("tr", "tech", "handoff"), E("tr", "bill", "handoff"), E("tech", "o"), E("bill", "o")] },
        [{ lang: "python", title: "agents.py", src: `from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent

triage = FunctionAgent(name="triage", description="Routes support requests",
                       system_prompt="Decide whether this is technical or billing and hand off.",
                       llm=llm, tools=[], can_handoff_to=["tech", "billing"])
tech = FunctionAgent(name="tech", description="Troubleshooting with the manuals",
                     llm=llm, tools=[manuals_engine.as_tool(name="manuals", description="Nimbus manuals")])
billing = FunctionAgent(name="billing", description="Orders and refunds",
                        llm=llm, tools=[get_order, request_refund])

flow = AgentWorkflow(agents=[triage, tech, billing], root_agent="triage")
handler = flow.run(user_msg="My NB-410T shows E12 and I want a refund")
async for ev in handler.stream_events(): log(ev)
print(await handler)` }]),
    ] },
    { title: "LlamaIndex code cookbook", slug: "cookbook", blocks: [
      { codes: [
        { lang: "bash", title: "Install", src: `pip install -U llama-index llama-index-vector-stores-qdrant llama-index-llms-anthropic llama-index-embeddings-huggingface` },
        { lang: "python", title: "Global settings for models", src: `from llama_index.core import Settings
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
Settings.llm = Anthropic(model="<model>", temperature=0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")` },
        { lang: "python", title: "Hybrid retrieval + reranking postprocessor", src: `from llama_index.core.postprocessor import SentenceTransformerRerank
qe = index.as_query_engine(similarity_top_k=30, vector_store_query_mode="hybrid",   # store must support hybrid
                           node_postprocessors=[SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=5)])` },
        { lang: "python", title: "Chat engine with memory over the index", src: `chat = index.as_chat_engine(chat_mode="condense_plus_context", similarity_top_k=5)
print(chat.chat("What does E07 mean?"))
print(chat.chat("And if it keeps coming back?"))     # follow-up is condensed into a standalone query` },
      ] },
    ] },
  ]);

  // ---------------- LangSmith
  add("langsmith", [
    { title: "Common LangSmith workflows (October 2026), with code", slug: "workflows", blocks: [
      VER,
      ...wf("1 · Eval-gated releases in CI", "Every pull request runs the app over a curated dataset with code and LLM-judge evaluators; the build fails if key metrics regress against the production baseline.",
        { w: 740, h: 120, nodes: [N("pr", "pull request", 10, 40, 6, "", "io"), N("run", "evaluate()", 150, 40, 3, "dataset × app"), N("ev", "evaluators", 310, 40, 4, "code + judge"), N("cmp", "compare to baseline", 470, 40, 1, "thresholds", "gate", 150), N("m", "merge / block", 640, 40, 2, "", "io")], edges: [E("pr", "run"), E("run", "ev"), E("ev", "cmp"), E("cmp", "m")] },
        [{ lang: "python", title: "tests/eval_gate.py", src: `from langsmith import Client, evaluate
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

client = Client()
judge = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, model="anthropic:<judge-model>", feedback_key="correctness")

def cites_sources(outputs, reference_outputs):
    return {"key": "has_citation", "score": int("[" in outputs["answer"] and "]" in outputs["answer"])}

def target(inputs):
    return {"answer": rag_app(inputs["question"])}

res = evaluate(target, data="nimbus-support-golden", evaluators=[judge, cites_sources],
               experiment_prefix=f"pr-{PR_NUMBER}", max_concurrency=8)
scores = res.to_pandas()
assert scores["feedback.correctness"].mean() >= 0.85, "correctness regressed"
assert scores["feedback.has_citation"].mean() >= 0.95, "citations missing"` }]),
      ...wf("2 · Production trace → dataset flywheel", "Trace everything, collect user feedback, route low-scoring runs to an annotation queue, and promote reviewed examples into the regression dataset.",
        { w: 740, h: 150, nodes: [N("app", "production app", 10, 55, 6, "@traceable"), N("tr", "traces", 170, 55, 0, "runs + spans"), N("fb", "feedback", 170, 0, 5, "thumbs, judge"), N("q", "annotation queue", 340, 55, 1, "human review", "gate"), N("ds", "dataset", 520, 55, 4, "golden examples", "store"), N("ci", "CI evals", 520, 115, 2)], edges: [E("app", "tr"), E("fb", "tr", "", { dash: true }), E("tr", "q", "low score"), E("q", "ds", "approved"), E("ds", "ci")] },
        [{ lang: "python", title: "flywheel.py", src: `from langsmith import traceable, Client
from langsmith.wrappers import wrap_openai        # or rely on LangChain's automatic tracing

client = Client()

@traceable(run_type="chain", name="support_answer", tags=["prod"])
def support_answer(question: str, user_id: str) -> str:
    docs = retrieve(question)                      # nested @traceable functions become child spans
    return generate(question, docs)

# record user feedback against the run id (returned from your API layer)
client.create_feedback(run_id, key="user_thumbs", score=1 if thumbs_up else 0, comment=comment)

# nightly: promote reviewed failures into the golden set
for run in client.list_runs(project_name="nimbus-prod", filter='and(eq(feedback_key, "user_thumbs"), eq(feedback_score, 0))'):
    client.create_example(dataset_name="nimbus-support-golden",
                          inputs=run.inputs, outputs={"answer": reviewed_answer(run)})` }]),
      ...wf("3 · Pairwise experiment comparison", "When absolute scores are noisy, compare two experiments head to head with a pairwise judge (position-swapped) on the same examples.",
        { w: 720, h: 110, nodes: [N("a", "experiment A", 10, 10, 0, "current prompt"), N("b", "experiment B", 10, 65, 4, "new prompt"), N("j", "pairwise judge", 220, 37, 3, "swap order", "llm"), N("r", "win rate + CI", 420, 37, 2, "decide", "gate")], edges: [E("a", "j"), E("b", "j"), E("j", "r")] },
        [{ lang: "python", title: "pairwise.py", src: `from langsmith import evaluate

def prefer(inputs: dict, outputs: list[dict]) -> list[int]:
    a, b = outputs[0]["answer"], outputs[1]["answer"]
    v1 = pairwise_judge(inputs["question"], a, b)          # "A" | "B" | "tie"
    v2 = pairwise_judge(inputs["question"], b, a)          # swapped order cancels position bias
    if v1 == "A" and v2 == "B": return [1, 0]
    if v1 == "B" and v2 == "A": return [0, 1]
    return [0.5, 0.5]

evaluate(("prompt-v3-2026-10-01", "prompt-v4-2026-10-09"), evaluators=[prefer])` }]),
    ] },
    { title: "LangSmith code cookbook", slug: "cookbook", blocks: [
      { codes: [
        { lang: "bash", title: "Turn on tracing for any LangChain / LangGraph app", src: `export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...
export LANGSMITH_PROJECT=nimbus-prod` },
        { lang: "python", title: "pytest integration: tests that log to LangSmith", src: `import pytest
from langsmith import testing as t

@pytest.mark.langsmith
def test_e07_answer():
    q = "What does E07 mean?"
    t.log_inputs({"question": q})
    ans = rag_app(q)
    t.log_outputs({"answer": ans})
    assert "over-temperature" in ans.lower()` },
        { lang: "python", title: "Version prompts in the hub", src: `from langsmith import Client
client = Client()
client.push_prompt("nimbus-support-system", object=prompt)          # new commit
prod_prompt = client.pull_prompt("nimbus-support-system")             # latest (or pin a commit hash)` },
      ] },
    ] },
  ]);

  // ---------------- Loop engineering
  add("loop-engineering", [
    { title: "Loop patterns used in production (October 2026), with code", slug: "workflows", blocks: [
      "Framework-neutral sketches: the same loops can be written with any agent SDK or LangGraph.",
      ...wf("1 · Verify-until-green (coding agents)", "The agent edits, runs the checks, reads failures, and repeats until tests pass or the budget ends. The verifier, not the model, decides “done”.",
        { w: 720, h: 140, nodes: [N("t", "task", 10, 50, 6, "", "io"), N("e", "edit code", 140, 50, 3, "model", "llm"), N("r", "run tests / lint", 300, 50, 0, "sandbox"), N("v", "green?", 470, 50, 1, "", "gate"), N("d", "done + diff", 600, 50, 2, "", "io", 100), N("f", "read failures", 300, 110, 4, "truncate to 4k")], edges: [E("t", "e"), E("e", "r"), E("r", "v"), E("v", "d", "yes"), E("v", "f", "no"), E("f", "e", "", { bend: 18 })] },
        [{ lang: "python", title: "verify_loop.py", src: `def fix_until_green(task, max_iters=8, budget_usd=2.0):
    ctx = Context(task, files=relevant_files(task))
    for i in range(max_iters):
        patch = llm(ctx.render(), tools=[read_file, edit_file]).apply()
        result = sandbox.run("pytest -x -q && ruff check .", timeout=300)
        if result.ok:
            return Done(diff=repo.diff(), iterations=i + 1)
        ctx.add_observation(summarise_failure(result.output, max_chars=4000))
        if ctx.cost_usd > budget_usd or ctx.repeating(window=3):      # no progress: stop early
            break
    return Escalate(reason="tests still failing", last_output=result.output[-2000:])` }]),
      ...wf("2 · Plan → execute → reflect with a todo list", "Keep the plan as explicit state outside the context window; each turn works one item, updates the list and records progress so the loop survives compaction or restarts.",
        { w: 720, h: 120, nodes: [N("p", "plan", 10, 40, 3, "todo list", "llm"), N("x", "execute next item", 160, 40, 0, "tools"), N("u", "update state", 350, 40, 4, "progress.md", "store"), N("c", "all done?", 520, 40, 1, "", "gate")], edges: [E("p", "x"), E("x", "u"), E("u", "c"), E("c", "x", "no", { bend: -30 })] },
        [{ lang: "python", title: "plan_loop.py", src: `state = load_or_create("progress.json", default={"todo": [], "done": [], "notes": []})
if not state["todo"]:
    state["todo"] = llm_json(f"Break this into 3-8 concrete steps: {goal}")["steps"]
while state["todo"] and budget.ok():
    item = state["todo"].pop(0)
    result = run_agent_turn(goal, item, notes=state["notes"][-10:])   # small, focused context
    state["done"].append({"item": item, "result": result.summary})
    state["notes"] += result.new_facts
    if result.new_steps: state["todo"] = result.new_steps + state["todo"]
    save("progress.json", state)                                        # resumable at any point` }]),
      ...wf("3 · The outer loop: traces → evals → release", "Improve the inner loop with data: sample traces, label failures, add them to the eval suite, and gate every change on pass rates, pass^k and cost.",
        { w: 720, h: 120, nodes: [N("pr", "production runs", 10, 40, 6, "", "io"), N("tr", "traces", 160, 40, 0), N("lab", "failure labels", 290, 40, 1, "human + judge", "gate"), N("ev", "eval suite", 440, 40, 4, "", "store"), N("ch", "change + ship", 580, 40, 3, "if metrics hold")], edges: [E("pr", "tr"), E("tr", "lab"), E("lab", "ev"), E("ev", "ch"), E("ch", "pr", "", { bend: -36, dash: true })] },
        [{ lang: "python", title: "release_gate.py", src: `suite = load_suite("agent-tasks-v12")          # 300 tasks incl. last month's failures
def run_suite(agent, k=4):
    rows = []
    for task in suite:
        trials = [agent.run(task.input) for _ in range(k)]
        ok = [task.check(t.final_state) for t in trials]           # verify the environment, not the claim
        rows.append({"id": task.id, "pass1": ok[0], "pass_k_all": all(ok),
                     "cost": sum(t.cost for t in trials) / k, "steps": sum(t.steps for t in trials) / k})
    return summarise(rows)

new, base = run_suite(candidate), run_suite(production)
assert new.pass_k_all >= base.pass_k_all - 0.01 and new.cost <= base.cost * 1.15, "gate failed"` }]),
    ] },
  ]);

  // ---------------- Harness engineering
  add("harness-engineering", [
    { title: "Harness components in practice (October 2026), with code", slug: "workflows", blocks: [
      "Framework-neutral sketches of the parts every serious agent harness implements. Agent SDKs (and coding-agent CLIs) provide most of these as configuration; the shapes are the same.",
      ...wf("1 · Tool call pipeline with policy hooks", "Every tool call passes through pre-hooks (permission policy, argument validation, secret scanning) and post-hooks (formatting, truncation, audit log) before its result reaches the model.",
        { w: 740, h: 120, nodes: [N("m", "model proposes call", 10, 40, 3, "", "llm", 140), N("pre", "pre-hooks", 180, 40, 1, "allow · ask · deny", "gate"), N("run", "execute", 340, 40, 0, "sandbox, timeout"), N("post", "post-hooks", 490, 40, 4, "truncate · log"), N("back", "result → context", 625, 40, 2, "", "io")], edges: [E("m", "pre"), E("pre", "run", "allowed"), E("run", "post"), E("post", "back")] },
        [{ lang: "python", title: "hooks.py", src: `POLICY = {"read_file": "allow", "run_tests": "allow", "edit_file": "ask", "shell": "ask", "deploy": "deny"}

def pre_tool_use(call):
    mode = POLICY.get(call.name, "ask")
    if mode == "deny":
        return Block(f"{call.name} is not permitted in this environment")
    if contains_secret(call.args):
        return Block("arguments contain a credential; remove it")
    if call.name == "shell" and is_destructive(call.args["cmd"]):      # rm -rf, force push, DROP TABLE
        mode = "ask"
    if mode == "ask" and not ui.confirm(call.describe()):
        return Block("user declined")
    return Allow()

def post_tool_use(call, result):
    audit.write(call, result)
    if call.name == "edit_file": run_formatter(call.args["path"])
    return truncate(result, max_chars=6000, keep="head+tail")        # protect the context window` }]),
      ...wf("2 · Context compaction and memory files", "When the context nears its budget, summarise older turns into a structured digest, keep the most recent turns verbatim, and reload durable project notes each session.",
        { w: 720, h: 120, nodes: [N("c", "context", 10, 40, 6, "near 80% of window"), N("s", "summariser", 170, 40, 3, "structured digest", "llm"), N("k", "keep recent", 340, 40, 0, "last 20 turns"), N("mem", "memory file", 340, 0, 5, "decisions, conventions", "store"), N("n", "new context", 520, 40, 2, "", "io")], edges: [E("c", "s"), E("s", "k"), E("mem", "n", "", { dash: true }), E("k", "n")] },
        [{ lang: "python", title: "compaction.py", src: `DIGEST = """Summarise the conversation so far for your future self:
- goal and current status  - decisions made and why  - files touched
- open problems  - facts learned about the environment. Be specific, keep ids and paths."""

def maybe_compact(messages, limit_tokens):
    if count_tokens(messages) < 0.8 * limit_tokens:
        return messages
    head, recent = messages[:-20], messages[-20:]
    digest = llm(DIGEST + render(head), max_tokens=1500)
    return [system_prompt(), {"role": "user", "content": "Project notes:\\n" + read("AGENT_NOTES.md")},
            {"role": "user", "content": "Earlier work (summary):\\n" + digest}, *recent]` }]),
      ...wf("3 · Sub-agent delegation with isolated context", "Hand a self-contained task to a sub-agent with a narrow tool set and a fresh context; only its condensed result returns to the main thread.",
        { w: 720, h: 120, nodes: [N("main", "main agent", 10, 40, 3, "full context", "llm"), N("spawn", "spawn sub-agent", 180, 40, 4, "task + tools"), N("sub", "sub-agent", 360, 40, 0, "fresh context", "llm"), N("res", "condensed result", 530, 40, 2, "≤ 1k tokens", "io", 130)], edges: [E("main", "spawn"), E("spawn", "sub"), E("sub", "res"), E("res", "main", "", { bend: -36, dash: true })] },
        [{ lang: "python", title: "subagents.py", src: `REVIEWER = Agent(system="Review a diff for bugs and missing tests. Reply with a numbered list only.",
                 tools=[read_file, grep], max_steps=15)

def review_changes(diff: str) -> str:
    """Tool exposed to the main agent."""
    report = REVIEWER.run(f"Review this diff:\\n{diff[:20000]}")
    return report.text[:3000]          # only the condensed result re-enters the main context` }]),
    ] },
  ]);
})();
