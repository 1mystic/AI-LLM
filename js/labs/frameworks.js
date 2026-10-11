// Frameworks & engineering practice: data-driven, animated architecture explainers.
(() => {
  const { ui, col, fmt, esc } = Lab;
  const CAT = "Frameworks & Engineering";
  // node: [id, label, x, y, colourIndex, sub]
  const SPECS = [
    {
      id: "loop-engineering", name: "Loop Engineering", tagline: "design the agent loop and the improvement loop", year: "2025", trend: true, c: 3,
      desc: "The inner loop every agent runs (assemble context → call model → run tools → observe → update state → check stop) and the outer loop teams run to improve it (trace → dataset → eval → change → ship). Loop engineering is the craft of making both converge reliably and cheaply.",
      nodes: [["ctx", "assemble context", 70, 60, 6, "system, memory, history"], ["llm", "model call", 250, 60, 3, "reason + choose action"], ["tool", "execute tools", 430, 60, 0, "sandboxed, with timeouts"], ["obs", "observe + update state", 430, 170, 4, "truncate, summarise"], ["stop", "stop / verify?", 250, 170, 1, "tests, judge, budget"], ["out", "result", 70, 170, 2, ""], ["trace", "traces", 610, 60, 5, "outer loop"], ["eval", "evals + fixes", 610, 170, 5, "dataset → experiment"]],
      edges: [["ctx", "llm"], ["llm", "tool"], ["tool", "obs"], ["obs", "stop"], ["stop", "ctx", "continue"], ["stop", "out", "done"], ["tool", "trace"], ["trace", "eval"], ["eval", "ctx", "improve prompts/tools", -90]],
      flows: [
        { t: "Assemble the context", x: "Each turn rebuilds what the model sees: instructions, tool definitions, relevant memory, recent history and the latest observation. Most loop bugs are context bugs (missing facts, stale state, bloated history).", hl: ["ctx"], e: [] },
        { t: "Call the model, get an action", x: "The model returns either a final answer or tool calls. Constrain the action space (typed tools, structured output) so actions are valid by construction.", hl: ["llm"], e: [["ctx", "llm"]] },
        { t: "Execute with guard rails", x: "Run tools with timeouts, retries for transient errors, permission checks and sandboxing. Return errors as observations the model can learn from, not exceptions.", hl: ["tool"], e: [["llm", "tool"]] },
        { t: "Observe and update state", x: "Trim and summarise tool output before it enters context; write durable progress to state (files, a todo list, a scratchpad) so long runs survive context compaction.", hl: ["obs"], e: [["tool", "obs"]] },
        { t: "Decide: continue, verify or stop", x: "Termination needs explicit criteria: tests pass, a verifier/judge approves, the budget (steps, tokens, time) is hit, or progress stalls (repeat detection). Loops that can't tell they are done never converge.", hl: ["stop"], e: [["obs", "stop"], ["stop", "ctx"], ["stop", "out"]] },
        { t: "The outer loop: traces → evals → changes", x: "Log every run, mine failures into a regression dataset, run experiments on prompt/tool/model changes, and ship only what moves the metrics (pass@1, pass^k, cost, latency). This is eval-driven development.", hl: ["trace", "eval"], e: [["tool", "trace"], ["trace", "eval"], ["eval", "ctx"]] },
      ],
      methods: [["stop conditions", "success check, max steps/tokens/time, no-progress detection"], ["verification step", "run tests / validators / a judge before declaring done"], ["state outside context", "todo lists, progress files, checkpoints"], ["error semantics", "retry transient, surface permanent, never swallow"], ["budgets", "per-run token and wall-clock caps with graceful wrap-up"], ["outer loop", "traces → datasets → experiments → release gates"]],
      code: `def run(task, max_steps=30, max_tokens=200_000):
    state = State(task)
    for step in range(max_steps):
        msg = llm(build_context(state), tools=TOOLS)          # 1. context → 2. action
        if msg.final:
            if verify(state, msg.final): return msg.final      # 5. verify before stopping
            state.note("verification failed: " + why); continue
        for call in msg.tool_calls:                            # 3. execute safely
            out = safe_run(call, timeout=30, retries=1)
            state.observe(call, truncate(out, 4_000))          # 4. observe + update
        if state.tokens > max_tokens or state.stalled(): break
    return wrap_up(state)                                      # graceful exit on budget`,
      uses: ["coding agents that iterate until tests pass", "research agents with search-read-synthesise loops", "data agents with query-validate-retry", "any agent where cost and reliability matter"],
      def: "An agent is a loop around a model. Loop engineering is deciding exactly what happens in each turn (what context is built, how actions are executed and checked, when to stop) and building the second, slower loop that uses traces and evals to make the first one better.",
      hist: [["2022-23", "ReAct and AutoGPT-style loops show both promise and runaway failure modes (loops, drift, cost)."], ["2024-25", "Coding agents converge on verify-by-tests loops, todo lists and context compaction; eval-driven development becomes standard practice."], ["2026", "Long-horizon agents (hours) make explicit budgets, checkpoints and progress files essential; “loop engineering” is used informally for this craft."]],
      libs: [["Claude Agent SDK / OpenAI Agents SDK", "managed agent loops with tools, hooks and limits"], ["LangGraph", "explicit loops as graphs with checkpoints"], ["LangSmith / Phoenix / Braintrust", "traces → datasets → experiments"]],
      related: ["react-agent", "harness-engineering", "agent-patterns", "langsmith", "llm-judge"],
    },
    {
      id: "harness-engineering", name: "Harness Engineering", tagline: "everything around the model that makes it an agent", year: "2025", trend: true, c: 4,
      desc: "The harness is the software wrapped around a model: system prompt, tool set, context management, permissions, sandbox, sub-agents, hooks, memory files and the eval harness. The same model can be mediocre or excellent depending on its harness.",
      nodes: [["model", "model", 340, 115, 3, "weights (fixed)"], ["sys", "system prompt & rules", 110, 30, 6, "role, policies, style"], ["tools", "tool set", 110, 115, 0, "few, well-described"], ["ctx", "context manager", 110, 200, 4, "compaction, retrieval"], ["perm", "permissions & sandbox", 570, 30, 1, "allow/deny, approvals"], ["sub", "sub-agents", 570, 115, 5, "isolated contexts"], ["hooks", "hooks & memory files", 570, 200, 2, "lifecycle events, notes"]],
      edges: [["sys", "model"], ["tools", "model"], ["ctx", "model"], ["model", "perm"], ["model", "sub"], ["model", "hooks"]],
      flows: [
        { t: "The model is one component", x: "Weights are fixed at inference time. Everything else that determines behaviour (what it sees, what it can do, what stops it) is harness, and it's where most product engineering happens.", hl: ["model"], e: [] },
        { t: "System prompt & rules", x: "Role, policies, output conventions and project-specific instructions (e.g. a repo's guidance file). Keep them specific and stable so they cache well.", hl: ["sys"], e: [["sys", "model"]] },
        { t: "Tool design", x: "Fewer, sharper tools beat many overlapping ones. Good names, descriptions, typed inputs, informative errors and compact outputs (an agent-computer interface designed for the model).", hl: ["tools"], e: [["tools", "model"]] },
        { t: "Context management", x: "Decide what enters the window each turn: retrieval, file views, history compaction/summarisation, and dropping stale tool output, so long tasks fit and stay focused.", hl: ["ctx"], e: [["ctx", "model"]] },
        { t: "Permissions, sandbox, hooks", x: "Allow/deny lists, approval prompts for risky actions, sandboxed execution, and hooks that run code on events (before a tool call, after an edit) to enforce policy or add checks.", hl: ["perm", "hooks"], e: [["model", "perm"], ["model", "hooks"]] },
        { t: "Sub-agents and the eval harness", x: "Delegate searches or reviews to sub-agents with clean contexts; measure the whole harness on task suites (pass rates, cost) because changing a prompt or tool changes behaviour as much as changing the model.", hl: ["sub"], e: [["model", "sub"]] },
      ],
      methods: [["tool ergonomics", "clear names, examples, typed params, actionable errors"], ["context compaction", "summarise old turns, keep state in files"], ["permission modes", "read-only, ask-before-write, auto-approve lists"], ["hooks", "pre/post tool-use checks, formatters, policy gates"], ["memory files", "persistent project notes loaded each session"], ["harness evals", "same task suite across harness versions"]],
      code: `harness = Harness(
    model="any-capable-model",
    system=open("AGENT_RULES.md").read(),
    tools=[read_file, edit_file, run_tests, search_code],      # few, sharp tools
    permissions={"edit_file": "ask", "run_tests": "allow", "shell": "deny"},
    context=Compaction(trigger_tokens=150_000, keep_recent=20),
    hooks={"post_tool_use": [run_formatter], "pre_tool_use": [block_secrets]},
    subagents={"reviewer": Agent(system="Review diffs for bugs.", tools=[read_file])},
)
result = harness.run("Fix the failing test in billing/")`,
      uses: ["coding agents and CLIs", "enterprise agents with compliance needs", "evaluation harnesses comparing models fairly", "products where the same model must behave differently per customer"],
      def: "If the model is the engine, the harness is the rest of the car: steering (prompts), controls (tools), fuel management (context), brakes (permissions and budgets) and the dashboard (logs and evals). Harness engineering is designing and testing that wrapper.",
      hist: [["2023", "LLM apps are mostly prompt + retrieval; eval harnesses (lm-eval, HELM) standardise benchmark wrappers."], ["2024", "SWE-agent shows agent-computer interface design changes success rates; coding agents appear in IDEs and terminals."], ["2025-26", "Agent harnesses (coding CLIs, agent SDKs) add sub-agents, hooks, skills, permission modes and compaction; “harness engineering” becomes common shorthand for this work."]],
      libs: [["Claude Agent SDK", "tools, hooks, permissions, sub-agents, skills"], ["OpenAI Agents SDK", "agents, guardrails, handoffs, tracing"], ["Inspect (UK AISI)", "eval harness for agents and models"]],
      related: ["loop-engineering", "context-engineering", "tool-calling", "mcp", "prompt-injection"],
    },
    {
      id: "langchain", name: "LangChain", tagline: "composable building blocks for LLM apps", year: "2022", c: 0,
      desc: "A Python/JS framework of standard interfaces (chat models, prompts, tools, retrievers, output parsers) and hundreds of provider integrations, composed with the Runnable interface (LCEL) and, since v1.0, a create_agent API built on LangGraph with middleware.",
      nodes: [["prompt", "prompt template", 60, 60, 6, "ChatPromptTemplate"], ["model", "chat model", 240, 60, 3, "init_chat_model(...)"], ["parser", "output parser", 420, 60, 4, "structured output"], ["out", "result", 600, 60, 2, ""], ["ret", "retriever", 60, 175, 0, "vector store"], ["tools", "tools", 240, 175, 1, "@tool functions"], ["agent", "create_agent", 420, 175, 5, "loop + middleware"]],
      edges: [["prompt", "model"], ["model", "parser"], ["parser", "out"], ["ret", "prompt", "context"], ["tools", "agent"], ["model", "agent", "", 30], ["agent", "out"]],
      flows: [
        { t: "Standard interfaces", x: "Every provider's chat model exposes the same methods (invoke, stream, batch, bind_tools, with_structured_output), so swapping vendors is a one-line change. Integrations live in packages like langchain-openai and langchain-anthropic.", hl: ["model"], e: [] },
        { t: "Compose with Runnables (LCEL)", x: "prompt | model | parser builds a chain that supports streaming, batching, async and tracing for free.", hl: ["prompt", "model", "parser"], e: [["prompt", "model"], ["model", "parser"], ["parser", "out"]] },
        { t: "Add retrieval", x: "Document loaders → text splitters → embeddings → vector store → retriever; the retriever's output fills the prompt's context slot.", hl: ["ret"], e: [["ret", "prompt"]] },
        { t: "Agents with create_agent", x: "Give a model tools and it runs the tool-calling loop (built on LangGraph). Middleware hooks into the loop for summarisation, human approval, PII redaction or dynamic model choice.", hl: ["agent", "tools"], e: [["tools", "agent"], ["model", "agent"], ["agent", "out"]] },
      ],
      methods: [["init_chat_model", "provider-agnostic chat model"], ["ChatPromptTemplate", "templated messages"], ["Runnable / LCEL", "prompt | model | parser; .invoke / .stream / .batch"], ["with_structured_output", "Pydantic/JSON schema outputs"], ["@tool", "turn a function into a tool"], ["create_agent", "tool-calling agent with middleware"]],
      code: `from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool

model = init_chat_model("anthropic:<model-name>")
chain = ChatPromptTemplate.from_messages([("system", "Answer from context:\\n{context}"),
                                           ("user", "{question}")]) | model
chain.invoke({"context": docs, "question": "What does E07 mean?"})

@tool
def get_order_status(order_id: str) -> str:
    """Look up an order by id."""
    return db.lookup(order_id)

agent = create_agent(model, tools=[get_order_status], system_prompt="You are Nimbus support.")
agent.invoke({"messages": [{"role": "user", "content": "Where is NB-58213?"}]})`,
      uses: ["quick RAG prototypes", "provider-agnostic apps", "tool-calling agents", "structured extraction pipelines"],
      def: "LangChain gives you Lego bricks with the same studs: any model, prompt, retriever or tool snaps into any other, so you can assemble chains and agents quickly and swap parts without rewriting the app.",
      hist: [["Oct 2022", "LangChain released by Harrison Chase; rapid adoption for chains and early agents."], ["2023", "LCEL (Runnables), LangSmith tracing, split into langchain-core + integration packages."], ["2024", "LangGraph introduced for controllable agents."], ["Oct 2025", "LangChain and LangGraph 1.0: create_agent on LangGraph, middleware, standard content blocks."]],
      libs: [["langchain", "create_agent, middleware"], ["langchain-core", "Runnables, messages, prompts"], ["langchain-community / partner packages", "integrations"]],
      related: ["langgraph", "langsmith", "rag-pipeline", "tool-calling", "llamaindex"],
    },
    {
      id: "langgraph", name: "LangGraph", tagline: "agents as stateful graphs", year: "2024", trend: true, c: 2,
      desc: "A low-level orchestration framework that models an agent or workflow as a graph: nodes are functions, edges (including conditional ones) define control flow, and a typed shared state is checkpointed so runs can pause, resume, branch and be inspected.",
      nodes: [["start", "START", 40, 115, 6, ""], ["agent", "agent node", 200, 115, 3, "call model"], ["route", "should_continue?", 380, 115, 1, "conditional edge"], ["tools", "tools node", 380, 30, 0, "run tool calls"], ["human", "interrupt()", 380, 200, 4, "human approval"], ["end", "END", 560, 115, 2, ""], ["ckpt", "checkpointer", 200, 205, 5, "state per thread"]],
      edges: [["start", "agent"], ["agent", "route"], ["route", "tools", "tool calls"], ["tools", "agent", "", -40], ["route", "human", "risky"], ["human", "agent", "", 40], ["route", "end", "done"], ["agent", "ckpt", "save"]],
      flows: [
        { t: "State", x: "A typed state (TypedDict/Pydantic) is shared by all nodes; reducers say how updates merge (e.g. append messages). Every node returns a partial state update.", hl: ["start", "agent"], e: [["start", "agent"]] },
        { t: "Nodes and conditional edges", x: "The agent node calls the model; a routing function inspects the state and picks the next node: tools if there are tool calls, END if done. Cycles are allowed, which is what makes agents possible.", hl: ["route"], e: [["agent", "route"], ["route", "tools"], ["tools", "agent"]] },
        { t: "Human-in-the-loop with interrupt()", x: "A node can pause the graph, surface data to a human, and resume with Command(resume=...) later, even in another process, because state is checkpointed.", hl: ["human"], e: [["route", "human"], ["human", "agent"]] },
        { t: "Persistence, memory, time travel", x: "A checkpointer stores state after every step per thread_id: conversation memory, fault tolerance, replaying from an earlier checkpoint, and forking alternative paths.", hl: ["ckpt"], e: [["agent", "ckpt"]] },
        { t: "Finish", x: "Streaming of tokens and state updates, subgraphs for multi-agent systems, and Send for map-reduce fan-out round out the toolkit.", hl: ["end"], e: [["route", "end"]] },
      ],
      methods: [["StateGraph(State)", "define the graph over a typed state"], ["add_node / add_edge", "functions and fixed transitions"], ["add_conditional_edges", "routing functions"], ["compile(checkpointer=...)", "persistence per thread"], ["interrupt / Command", "pause and resume with human input"], ["Send", "dynamic fan-out (map-reduce)"]],
      code: `from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    messages: Annotated[list, add_messages]

def agent(state: State):
    return {"messages": [model_with_tools.invoke(state["messages"])]}

def should_continue(state: State):
    return "tools" if state["messages"][-1].tool_calls else END

g = StateGraph(State)
g.add_node("agent", agent); g.add_node("tools", ToolNode(tools))
g.add_edge(START, "agent"); g.add_conditional_edges("agent", should_continue); g.add_edge("tools", "agent")
app = g.compile(checkpointer=InMemorySaver())
app.invoke({"messages": [("user", "Where is NB-58213?")]}, {"configurable": {"thread_id": "42"}})`,
      uses: ["production agents needing control and persistence", "human-approval workflows", "multi-agent systems (supervisor, swarm)", "long-running, resumable jobs"],
      def: "Draw your agent as a flowchart: boxes are steps, arrows are what happens next (possibly decided by the model), and a shared notebook (state) is saved after every box so you can stop, inspect, resume or rewind.",
      hist: [["Jan 2024", "LangGraph released for cyclical, controllable agent workflows."], ["2024-25", "Checkpointers, interrupts, subgraphs, LangGraph Platform for deployment; widely used for production agents."], ["Oct 2025", "LangGraph 1.0 (stable API); LangChain's create_agent is built on it."]],
      libs: [["langgraph", "StateGraph, prebuilt ToolNode"], ["langgraph-checkpoint-postgres / sqlite", "durable persistence"], ["LangGraph Studio", "visual debugging of graphs"]],
      related: ["langchain", "react-agent", "agent-patterns", "langsmith", "loop-engineering"],
    },
    {
      id: "llamaindex", name: "LlamaIndex", tagline: "data framework for RAG and agents", year: "2022", c: 4,
      desc: "A framework centred on connecting LLMs to your data: loaders and parsers, node (chunk) pipelines, indexes, retrievers, query and chat engines, plus event-driven Workflows and agents. LlamaParse and LlamaCloud add managed document parsing and indexing.",
      nodes: [["load", "readers / LlamaParse", 60, 60, 6, "PDFs, Notion, SQL…"], ["nodes", "node parser", 240, 60, 4, "chunks + metadata"], ["index", "index", 420, 60, 0, "VectorStoreIndex…"], ["ret", "retriever", 420, 175, 3, "top-k, hybrid, rerank"], ["qe", "query / chat engine", 240, 175, 1, "synthesise answer"], ["wf", "Workflows & agents", 60, 175, 5, "@step, events"], ["out", "answer + sources", 600, 175, 2, ""]],
      edges: [["load", "nodes"], ["nodes", "index"], ["index", "ret"], ["ret", "qe"], ["qe", "out", "", -70], ["wf", "qe", "tool"]],
      flows: [
        { t: "Ingest", x: "Readers (hundreds on LlamaHub) or LlamaParse turn sources into Documents; an ingestion pipeline applies node parsers, metadata extractors and embeddings, with caching.", hl: ["load", "nodes"], e: [["load", "nodes"]] },
        { t: "Index", x: "Nodes go into an index: usually a VectorStoreIndex backed by any vector DB; also summary, keyword and property-graph indexes.", hl: ["index"], e: [["nodes", "index"]] },
        { t: "Retrieve & synthesise", x: "A retriever fetches nodes (with postprocessors such as rerankers); a response synthesiser builds the answer with citations: that pair is a query engine (or a chat engine with memory).", hl: ["ret", "qe"], e: [["index", "ret"], ["ret", "qe"], ["qe", "out"]] },
        { t: "Workflows and agents", x: "Workflows are event-driven: @step functions receive and emit events, enabling loops, branching and concurrency. Agents (FunctionAgent, AgentWorkflow) use query engines as tools.", hl: ["wf"], e: [["wf", "qe"]] },
      ],
      methods: [["SimpleDirectoryReader / LlamaParse", "load and parse documents"], ["IngestionPipeline", "transformations + caching"], ["VectorStoreIndex", "embed and store nodes"], ["as_query_engine / as_chat_engine", "RAG in one call"], ["Workflow + @step", "event-driven orchestration"], ["FunctionAgent / AgentWorkflow", "tool-using agents"]],
      code: `from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent

docs = SimpleDirectoryReader("manuals/").load_data()
index = VectorStoreIndex.from_documents(docs)              # chunk, embed, store
qe = index.as_query_engine(similarity_top_k=5)
print(qe.query("What does error E07 mean?"))               # answer + source nodes

agent = FunctionAgent(tools=[qe.as_tool(name="manual", description="Nimbus manual")],
                      llm=llm, system_prompt="Answer support questions.")
resp = await agent.run("My bike shows E07 again, what now?")`,
      uses: ["document Q&A and enterprise RAG", "complex PDF/table parsing", "knowledge assistants with citations", "data agents over many sources"],
      def: "LlamaIndex focuses on the data side: getting messy documents in, chunked and indexed well, and retrieved with the right context, with a simple path from five lines of RAG to custom event-driven agent workflows.",
      hist: [["Nov 2022", "GPT Index released by Jerry Liu; renamed LlamaIndex."], ["2023-24", "LlamaHub connectors, advanced retrieval modules, LlamaParse and LlamaCloud."], ["2024-25", "Workflows (event-driven) and AgentWorkflow; focus on document agents."]],
      libs: [["llama-index-core", "indexes, retrievers, workflows"], ["llama-parse / llama-cloud", "managed parsing and indexing"], ["llama-index-vector-stores-*", "vector DB integrations"]],
      related: ["rag-pipeline", "chunking", "hybrid-search", "advanced-rag", "langchain"],
    },
    {
      id: "langsmith", name: "LangSmith", tagline: "tracing, evaluation and monitoring for LLM apps", year: "2023", c: 5,
      desc: "A platform (framework-agnostic) for observing and improving LLM applications: traces of every run with nested spans, datasets of examples, evaluators (code and LLM-as-judge), experiments that compare versions, prompt management, annotation queues and online monitoring.",
      nodes: [["app", "your app", 60, 115, 6, "any framework"], ["trace", "traces", 240, 50, 0, "runs & spans"], ["mon", "monitoring", 240, 185, 1, "dashboards, alerts"], ["ds", "datasets", 420, 50, 4, "examples from traces"], ["ev", "evaluators", 420, 185, 3, "code + LLM judge"], ["exp", "experiments", 600, 115, 2, "compare versions"]],
      edges: [["app", "trace", "@traceable"], ["trace", "mon"], ["trace", "ds", "curate"], ["ds", "exp"], ["ev", "exp"], ["exp", "app", "ship winner", 120]],
      flows: [
        { t: "Trace everything", x: "Set an API key and enable tracing (or decorate functions with @traceable): every model call, tool call and retriever step is recorded as a nested run with inputs, outputs, latency, tokens and cost.", hl: ["app", "trace"], e: [["app", "trace"]] },
        { t: "Monitor production", x: "Dashboards and alerts on error rates, latency, cost and feedback; online evaluators score a sample of live traffic.", hl: ["mon"], e: [["trace", "mon"]] },
        { t: "Curate datasets", x: "Turn interesting or failing traces into dataset examples (inputs + reference outputs); annotation queues let humans label them.", hl: ["ds"], e: [["trace", "ds"]] },
        { t: "Evaluate and compare", x: "Run your app over a dataset with evaluators (exact match, custom code, LLM-as-judge, pairwise) to produce experiments you can compare side by side before shipping.", hl: ["ev", "exp"], e: [["ds", "exp"], ["ev", "exp"], ["exp", "app"]] },
      ],
      methods: [["@traceable / env tracing", "capture runs from any code"], ["Client().create_dataset", "datasets and examples"], ["evaluate(target, data, evaluators)", "offline experiments"], ["LLM-as-judge evaluators", "rubric-based scoring"], ["annotation queues", "human review"], ["online evaluation", "score production traffic"]],
      code: `# export LANGSMITH_TRACING=true  LANGSMITH_API_KEY=...
from langsmith import traceable, Client, evaluate

@traceable
def answer(question: str) -> str:
    ctx = retrieve(question)
    return llm(f"Answer from: {ctx}\\n\\nQ: {question}")

client = Client()
ds = client.create_dataset("nimbus-support")
client.create_examples(dataset_id=ds.id, inputs=[{"question": "What does E07 mean?"}],
                       outputs=[{"answer": "Motor over-temperature."}])

def correct(outputs, reference_outputs):
    return reference_outputs["answer"].lower() in outputs["output"].lower()

evaluate(lambda x: {"output": answer(x["question"])}, data="nimbus-support", evaluators=[correct])`,
      uses: ["debugging agent runs step by step", "regression testing prompts and models", "production monitoring and cost tracking", "building eval datasets from real traffic"],
      def: "LangSmith is the flight recorder and test track for LLM apps: it records what every run actually did, lets you turn real cases into tests, and scores new versions against them before and after release.",
      hist: [["Jul 2023", "LangSmith launched (beta) for tracing LangChain apps."], ["2024", "General availability; framework-agnostic SDK, datasets, evaluations, annotation queues, prompt hub."], ["2025", "Online evaluation, agent-trajectory evals, deeper LangGraph integration; one of several LLM observability platforms (others: Langfuse, Phoenix, Braintrust, W&B Weave)."]],
      libs: [["langsmith", "traceable, Client, evaluate"], ["openevals", "prebuilt LLM-as-judge evaluators"], ["OpenTelemetry", "export traces in a standard format"]],
      related: ["rag-evals", "llm-judge", "loop-engineering", "langchain", "langgraph"],
    },
  ];

  function framesFor(S) {
    const F = [{ phase: "overview", major: true, title: `${S.name}: ${S.tagline}`, text: S.desc, tex: "", st: { hl: S.nodes.map((n) => n[0]), e: [], view: "diagram" } }];
    S.flows.forEach((f, i) => F.push({ phase: "flow", major: i === 0, title: f.t, text: f.x, tex: "", st: { hl: f.hl, e: f.e, view: "diagram" } }));
    F.push({ phase: "code", major: true, title: "In code", text: "A minimal, representative example. APIs evolve quickly: check the current docs before copying.", tex: "", st: { hl: [], e: [], view: "code" } });
    F.push({ phase: "uses", major: true, title: "Where it fits", text: S.uses.join(" · "), tex: "", st: { hl: S.nodes.map((n) => n[0]), e: S.edges.map((e) => [e[0], e[1]]), view: "uses" } });
    return F;
  }
  function diagram(S, st) {
    const BH = 40;
    // Width adapts to the label so long names never clip; the viewBox then
    // grows to contain every box with padding (fixes right-edge clipping).
    const widths = S.nodes.map((n) => Math.min(190, Math.max(112, n[1].length * 7.2 + 30, (n[5] || "").length * 5.6 + 26)));
    const pos = Object.fromEntries(S.nodes.map((n, i) => [n[0], n]));
    const bwOf = (id) => widths[S.nodes.findIndex((n) => n[0] === id)] || 136;
    const maxX = Math.max(...S.nodes.map((n, i) => n[2] + widths[i]));
    const maxY = Math.max(...S.nodes.map((n) => n[3] + BH));
    const W = Math.ceil(maxX + 18), H = Math.ceil(Math.max(240, maxY + 16));
    const on = (a, b) => st.e.some((e) => e[0] === a && e[1] === b);
    let s = `<svg class="lab-svg fw-svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:transparent;border:0"><defs><marker id="fw-a-${S.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-faint)"/></marker><marker id="fw-on-${S.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--accent)"/></marker></defs>`;
    S.edges.forEach((e) => {
      const a = pos[e[0]], b = pos[e[1]], act = on(e[0], e[1]);
      if (!a || !b) return;
      const BWa = bwOf(e[0]), BWb = bwOf(e[1]);
      const ax = a[2] + BWa / 2, ay = a[3] + BH / 2, bx = b[2] + BWb / 2, by = b[3] + BH / 2, dx = bx - ax, dy = by - ay;
      const k = Math.min(Math.abs(dx) > 1e-6 ? (BWa / 2) / Math.abs(dx) : 9, Math.abs(dy) > 1e-6 ? (BH / 2) / Math.abs(dy) : 9);
      const sx = ax + dx * k, sy = ay + dy * k, ex = bx - dx * k, ey = by - dy * k, bend = e[3] || 0, mx = (sx + ex) / 2 + (bend && Math.abs(dy) > Math.abs(dx) ? bend : 0), my = (sy + ey) / 2 + (bend && Math.abs(dx) >= Math.abs(dy) ? bend : 0);
      s += `<path d="M${sx},${sy} Q${mx},${my} ${ex},${ey}" fill="none" class="${act ? "fw-flow" : ""}" stroke="${act ? "var(--accent)" : "var(--text-faint)"}" stroke-width="${act ? 2.2 : 1.1}" stroke-opacity="${act ? 1 : 0.6}" marker-end="url(#fw-${act ? "on" : "a"}-${S.id})"/>`;
      if (e[2]) s += `<text x="${mx}" y="${my - 5}" text-anchor="middle" class="lbl halo" style="font-size:9.5px">${esc(e[2])}</text>`;
    });
    S.nodes.forEach((n, ni) => { const BW = widths[ni]; const h = st.hl.includes(n[0]); s += `<g class="${h ? "fw-node on" : "fw-node"}"><rect x="${n[2]}" y="${n[3]}" width="${BW}" height="${BH}" rx="8" fill="${h ? `color-mix(in srgb, ${col(n[4])} 26%, var(--bg-raised))` : "var(--bg-raised)"}" stroke="${h ? col(n[4]) : "var(--border)"}" stroke-width="${h ? 1.8 : 1}"/><text x="${n[2] + BW / 2}" y="${n[3] + (n[5] ? 17 : 24)}" text-anchor="middle" class="lbl-strong" style="font-size:11px">${esc(n[1])}</text>${n[5] ? `<text x="${n[2] + BW / 2}" y="${n[3] + 31}" text-anchor="middle" class="lbl" style="font-size:9px">${esc(n[5])}</text>` : ""}</g>`; });
    return s + `</svg>`;
  }
  function makeMount(S) {
    return function mount(root) {
      const lab = Lab.studio(root, {
        id: "fw-" + S.id, fps: 0.4, plane: false,
        stageHTML: `<div class="html-stage" data-r="st"></div>`,
        tools: ui.btn("replay", "replay", true),
        side: [{ title: "key methods / APIs", html: `<div style="display:flex;flex-direction:column;gap:7px">${S.methods.map(([a, b]) => `<div><div class="mono" style="font-size:11.5px;color:var(--text)">${esc(a)}</div><div class="dimtxt" style="font-size:11px">${esc(b)}</div></div>`).join("")}</div>` }],
        phases: { overview: { label: "overview", color: 6 }, flow: { label: "workflow", color: S.c }, code: { label: "code", color: 4 }, uses: { label: "uses", color: 2 } },
        panels: [{ id: "uses", title: "typical uses", html: `<div class="rank-list">${S.uses.map((u) => `<div class="doc-card"><span style="font-size:12px">${esc(u)}</span></div>`).join("")}</div>` }, { id: "cmp", title: "where it sits in the stack", html: `<div data-r="cmp"></div>` }],
        onFrame: render,
      });
      lab.R("cmp").innerHTML = LLM.pipe([{ id: "langchain", label: "build", sub: "LangChain · LlamaIndex" }, { id: "langgraph", label: "orchestrate", sub: "LangGraph · harness" }, { id: "langsmith", label: "observe & eval", sub: "LangSmith" }], { active: ["langchain", "llamaindex"].includes(S.id) ? "langchain" : ["langgraph", "harness-engineering", "loop-engineering"].includes(S.id) ? "langgraph" : "langsmith" });
      function render(f) {
        const st = f.st, el = lab.R("st");
        if (st.view === "code") el.innerHTML = `<pre class="code-block" style="margin:0;font-size:11.5px;line-height:1.5;white-space:pre;overflow:auto"><code>${esc(S.code)}</code></pre>`;
        else el.innerHTML = diagram(S, st) + (st.view === "uses" ? `<div class="g4" style="margin-top:8px">${S.uses.map((u) => `<div class="box"><div style="font-size:11.5px">${esc(u)}</div></div>`).join("")}</div>` : "");
        lab.readout(`<div class="kv"><span>components</span><b>${S.nodes.length}</b><span>first released</span><b>${S.year}</b><span>step</span><b>${esc(f.title.slice(0, 32))}</b></div>`);
      }
      const rebuild = () => lab.load(framesFor(S), { at: "start", play: true });
      lab.q('[data-b="replay"]').onclick = rebuild;
      rebuild();
      return lab.destroy;
    };
  }

  SPECS.forEach((S) => {
    LLM.extras(S.id, {
      traits: { stage: "application", year: S.year, level: 1, math: 0, prod: 3, trend: !!S.trend },
      history: S.hist.map(([year, text]) => ({ year, text })),
      libraries: S.libs,
      related: S.related.map((id) => ({ id, why: "related" })),
    });
    MLApp.register({
      id: S.id, name: S.name, category: CAT, tagline: S.tagline, isNew: !!S.trend,
      description: S.desc,
      info: {
        type: ["loop-engineering", "harness-engineering"].includes(S.id) ? "Engineering practice - how production agents are built and improved." : "Framework / platform for building LLM applications.",
        scenario: S.uses.join("; ") + ".",
        inputs: "Models, tools, data sources and your application code.",
        output: "A working, observable LLM application or agent.",
        intuition: { definition: S.def, steps: S.flows.map((f) => f.t), applications: S.uses },
        pipeline: S.flows.map((f, i) => ({ label: f.t.split(/[,:(]/)[0].slice(0, 28), accent: i === S.flows.length - 1 ? "green" : undefined })),
        assumptions: [{ name: "Evals exist", why: "Frameworks make building easy; only measurement tells you whether it works.", check: "Keep a regression dataset and run it on every change." }],
        typicalUses: S.uses,
        diagnostics: ["Behaviour changed after an upgrade → pin versions, re-run evals.", "Hard to debug → enable tracing and inspect each step."],
        advantages: ["Less boilerplate", "Standard patterns and integrations", "Ecosystem and community"],
        limitations: [{ name: "Abstraction overhead", note: "extra layers can hide what is sent to the model", fix: "inspect traces; drop to direct API calls where simpler" }, { name: "Fast-moving APIs", note: "", fix: "pin versions; follow migration guides" }],
        pitfalls: [{ problem: "Adopting a framework before understanding the underlying API calls", solution: "Build the simplest version by hand first; adopt abstractions that clearly pay off." }],
        quickRef: S.methods.slice(0, 3).map(([a, b]) => ({ name: a, formula: b })),
        code: S.code,
        whyChain: [{ q: `Why use ${S.name}?`, a: S.def }],
      },
      mount: makeMount(S),
    });
  });
})();
