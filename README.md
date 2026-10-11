# AI-LLM Lab

Interactive large-language-model lab, sister site to ML Explorer Lab. 66 labs in 20 families, from
backprop and tokenisation through transformers, attention variants, training, alignment, fine-tuning,
inference, prompting, multimodal models, tool calling, RAG, MCP, agents, frameworks (LangChain,
LangGraph, LlamaIndex, LangSmith, loop and harness engineering), evaluation, interpretability and safety.
Every lab is an animated, scrubbable simulation with a full reference sheet (equations, complexity,
history, libraries, worked example, code).

## Run
No build step. Serve the folder with any static server and open `index.html`:

    python3 -m http.server 8000

## Structure
- `index.html` - shell; loads D3 7.9.0 and KaTeX 0.16.11 (pinned CDN), then all labs
- `style.css`, `explorer.css` - shared layout and theme (from ML Explorer Lab)
- `llm.css` - LLM widgets and the AI-LLM identity layer (palette, fonts, brand)
- `js/app.js` - registry, hash routing, home page, learning paths, reference renderer
- `js/lab.js` - Lab.studio framework (player, stage, narration, charts, architecture diagrams)
- `js/llm.js` - shared toolkit: toy embeddings, corpus, help-centre documents, BM25/RRF, BPE, widgets
- `js/labs/*.js` - one file per lab (`frameworks.js` registers the six framework/engineering labs)
- `js/reference-plus.js` - deep reference sections: RAG types compared, multimodal ingestion guide, framework workflows (diagrams + highlighted code) and cookbooks
- `js/interview*.js` - interview deep-dive bank (hard questions reported in 2026 AI-engineer loops, with answers, follow-ups and red flags)
- `vendor/katex` - KaTeX stylesheet and fonts; highlight.js 11.9.0 loads from cdnjs for code highlighting

Toy data and simulated numbers are labelled as illustrative in each lab. Facts about current models and
protocols were checked as of October 2026; benchmark scores are deliberately omitted because they change monthly.
