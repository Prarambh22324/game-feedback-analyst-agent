# Game Feedback Analyst Agent

An agentic LLM app that answers natural-language questions about Steam player reviews and tells a game team what to fix first. Every claim cites the review IDs that support it.

**Status:** design stage. See [docs/DESIGN.md](docs/DESIGN.md) for the folder structure, database schema and API design.

**Stack:** Python · FastAPI · LangChain tool calling · Pydantic · PostgreSQL + pgvector · React (JavaScript) · Docker Compose · qwen3:8b via Ollama (local) or Gemini (hosted demo).

Setup, architecture diagram, results and known limits will be added as each stage is built.
