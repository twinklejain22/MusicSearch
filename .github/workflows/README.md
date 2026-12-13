# Music Store Support Assistant

A multi-agent customer support assistant for a digital music store (Chinook database). It verifies customer identity, answers music catalog questions, looks up invoices and purchases, and remembers each customer's music preferences.

## Architecture

```mermaid
flowchart TD
  START --> verify_info
  verify_info -->|verified| load_memory
  verify_info -->|not found| human_input
  human_input --> verify_info
  load_memory --> supervisor
  supervisor -->|invoice| invoice_agent
  supervisor -->|music| music_agent
  supervisor -->|off-topic or greeting| respond
  invoice_agent -->|also music| music_agent
  invoice_agent --> respond
  music_agent --> respond
  respond --> create_memory --> END
```

- **Verification:** extracts a Customer ID, email, or phone number with structured LLM output, then checks the database. Failure triggers a LangGraph `interrupt()`. The verified ID is injected as a SystemMessage, and the agents never read it from user text.
- **Supervisor:** an LLM router that returns which agents to run. Mixed questions run the invoice agent first, then the music agent. Off-topic questions are refused without calling any agent.
- **Music agent:** a hand-built ReAct loop (assistant node, tool node, conditional edge) with 5 catalog tools.
- **Invoice agent:** a prebuilt ReAct agent (`langchain.agents.create_agent`) with 4 invoice tools.
- **Memory:** per-customer preferences in an `InMemoryStore` (namespace `("memory_profile", customer_id)`), merged with set union and never overwritten. Questions such as "Do you have jazz?" are not saved.
- **Tools:** all SQL uses SQLAlchemy `text()` with bound parameters, and numeric inputs are validated.

### Design note
The task suggests `langgraph-supervisor` and `create_react_agent`. LangChain now marks `langgraph-supervisor` as no longer maintained and `create_react_agent` as deprecated in LangGraph 1.x, so the supervisor is a LangGraph router node and the invoice agent uses `create_agent`, the documented replacement.

## Project layout

```
app.py                  entry point
src/
  config.py  llm.py
  database/db.py        Chinook loading, safe queries, phone normalization
  tools/store_tools.py  9 tools (5 music, 4 invoice)
  agents/               verification, prompts, sub_agents, supervisor, memory
  graph/                state, workflow (LangGraph wiring)
  services/chat_service.py
  ui/chat_ui.py         Gradio interface
tests/                  unit and integration tests (LLM mocked)
```

## Setup

Requires Python 3.12 (not 3.13, which breaks Gradio).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then add your OPENAI_API_KEY
```

## Run

```bash
python app.py            # http://127.0.0.1:7860
```

Docker:
The Dockerfile is built and smoke-tested on every push by GitHub Actions (see `.github/workflows/ci.yml`).

```bash
docker build -t music-support .
docker run -p 7860:7860 --env-file .env music-support
```

The Dockerfile is built and smoke-tested on every push by GitHub Actions (see `.github/workflows/ci.yml`).

## Test

```bash
pytest -v
```

All tests run offline. LLM calls are mocked, so no API key is needed.

## Configuration

See `.env.example`. Model, temperature, base URL, host and port come from environment variables, so any OpenAI-compatible API works.

## Sample usage

Run python app.py and open http://127.0.0.1:7860.
**You:** Show me my invoices
**Bot:** I couldn't verify your account yet. Please give me your Customer ID, email, or phone number.
**You:** My customer ID is 5
**Bot:** (the real invoice answer)

## Limitations

- Memory and conversation state are held in memory and are lost on restart. A production version would use a persistent backend such as PostgreSQL.
- The Chinook SQL script is downloaded on first run and cached in `.cache/`.