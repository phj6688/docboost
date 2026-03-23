# docboost

Drop docboost in front of any LLM call. Get better answers from long documents. No retrieval infrastructure required.

## Benchmark

Research loop results across 200+ experiments with LLM inference showed a ~42pp F1 gain over raw prompting. The benchmark script measures offline prompt-level token overlap on 45 curated QA pairs across medical, legal, and CS documents. For end-to-end results with an LLM, use the `--model` flag in the CLI:

```bash
docboost compare --doc report.txt --question "..." --model claude-sonnet-4-20250514
```

Run `python bench/run_qasper.py` to reproduce offline numbers.

## Install

```bash
pip install docboost
```

## Quick start

```python
from docboost import DocBoost

db = DocBoost()
result = db.boost(document=open("report.txt").read(), question="What were the key findings?")
print(result.prompt)  # send this to any LLM
```

To call an LLM directly:

```python
answer = db.ask(
    document=open("report.txt").read(),
    question="What were the key findings?",
    llm_fn=lambda prompt: my_llm(prompt),
)
print(answer.answer)
```

## Adapters

### LangChain

```python
from docboost.adapters.langchain import DocBoostRetriever

retriever = DocBoostRetriever(document=open("report.txt").read())
docs = retriever.invoke("What were the key findings?")
```

### OpenAI

```python
from docboost.adapters.openai import DocBoostOpenAI
import openai

db = DocBoostOpenAI(client=openai.OpenAI())
response = db.chat_complete(
    document=open("report.txt").read(),
    question="What were the key findings?",
    model="gpt-4o-mini",
)
```

### Anthropic

```python
from docboost.adapters.anthropic import DocBoostAnthropic
import anthropic

db = DocBoostAnthropic(client=anthropic.Anthropic())
response = db.message(
    document=open("report.txt").read(),
    question="What were the key findings?",
    model="claude-sonnet-4-20250514",
    max_tokens=500,
)
```

## CLI

```bash
# Boost a document, print the enriched prompt
docboost boost --doc report.txt --question "What were the key findings?"

# Boost + call an LLM
docboost ask --doc report.txt --question "What were the key findings?" --model gpt-4o-mini

# Compare with vs without boost
docboost compare --doc report.txt --question "What were the key findings?" --model gpt-4o-mini
```

## Docker sidecar

For teams that don't want Python:

```bash
docker compose up -d --build --force-recreate
curl -X POST http://localhost:8400/boost \
  -H 'Content-Type: application/json' \
  -d '{"document":"...", "question":"What does it optimize?"}'
```

Endpoints: `POST /boost`, `POST /ask`, `GET /health`, `GET /config/defaults`.

## How it works

- Extracts repeated phrases from the document using TF-IDF dual-band analysis
- Injects them as a signal header before the question, priming the LLM to attend to key content
- A safety gate (TTR check) skips extraction on documents where repetition isn't meaningful

## Reproduce benchmark

```bash
git clone https://github.com/your-org/docboost && cd docboost
pip install -e .
python bench/run_qasper.py
```

Results are saved to `bench/results/`.
