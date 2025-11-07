# HomeMatch — Real Estate RAG Pipeline

HomeMatch is an educational retrieval augmented generation (RAG) project for
matching renters or buyers with property listings. It demonstrates the full
pipeline from data ingestion and embedding to retrieval, LLM reasoning, and
personalised answers.

## Project structure

```
src/homematch/
├── cli.py          # Command-line entry points (ingest, query, data generation)
├── embed.py        # Embedding factory with OpenAI + SBERT fallbacks
├── ingest.py       # Transforms raw JSON listings into LangChain documents
├── rag_chain.py    # Builds the LLM-powered recommendation chain
├── retriever.py    # Vectorstore-backed retriever configuration
├── schemas.py      # Pydantic models used across the pipeline
└── vectorstore.py  # Persistent Chroma store helpers
```

Raw data lives in `data/`, generated embeddings persist in `vectordb/`, and
utility scripts are in `scripts/`.

## Prerequisites

- Python 3.10+
- An OpenAI API key (required for the default embedding + LLM backends and the
  synthetic data generator)

## Quick start

1. **Clone & create a virtual environment**

   ```bash
   git clone <your-fork-url>
   cd real-estate-recommendations-agent
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

2. **Install Python dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Expose the project on `PYTHONPATH`**

   The CLI and helper scripts expect the `homematch` package to be importable.
   Add the repository's `src/` directory to `PYTHONPATH` for the current
   session:

   ```bash
   export PYTHONPATH=src
   ```

   Add the command to your shell profile if you plan to work with the project
   regularly.

4. **Configure environment variables**

   Copy `.env.example` if you have one, or create `.env` in the project root:

   ```env
   OPENAI_API_KEY=sk-...
   # Optional overrides
   OPENAI_API_BASE=https://api.openai.com/v1
   EMBEDDINGS_BACKEND=openai  # or sbert
   EMBEDDINGS_MODEL=text-embedding-3-small
   VECTORDIR=./vectordb
   LLM_MODEL=gpt-4o-mini
   LLM_TEMPERATURE=0.2
   MAX_TOKENS=512
   ```

5. **Verify your setup**

   ```bash
   python -m homematch.cli --help
   ```

   You should see subcommands for `ingest`, `query`, `guided-query`, and `generate-data`.

6. **Run the automated test suite**

   The project ships with Pytest-based unit tests that exercise the preference
   modelling helpers, retriever utilities, and vector store integrations. Run
   them any time you change code to make sure core behaviours remain intact.

   ```bash
   pytest
   ```

   The suite covers scenarios such as:

   - validating budget bounds and profile serialisation logic
   - ensuring retriever queries include all structured filters
   - verifying that vector store helpers create persistence directories and
     guard against empty document batches

   All tests should pass before shipping changes or integrating new data.

## Generating sample data

Use the built-in script to create synthetic listings via OpenAI. The command
below writes 50 records to `data/samples/listings.json` by default.

```bash
python -m homematch.cli generate-data --n 50 --out data/samples/listings.json
```

Notes:

- Set `OPENAI_API_KEY` (and optionally `LLM_MODEL`, `LLM_TEMPERATURE`,
  `MAX_TOKENS`) in `.env` before running.
- Increase `--n` to request more listings. The script batches requests to stay
  within API limits.
- Review the generated JSON in `data/samples/` before ingesting it into your
  vector store.

## Ingesting data into the vector store

The ingest command converts raw JSON listings into LangChain `Document`
objects, creates embeddings, and persists them to the Chroma store defined by
`--persist-dir` (default `./vectordb`).

```bash
python -m homematch.cli ingest --data-dir data/samples --persist-dir vectordb
```

Tips:

- `--data-dir` should point to a folder containing one or more JSON files with
  listing dictionaries. See `data/README.md` for formatting guidance.
- Run the command again whenever you change your data; existing embeddings will
  be updated in place.
- The embedding backend is configured via environment variables; SBERT will be
  used automatically if OpenAI credentials are unavailable (see `embed.py`).

## Querying listings

Once you have ingested data, you can ask for recommendations in two ways.

### Guided, interactive search (recommended)

The new `guided-query` command walks you through a short interview to gather
location, budget, and lifestyle preferences. It then synthesises a search query
and runs the RAG pipeline with the captured profile.

```bash
python -m homematch.cli guided-query --k 5
```

During the session you can press Enter to skip any question. At the end the CLI
prints a preference summary, shows the generated search query, and returns the
answer with supporting listings.

### Direct query (advanced users)

If you already have a natural-language question ready, use the original `query`
command with optional profile hints.

```bash
python -m homematch.cli query "Find family-friendly rentals in Seattle" \
  --city "Seattle" \
  --budget 3200 \
  --bedrooms 3 \
  --preferences school_rating=high transit=walkable
```

`--k` controls the number of retrieved documents. You can also specify
`--preferences` to pass extra key/value hints into the user profile.

## Development notes

- CLI entry point: `python -m homematch.cli`
- Core pipeline code lives in `src/homematch/` with clear separation between
  ingestion, embeddings, retrieval, and chain assembly.
- Tests are located in `tests/` and are executed with `pytest` as described in
  the quick start guide.

## Examples

> TODO: Add end-to-end walkthroughs and sample outputs here.
