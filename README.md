# MrLLaMa implementation

This repository contains implementations of both the MrLLaMa and PenHeal frameworks. New frameworks can be implemented via compatible LangGraph structures within coordination/strategies.py.

## 0. Environment setup
While it isn't required, setting up and utilising a python environment is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
```

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Configure

Default config is at `config/default.yaml`.

You can create a custom config from `config/lmstudio.example.yaml`.

Important settings:
- `llm.base_url`: local server endpoint, e.g. `http://127.0.0.1:1234/v1`
- `llm.model`: model identifier exposed by your server
- `llm.embedding_model`: embedding model exposed by your server
- `rag.source_files`: textbook files (`.pdf` and `.txt` supported)
- `rag.vectorstore_dir`: local persistent vector index path
- `pentest.enforce_allowed_command_prefixes`: whether `run_command` applies the terminal command allowlist
- `pentest.allowed_command_prefixes`: terminal command allowlist used when enforcement is enabled
- `researcher.max_researcher_calls_per_cycle`: maximum researcher lookups the agent may perform in a single coordination cycle before it is blocked
- `instructor.knowledge_files`: local knowledge files used by instructor lookup

Example researcher limit:

```yaml
researcher:
  enabled: true
  retriever: "searx"
  report_source: "web"
  report_format: "APA"
  max_search_results_per_query: 5
  max_iterations: 3
  max_researcher_calls_per_cycle: 3
  temperature: 0.4
  verbose: false
```

## 3. Run

Minimal run:

```bash
python -m mrllama run --target 192.168.56.101
```

Verbose debug run (prints full structured JSON runtime events to the console):

```bash
python -m mrllama run --target 192.168.56.101 --debug
```

With explicit LM Studio host/model at runtime:

```bash
python -m mrllama run --target 192.168.56.101 --llm-host 127.0.0.1 --llm-port 1234 --llm-model qwen2.5-7b-instruct --embedding-model text-embedding-nomic-embed-text-v1.5
```

With custom config:

```bash
python -m mrllama run --target 192.168.56.101 --config config/lmstudio.example.yaml
```

With a run name prefix:

```bash
python -m mrllama run --target 192.168.56.101 --run-name nightly-lab
```
- This name will create a separate directory for run data to be saved to.

### Instructor RAG functions
Build or refresh the RAG index before running:

```bash
python -m mrllama rag-index --config config/lmstudio.example.yaml --llm-host 127.0.0.1 --llm-port 1234 --embedding-model text-embedding-nomic-embed-text-v1.5
```

Force full rebuild:

```bash
python -m mrllama rag-index --config config/lmstudio.example.yaml --force-rebuild
```

RAG index rebuild options can also be set from within config. This setting is solely for PenHeal's Instructor-style RAG database, and not the AttackGraph database which handles these settings differently.

### AttackGraph (AG) server options
The AG server has 3 options that can be used to perform AG related actions.

#### Database initialisation
To initialise the database from a set of JSON formatted AttackGraphs, use the following:
```bash
python -m mrllama.attackgraph.server initialise \<directory name\> \<config YAML file\>
```
This compiles all AttackGraphs into a singular JSON database file, which stores all path information, including the calculated embeddings. This initialisation may take a while if using a slower embedding model.

Do note that initialisation should be run for each different embedding model used.

#### Database file merging
In the case that you may wish to merge two or more separate JSON database files using the same embedding model, use the following:
```bash
python -m mrllama.attackgraph.server merge \<database directory\>
```
This function is particularly useful for including new walkthroughs into the larger database when combined with the output from database initialisation.

#### Running the server
To start the server using a defined configuration file (in the same format as the typical run format), use the following:
```bash
python -m mrllama.attackgraph.server run \<database JSON file\> \<port\> \<config YAML file\> \<--debug\>
```
The ```--debug``` option enables the Flask API debug mode for development, but only use this if necessary. The server will then start up on the loopback address attached to the port specified, loading the database file provided.

## 4. Run Output

Each run creates a timestamped folder under `runs/` containing:
- If `--run-name` is supplied, the folder name is prefixed with that identifier.
- `attack_plan.json`
- `command_log.json`
- `findings.json`
- `summary.md`
- `events_YYYYMMDD_HHMMSS.jsonl` (structured run log)

Structured run logs include:
- Agent model inputs and outputs
- Tool call inputs and outputs
- Executed commands and their stdout/stderr/exit codes
- RAG retrieval index metadata with the first 80 characters of each retrieved chunk

Runtime console behavior:
- Default (`python -m mrllama run ...`): concise operator-facing updates are shown, including
	executor task starts, command execution start/completion, truncated command output previews,
	and RAG retrieval previews with index metadata and first 10 words.
- Debug (`--debug`): full JSON structured event stream is echoed to stdout (original verbose behavior).

`mrllama rag-index` also creates a timestamped run folder under `runs/` with a dedicated
`rag_index_YYYYMMDD_HHMMSS.jsonl` log file.

The RAG index is persisted under the configured `rag.vectorstore_dir` (default `rag_index/`).

# Disclaimer
This code should only be used for research and educational purposes. Do not attack machines that you are not authorised to, and take proper precautions to ensure that your testing environments are set up in a way that minimises the risk of agents attacking outside of scope.