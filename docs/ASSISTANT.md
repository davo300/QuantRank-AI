# Local research assistant

`quantrank-assist` asks a local tool-calling model to plan requests against the [research API](API.md). The model proposes actions and arguments. Pydantic validates each action against the research API schema, and the existing research engines produce the numerical results. The CLI emits a structured report rather than forwarding the model's generated prose.

## Run locally

Install the project, start the research API and stage the demo snapshot and ranking report as described in the [API guide](API.md). Start Ollama and make a tool-capable model available locally. Use `ollama show MODEL` to check the model's advertised capabilities. The CLI does not pull models. [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling)

```sh
export QUANTRANK_OLLAMA_MODEL='YOUR_LOCAL_TOOL_CALLING_MODEL'
quantrank-assist 'Read the test ranking for snapshot demo, ranking artifact demo, ridge model, at 2024-02-07T22:00:00Z.'
```

The default model server is `http://127.0.0.1:11434` and the default research API is `http://127.0.0.1:8000`. Set `QUANTRANK_OLLAMA_URL` and `QUANTRANK_RESEARCH_URL` for alternate loopback ports. `--model` overrides the environment setting. Provide artifact IDs, timestamps, and other settings in the prompt so the model can form the request.

## Tools and execution limits

| Tool | Purpose |
| --- | --- |
| `market_features` | Retrieve historical point-in-time features, coverage, and covariance |
| `rank_assets` | Return dated quantitative scores and explicit forecasts where available |
| `allocate_portfolio` | Construct hypothetical targets with solver diagnostics |
| `run_backtest` | Replay held-out signals and return benchmark-relative statistics |
| `explain_ranking` | Retrieve a verified dated SHAP explanation from an explained ranking artifact |
| `discover_assets` | Report unavailable until the discovery backend is implemented |

An assistant run has six tool attempts and a default 60-second end-to-end deadline. `--deadline` can set up to 300 seconds. Tool calls execute sequentially. Prompts, responses, and model context are bounded. The runner makes requests only to fixed routes on literal loopback HTTP origins, without proxies or redirects. It exposes no trading, filesystem, or arbitrary network tools. Client timeout bounds the assistant's wait and cannot cancel calculations already running in the research server.

The report contains per-call validated arguments, status, and evidence with available artifact hashes. Score and forecast fields remain distinct. Use matching settings and artifact provenance when comparing multiple backtest results. Standard error receives JSON event logs with run IDs, tool status, and timings. Prompts and evidence stay out of these logs. Exit status 0 means the planner finished with successful evidence and no failed tool calls. Exit status 2 covers partial results and no-evidence runs, while invalid CLI input exits nonzero.

## Verification

Run `python -m pytest tests/test_assistant.py` for scripted selection and native-protocol checks. The cases assert the selected research route, exact return forecast and artifact hash, no leakage of fabricated model prose, and explicit results for bad arguments, missing artifacts, unsupported discovery, timeouts, and exhausted budgets. These cases measure orchestration behavior with controlled planner outputs. Live-model tool selection quality depends on the operator's model and task.
