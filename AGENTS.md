# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, ...) working in this repo.
The human-facing overview, design rationale and the staged roadmap live in
[README.md](README.md); read its "Design decisions" and "Roadmap" sections before
starting a roadmap stage.

## What this project is

A **learning project**: an incident-investigation agent (answers "why is production
broken?" over mock logs, metrics and deploys) built from first principles so every
layer of a tool-using LLM agent is visible: the agentic loop, tool design, context
engineering, tracing, cost. The point is understanding, so clarity beats features.

## Ground rules

- **Standard library only in production code.** No Anthropic SDK, no agent framework,
  no MCP library. When a stage needs one (MCP's JSON-RPC, a ClickHouse client),
  hand-roll the minimal version. The one allowed dependency is
  `github.com/stretchr/testify`, and only in tests. Ask before adding any other.
- **One roadmap stage at a time.** Don't build ahead of the current stage or add
  speculative abstractions "for later".
- **Comments explain why and which agent concept the code shows**, not what the code
  does. Follow the existing style: each package doc comment ties the package to a
  concept and, where relevant, a roadmap stage.
- **Prompts and tool descriptions are behavior.** The system prompt (`internal/agent`),
  tool `Description` strings (`internal/tools`) and the `submit_report` schema
  (`internal/agent/report.go`) are read by the model. Treat
  changes to them as behavior changes and mention them in your summary.
- **Don't leak the answer.** Never put any scenario's root cause (the payments deploy,
  the pool timeout, inventory-db's storage, checkout's retries, or the fact that one day
  has no incident) into the system prompt, tool descriptions, the report schema or skills. The agent has
  to find it from the data, or the future evals stage measures nothing.
- **Keep README in sync** when flags, tool behavior, trace fields or step-log output
  change.

## Layout

```
cmd/agent/          CLI entrypoint; wires client, tools, store, tracer, runs one question
cmd/eval/           eval CLI: runs the agent over evals/ scenarios, prints a summary table
internal/agent/     the agentic loop + system prompt (agent.go), the submit_report tool and
                    Report type (report.go), stderr narration (steplog.go)
internal/claude/    raw-HTTP Anthropic Messages API client (also works with Ollama)
internal/tools/     tool JSON-schema definitions + handlers, Registry for name lookup
internal/data/      loads data/*.json into an in-memory Store
internal/trace/     one JSONL event per LLM/tool call, written to traces/
internal/eval/      scenario loading, report grading, trace measurements, summaries
evals/<scenario>/   scenario.json: dataset, "now", question phrasings, expected answer;
                    data/: the scenario's dataset (payments-pool-timeout uses data/)
evals/results/      eval results JSON, one file per eval run
scripts/gen_data.py generates every scenario's dataset, one definition per scenario
skills/             stage 3 placeholder
```

## Commands

```
python3 scripts/gen_data.py                    # reproduces every committed, pinned dataset
gofmt -l . && go vet ./... && go test -race ./...   # same checks as CI
go run ./cmd/agent -now 2026-08-24T09:00:00Z -v 2 "why did checkout error rate spike yesterday afternoon?"
go run ./cmd/eval -base-url http://localhost:11434 -model qwen3-coder   # all scenarios, local model
```

- Tool tests run against the real `data/*.json` and work out the incident day from
  the `payments v2.14.0` deploy. Never hardcode dates in those tests.
- Datasets are committed and **pinned**: `data/*.json` (the payments incident on
  2026-08-23) and `evals/<scenario>/data/*.json`, each on its own day with its own seed.
  Running the generator without arguments reproduces all of them exactly, and must leave
  `data/*.json` byte-identical. Always run the agent with a `-now` the morning after the
  dataset's day (`-now 2026-08-24T09:00:00Z` for `data/`; each scenario.json has its
  own); without it, "yesterday" is a day with no data. Never commit data generated with
  `--date`.
- A new scenario is a definition in `scripts/gen_data.py` plus a hand-written
  `evals/<name>/scenario.json`. Log messages in a definition are evidence: they show
  symptoms the way a service would log them, and none of them states the root cause.
- Running the agent calls a real model: against Anthropic it needs `ANTHROPIC_API_KEY`
  and costs money, so don't run it unless asked. A local Ollama model works via
  `-base-url http://localhost:11434 -model qwen3-coder` (see README).
- Evals run the agent once per question per repeat, so the same cost rule applies: don't
  run them against Anthropic unless asked.
- `evals/*/scenario.json` holds the expected answers. Nothing in it may reach the agent's
  prompts, tool descriptions or skills; it's read only by the grader.
- `-v 2` prints everything that enters the context window (system prompt, tool
  definitions, tool results). Use it when debugging agent behavior.

## Git workflow

- **Never commit or push directly to `main`.** All changes go through a pull request.
- Branch off an up-to-date `main` with a short descriptive name (e.g. `log-grouping`,
  `skills-loader`). Keep one topic per branch, roughly one roadmap step or refactor.
- Keep each commit focused, with a message that says what changed and why.
- Open the PR with `gh pr create`. In the description, summarize the change and call
  out any behavior changes (system prompt, tool descriptions, tool output shape).
- CI (`.github/workflows/test.yml`) runs `gofmt`, `go vet` and `go test -race` on
  every PR. Run the same checks locally before pushing, and the PR must be green
  before it's merged.
- Commit, push and open PRs only when the user asks. Never merge a PR yourself.

## Testing conventions

- Use testify: `require` for preconditions whose failure makes the rest of the test
  meaningless (errors, lengths before indexing), `assert` for everything else.
  Inside goroutines the test didn't start itself (e.g. `httptest` handlers), use only
  `assert`, because `require` calls `t.FailNow`, which must run on the test goroutine.
- Define interfaces on the consumer side (e.g. `agent.LLM`), and give them only the
  methods the consumer calls.
- Fake external boundaries (the model API) with small hand-written fakes that replay
  scripted responses and record requests. See `fakeLLM` in
  `internal/agent/agent_test.go`. Don't fake our own code: loop tests use the real
  tool registry against a tiny in-memory `data.Store`.
- Tests never call a real model or the network.

## The mock incidents (for writing tests, not prompts)

The default dataset (`data/`, used by the tool tests): a `payments` deploy (`v2.14.0`, 14:31 UTC on 2026-08-23) drops the DB pool
timeout from 5000ms to 500ms. Payments times out acquiring connections, `checkout`
(a synchronous caller) errors and retries, and `frontend` returns 503s. A rollback
(`v2.14.1`) fixes it. `inventory` / `inventory-db` stay healthy as a control group.

The other eval scenarios each break a shortcut the first one allows (details in each
`evals/<name>/scenario.json`):

- `inventory-db-saturation`: inventory-db's storage saturates with no deploy behind it,
  minutes after a harmless checkout deploy. Tests blaming the latest deploy.
- `checkout-retry-storm`: a checkout deploy's retries overload a healthy inventory.
  The service with the worst metrics isn't the one that changed.
- `quiet-day`: routine deploys and background errors, no incident. The expected report
  is empty.
