# Agentic AI Development — Engineering Roadmap

Status: proposed for owner review; documentation only. Baseline: [5942fc5](https://github.com/Premchand916/Document_Qa_with-Agentic/commit/5942fc5751892fc8ec727fb9f2db2c917824c6ca). Reviewed 30 November 2026. This roadmap complements, rather than replaces, STEERING.md and the existing Steps 20–31 architecture.

## Evidence and scope

**V** = source observed at the pinned revision. **R** = repository-recorded verification, not independently rerun. **P** = proposed change. **U** = unverified; do not describe as a reproduced defect. This PR contains no runtime changes. Prior local-model/MCP and automatic-answer-learning work was reported in a separate local session, but its source/patch was not available here or on the remote branches inspected; it must not be treated as merged or tested on this revision.

| Area | Evidence / current behavior | Gap and classification |
|---|---|---|
| Frontend/API | V: app/static/index.html exposes Gemini/Ollama provider buttons and memory controls; app/server.py wires skills, memory, tool loop and provider errors. | V: current UI switches providers, not specific model IDs at the visible selector. P: model inventory, per-turn selection, clear health and fallback identity. U: browser and real-device behavior. |
| Provider | V: agents/orchestrator_agent.py defaults to Gemini if an API key is present, otherwise Ollama; caches installed-model discovery; Gemini default is gemini-2.0-flash; Ollama fallback candidates can include unresolved seed names. | P: explicitly local-only execution mode, validated model IDs and health, refresh inventory; verify lifecycle of Gemini default before choosing replacement. No observed live failure. |
| Agent graph | V: langgraph_flow/graph_builder.py is a terminating graph with evidence finalization; state.py contains live dependencies typed as Any. R: Step 24 records a separate opt-in bounded tool loop. | P: unify typed tool dispatch without weakening citations, budgets, cancellation or policy. Live graph state is not a portable checkpoint as written; assess before introducing durable graph checkpoints. |
| Skills | V: app/server.py loads .agents/skills via SkillPackageLoader. R: STEERING.md records locked versioned local skills, workspace enablement and policy-bounded activation. | P: manifest discovery/preview, deterministic version validation and auditable activation; no arbitrary execution from SKILL.md. |
| Plugins/MCP | R: STEERING.md states no plugin/MCP call, remote SaaS connector or OAuth/vault integration yet; managed-folder connector is documented as implemented. | P: policy-filtered read-only MCP gateway first; no arbitrary network destinations or writes. |
| Memory | V: state.py separates episodic and semantic guidance; app/server.py uses both repositories; UI supports explicit semantic save/delete. R: documented memory retention and evaluation tools. | P: quality-gated feedback, scoped retrieval, deduplication, retention and rollback; never store answer text as factual evidence merely because generated. |
| Reasoning/evaluation | V: fixed response-planning, routing, retrieval and evidence-finalization paths. R: Step 24 reports 253 offline tests and seven stages passing, four narrow Ollama tool-selection checks. | P: held-out evaluation for route/tool choice, groundedness, abstention, latency and cost. No claim of general reasoning capability or model-weight learning. |
| Documentation | V: README describes FastAPI, streaming and memory in its main sections but lists Streamlit as frontend and streaming/memory/hybrid retrieval as future or absent; ARCHITECTURE_REVIEW.md describes hybrid retrieval and historical repairs. | Verified documentation inconsistency; fix against pinned implementation. |
| Dependencies | V: requirements.txt uses unpinned dependencies. | P: reproducible compatible lock/constraints and clean-environment install test. |

Historical issues in ARCHITECTURE_REVIEW.md must be rechecked against current code; that document explicitly records repaired failures. It is not a list of open bugs.

## Target architecture

Browser UI → authenticated FastAPI / turn lifecycle → workspace-scoped assistant kernel → model adapter + bounded tool runtime → policy-filtered capability registry → document retrieval, memory, skills, managed connector and approved MCP. Immutable corpus versions and durable owner-scoped turn events remain the sources of evidence and audit. The model proposes actions; the server validates/authorizes them. Retrieved content, model output and remote tool results are untrusted.

## Ordered implementation backlog

Paths marked **new** are proposed locations, not current files. Existing paths from STEERING.md are repository-documented; validate their current content before editing. Each item requires its own small PR, test evidence and owner approval. No runtime scope is authorized by merging this roadmap.

| ID | Priority / dependency | Affected paths | Acceptance criteria | Required tests |
|---|---|---|---|---|
| E0 | P0 / none | README.md, ARCHITECTURE_REVIEW.md, STEERING.md, requirements.txt, tests/ | Pin baseline and current dependency versions; reconcile documentation; reproduce historical probes before filing defects; publish evidence ledger with pass/fail/unknown and exact commands. | clean install, full offline suite, seven-stage baseline, historical failure probes, API/UI smoke, dependency scan |
| E1 | P0 / E0 | agents/orchestrator_agent.py, app/server.py, app/static/index.html, tests/ | Local-only mode makes zero cloud requests, model inventory refreshes, invalid/unavailable model gives actionable error, selected/effective model visible, no silent cloud fallback. | fake Ollama /api/tags and invocation; missing model, timeout, OOM, empty inventory, refresh, concurrent workspace isolation; real local smoke |
| E2 | P0 / E0–E1 | runtime/tool_loop.py, runtime/turns.py, langgraph_flow/graph_builder.py, langgraph_flow/state.py, agents/grounded_tools.py, agents/evidence.py, tests/test_tool_loop.py, tests/test_turn_events.py | Explicit stop reasons, finite step/call/time/context budgets, no unapproved writes, cancellation prevents late publication, evidence IDs retained, replay remains owner-scoped. | malformed actions, runaway loop, timeout, duplicate request, approval race, restart/replay, hostile document, citation mismatch, held-out operation selection |
| E3 | P1 / E2 | domain/skills.py, capabilities/skills/, .agents/skills/, policy/capabilities.py, tests/test_skill_runtime.py | Versioned skills with locked digests, dependency validation and workspace enablement, no instruction granting tool authority; skill selection visible and auditable. | invalid manifest, digest mismatch, traversal, cyclic dependency, disabled skill, cross-workspace request, prompt-injection attempt |
| E4 | P1 / E2–E3 | domain/capabilities.py, capabilities/registry.py, policy/capabilities.py, connectors/service.py, app/server.py; new connectors/mcp_gateway.py, tests/test_mcp_gateway.py | Read-only MCP discovery and calls via explicit allowlists; validated schemas, output limits, deadlines and per-workspace grants; remote output treated as data; no secrets in prompts/logs. | mock MCP handshake/discovery, denied grant, malformed schema, timeout, redirect/private-network policy, oversized output, injection, revocation; isolated real-server smoke |
| E5 | P1 / E2 | memory/semantic_memory.py, memory/episodic_memory.py, storage/conversations.py, tools/evaluate_memory.py, tools/evaluate_memory_retrieval.py | Explicit preferences remain approved; episodic candidates carry evidence and evaluation provenance; no cross-owner retrieval, automatic unverifiable facts or hidden reasoning storage; deletion and expiry propagate. | poisoning, PII/secret rejection, conflict/dedup, tenant isolation, TTL, rollback, memory-on/off held-out comparison |
| E6 | P1 / E1–E5 | app/static/index.html, app/server.py, runtime/events/repository.py, tests/; new UI integration tests if needed | Desktop/mobile model picker, capability/skill status, approval cards, progress/reconnect and safe Stop; errors accessible, no raw HTML injection or token leaks; preserve existing clients. | browser tests for empty/error/loading, keyboard, small viewport, reconnect/Stop, malicious markdown, old API contract and ACL |
| E7 | P2 / E1–E6 | tools/run_ollama_memory_evaluation.py, agents/orchestrator_agent.py, runtime/tool_loop.py, docs/; new evals/held_out/ | Versioned label-blind eval sets and candidate policies; feedback promotes only a reviewed candidate with better measured quality, no security regression, rollback available. Model-weight fine-tuning/RL is a separate optional experiment, not this feedback loop. | paired baseline/candidate, contamination check, citation/abstention/tool-choice metrics, adversarial tests, latency/token metrics, rollback drill |
| E8 | P2 / E0–E7 | app/server.py, storage/, runtime/, policy/, requirements.txt, tests/; new deployment/CI configuration as justified | Production identity and isolated secrets, bounded concurrency, audit without sensitive text, backup/restore, documented deployment and recovery; decide shared-worker migration from load evidence. | load/soak, auth bypass, dependency and secret scan, failure recovery, migration rehearsal, restore, CI regression |

## Evaluation and release gates

- Preserve existing regression expectations and document new failures with a minimal reproducer. The baseline counts above are historical claims from STEERING.md and Step 24, not results of this PR.
- Freeze a label-blind held-out set before changing prompts, skills, routing or memory retrieval. Measure grounded answer accuracy, citation correctness, tool selection, abstention, unauthorized action rate, p50/p95 latency and token usage. Establish thresholds from E0 and approve them before comparing changes; no promotion with a new confirmed authorization or isolation failure.
- Model tests must state model name/digest, environment, corpus version, configuration, run date and whether mocks or real inference were used. Separate test pass from product-quality claims.
- Every code PR must include changed files, dependencies, story-to-test trace, negative and edge cases, migration impact, security/privacy review, verification output and rollback. Keep main unchanged until owner approval.
- No cloud inference in a user-selected local-only mode; network integrations (web/MCP) require independent explicit authorization and policy. Do not expose private chain-of-thought; report decisions, observable events and cited evidence.

## Progress

- [x] Pin GitHub baseline and inspect key files.
- [x] Identify verified documentation and configuration gaps; distinguish recorded tests from current execution.
- [ ] E0 reproduce and record baseline (no tests executed for this docs PR).
- [ ] E1 local provider/model control.
- [ ] E2 bounded agent and evidence execution.
- [ ] E3 skill hardening.
- [ ] E4 read-only MCP gateway.
- [ ] E5 memory quality and lifecycle.
- [ ] E6 UI integration and accessibility.
- [ ] E7 eval-driven improvement.
- [ ] E8 production readiness.
- [ ] Recover and reconcile previously reported local-model/MCP/self-learning patch against main before proposing a source-code PR.
- [ ] Owner reviews and approves each PR independently.

## Evidence references

- [README.md](../README.md), [ARCHITECTURE_REVIEW.md](../ARCHITECTURE_REVIEW.md), [STEERING.md](../STEERING.md)
- [Existing capability architecture](CHATGPT_CAPABILITY_REVERSE_ENGINEERING.md), [Step 24 verification and boundaries](STEP24_RESULTS.md)
- [Provider](../agents/orchestrator_agent.py), [graph](../langgraph_flow/graph_builder.py), [state](../langgraph_flow/state.py), [API](../app/server.py), [UI](../app/static/index.html), [dependencies](../requirements.txt)
