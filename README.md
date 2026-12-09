# OMP Multi-Agent Attribution

A reference implementation and conformance tests for multi-agent attribution under the [Open Memory Protocol](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol) (OMP).

Six pytest scenarios run against both:
- `omp_mock.py` — a 200-line in-memory `MemoryStore` that implements the proposal
- William Lyon's hub from OMP issue [#72](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol/issues/72) (`johnymontana/omp-shared-memory-relate`)

Built during the OMP Coding Sprint 2026-12-08, Group 5 (Shared memory and scoping).

## The gap

In SPEC v0.6.1 and RUNTIME v0.1, only the agent that calls `remember` can appear in `provenance` as a contributor to a memory. Peer agents whose turns shaped the memory have no representation. See the [implementation report](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol/issues) for the motivating scenario and spec analysis.

## Run the tests

### Against the mock (6 of 6 pass)

```
python3 -m pytest test_attribution.py -v
```

### Against William's hub (5 of 6 pass; 9.2 fails as expected)

```
cd .. && git clone https://github.com/johnymontana/omp-shared-memory-relate
cd omp-multi-agent-attribution
python3 -m pytest test_against_williams_hub.py -v -s
```

Or set `OMP_WILLIAMS_HUB_PATH` to any existing clone.

The failing test `test_9_2_multi_author_happy_path` is the evidence for the protocol-change proposal.

## The 6 scenarios

| # | Scenario | Mock | William's hub |
|---|---|---|---|
| 9.1 | Solo-author regression | PASS | PASS |
| 9.2 | Multi-author happy path | PASS | **FAIL** (gap) |
| 9.3 | Silent observer excluded | PASS | PASS |
| 9.4 | Forged provenance dropped | PASS | PASS |
| 9.5 | Recall surfaces full provenance | PASS | PASS |
| 9.6 | Revision carries own provenance | PASS | PASS |

## The proposal

Two small additions, mostly vocabulary:

1. Add `contributed` to SPEC §3.1's example contribution list (field is already open-ended)
2. Add `collaborating_agents: string[]` to RUNTIME §4.6 `SessionContext` — harness-populated only, preserves the §1.2 trust boundary

When present, the memory system writes one `{kind: agent, contribution: contributed}` entry per listed id, in addition to the `authored` entry for the caller.

## License

Apache-2.0 — same as OMP itself.
