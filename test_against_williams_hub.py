"""Run the 6 attribution scenarios against William Lyon's hub (issue #72).

Uses his in-memory FakeStore so no Neo4j or FastAPI is needed. Calls
Hub.remember / recall / lookup directly, which is the same gate HTTP wraps.

To run:
    git clone https://github.com/johnymontana/omp-shared-memory-relate ../omp-shared-memory-relate
    python3 -m pytest test_against_williams_hub.py -v -s

Or set OMP_WILLIAMS_HUB_PATH to an existing clone.

Principal mapping (his seed):
  Our A (caller agent) -> agent:atlas
  Our B (peer agent)   -> agent:beacon
  Our jordan (human)   -> user:alice  (atlas's acts_for)

Failing tests are evidence for the protocol-change proposal.
Each test prints the resulting provenance so the issue body can quote it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_default = Path(__file__).resolve().parent.parent / "omp-shared-memory-relate"
WILLIAMS_REPO = Path(os.environ.get("OMP_WILLIAMS_HUB_PATH", str(_default)))

if not (WILLIAMS_REPO / "src" / "openmem").exists():
    pytest.skip(
        f"William's hub not found at {WILLIAMS_REPO}. "
        f"Clone it as a sibling: cd .. && git clone "
        f"https://github.com/johnymontana/omp-shared-memory-relate "
        f"or set OMP_WILLIAMS_HUB_PATH.",
        allow_module_level=True,
    )

sys.path.insert(0, str(WILLIAMS_REPO / "src"))
sys.path.insert(0, str(WILLIAMS_REPO))

from openmem.hub.service import Hub  # noqa: E402
from openmem.hub.seed import seed as seed_fn  # noqa: E402
from tests.fake_store import FakeStore  # noqa: E402


@pytest.fixture
def hub():
    store = FakeStore()
    h = Hub(store, settings=None)
    seed_fn(h)
    return h


def _remember(hub, pid, body, **kwargs):
    req = {"body": body, **kwargs}
    resp = hub.remember(pid, req)
    if resp.get("receipt", {}).get("outcome") == "rejected":
        return None, resp
    look = hub.lookup(pid, {"identifier": resp["identifier"]})
    mem = look["results"][0]["memory"]
    return mem, resp


def _print_prov(label, prov):
    print(f"\n  [{label}] provenance:")
    for p in prov:
        print(f"    - id={p.get('id')!r} kind={p.get('kind')!r} contribution={p.get('contribution')!r}")


def test_9_1_single_author_regression(hub):
    """Solo-agent authored + instructed human via provenance_hint. Expected PASS."""
    mem, _ = _remember(hub, "agent:atlas", "Postgres chosen",
                       provenance_hint=[{"id": "user:alice", "contribution": "instructed"}])
    prov = mem["provenance"]
    _print_prov("9.1", prov)
    ids = [(p["id"], p["contribution"]) for p in prov]
    assert ("agent:atlas", "authored") in ids
    assert ("user:alice", "instructed") in ids


def test_9_2_multi_author_happy_path(hub):
    """Peer agent beacon should appear. Expected FAIL (no peer-agent concept in RUNTIME v0.1)."""
    mem, _ = _remember(hub, "agent:atlas", "Team chose Postgres",
                       provenance_hint=[
                           {"id": "user:alice", "contribution": "instructed"},
                           {"id": "agent:beacon", "contribution": "contributed"},
                       ])
    prov = mem["provenance"]
    _print_prov("9.2", prov)
    ids = [p["id"] for p in prov]
    assert "agent:beacon" in ids, (
        "GAP: RUNTIME v0.1 has no way to record a peer agent's contribution. "
        "This is the proposal's reason to exist."
    )


def test_9_3_silent_observer_not_attributed(hub):
    """Peer agent not mentioned anywhere must not appear. Trivially PASSES on his hub
    because there is no path to insert a peer agent at all."""
    mem, _ = _remember(hub, "agent:atlas", "quiet turn",
                       provenance_hint=[{"id": "user:alice", "contribution": "instructed"}])
    prov = mem["provenance"]
    _print_prov("9.3", prov)
    ids = {p["id"] for p in prov}
    assert "agent:beacon" not in ids


def test_9_4_forgery_dropped_by_gate(hub):
    """Hint a human that is NOT atlas's acts_for. His gate drops it. Expected PASS."""
    mem, _ = _remember(hub, "agent:atlas", "forgery attempt",
                       provenance_hint=[
                           {"id": "user:alice", "contribution": "instructed"},
                           {"id": "user:bob", "contribution": "approved"},
                       ])
    prov = mem["provenance"]
    _print_prov("9.4", prov)
    ids = {p["id"] for p in prov}
    assert "user:bob" not in ids


def test_9_5_recall_returns_full_provenance(hub):
    """Recall carries the full provenance array, not a summary. Expected PASS."""
    _, resp = _remember(hub, "agent:atlas", "API uses Postgres", tags=["db"],
                       provenance_hint=[{"id": "user:alice", "contribution": "instructed"}])
    results = hub.recall("agent:atlas", {"query": "Postgres", "tags": ["db"]})["results"]
    assert results, "recall returned nothing"
    prov = results[0]["memory"]["provenance"]
    _print_prov("9.5", prov)
    assert any(p["id"] == "agent:atlas" for p in prov)
    assert any(p["id"] == "user:alice" for p in prov)


def test_9_6_revision_has_own_provenance(hub):
    """A new revision carries its own provenance. Old revision's provenance preserved.
    Expected PASS on the single-agent axis; the peer-agent axis is covered by 9.2."""
    _, resp1 = _remember(hub, "agent:atlas", "v1",
                         provenance_hint=[{"id": "user:alice", "contribution": "instructed"}])
    _, resp2 = _remember(hub, "agent:atlas", "v2",
                         identifier=resp1["identifier"], supersedes=[resp1["rev"]],
                         provenance_hint=[{"id": "user:alice", "contribution": "edited"}])
    head = hub.lookup("agent:atlas", {"identifier": resp1["identifier"]})["results"][0]["memory"]
    old = hub.lookup("agent:atlas", {"identifier": resp1["identifier"], "rev": resp1["rev"]})["results"][0]["memory"]
    _print_prov("9.6 head (v2)", head["provenance"])
    _print_prov("9.6 old (v1)", old["provenance"])
    assert head["rev"] == resp2["rev"]
    assert old["rev"] == resp1["rev"]
    assert any(p.get("contribution") == "edited" for p in head["provenance"])
    assert any(p.get("contribution") == "instructed" for p in old["provenance"])
    assert not any(p.get("contribution") == "edited" for p in old["provenance"])
