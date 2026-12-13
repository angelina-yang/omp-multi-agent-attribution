"""OMP multi-agent attribution tests.

Six scenarios from Section 4 of omp-multi-agent-attribution-spec.md.
These tests are the contract. William's Neo4j hub and Shu's curation
layer can run against them by swapping MemoryStore for an HTTP adapter.
"""

import pytest

from omp_mock import MemoryStore, SessionContext, RememberRequest, RecallRequest


@pytest.fixture
def store():
    return MemoryStore()


def test_9_1_single_author_regression(store):
    """Solo agent still gets provenance[authored, instructed]."""
    session = SessionContext(session_id="s1", user_id="jordan", agent_id="A")
    resp = store.remember(RememberRequest(body="Postgres chosen", session=session))
    mem = store.lookup(resp.identifier).results[0]
    ids = [(p.id, p.contribution) for p in mem.provenance]
    assert ("A", "authored") in ids
    assert ("jordan", "instructed") in ids
    assert len(mem.provenance) == 2


def test_9_2_multi_author_happy_path(store):
    """Caller A plus collaborators B, C all appear in provenance."""
    session = SessionContext(
        session_id="s2", user_id="jordan", agent_id="A",
        collaborating_agents=["B", "C"],
    )
    resp = store.remember(RememberRequest(body="Team chose Postgres", session=session))
    mem = store.lookup(resp.identifier).results[0]
    ids = [(p.id, p.contribution) for p in mem.provenance]
    assert ("A", "authored") in ids
    assert ("B", "contributed") in ids
    assert ("C", "contributed") in ids
    assert ("jordan", "instructed") in ids
    assert len(mem.provenance) == 4


def test_9_3_silent_observer_not_attributed(store):
    """Agent D is in the channel but not in collaborating_agents; must not appear."""
    session = SessionContext(
        session_id="s3", user_id="jordan", agent_id="A",
        collaborating_agents=["B", "C"],   # D omitted
    )
    resp = store.remember(RememberRequest(body="...", session=session))
    mem = store.lookup(resp.identifier).results[0]
    ids = {p.id for p in mem.provenance}
    assert "D" not in ids


def test_9_4_agent_cannot_forge_provenance(store):
    """A provenance field in the request body is dropped. Only SessionContext is trusted."""
    session = SessionContext(session_id="s4", user_id="jordan", agent_id="A")
    req = RememberRequest(body="...", session=session)
    # Simulate an agent trying to sneak a forged contributor in via extra attrs.
    # The gate reads SessionContext only; any extra field in RememberRequest is ignored.
    req.__dict__["provenance"] = [{"id": "ceo", "kind": "human", "contribution": "approved"}]
    resp = store.remember(req)
    mem = store.lookup(resp.identifier).results[0]
    assert all(p.id != "ceo" for p in mem.provenance)


def test_9_5_recall_returns_attribution(store):
    """Recall surfaces the full provenance array, not a summary."""
    session = SessionContext(
        session_id="s5", user_id="jordan", agent_id="A",
        collaborating_agents=["B"],
    )
    store.remember(RememberRequest(body="API uses Postgres", tags=["db"], session=session))
    results = store.recall(RecallRequest(query="Postgres", tags=["db"], session=session)).results
    assert len(results) == 1
    prov = results[0].memory.provenance
    assert any(p.id == "B" and p.contribution == "contributed" for p in prov)


def test_9_6_revise_each_revision_has_own_provenance(store):
    """A new revision gets its own provenance built from the revise call's SessionContext.
    The old revision is preserved with its original provenance."""
    session1 = SessionContext(
        session_id="s6a", user_id="jordan", agent_id="A", collaborating_agents=["B"])
    r1 = store.remember(RememberRequest(body="v1", session=session1))

    session2 = SessionContext(
        session_id="s6b", user_id="jordan", agent_id="A", collaborating_agents=["C"])
    r2 = store.remember(RememberRequest(
        body="v2", session=session2, identifier=r1.identifier, supersedes=[r1.rev]))

    head = store.lookup(r1.identifier).results[0]
    old = store.lookup(r1.identifier, rev=r1.rev).results[0]

    head_ids = {p.id for p in head.provenance}
    old_ids = {p.id for p in old.provenance}

    assert "C" in head_ids and "B" not in head_ids   # new revision: C contributed
    assert "B" in old_ids and "C" not in old_ids     # old revision: B contributed


def test_9_7_revision_alone_drops_contributed(store):
    """r1 by {A, B}. r2 by A alone, no `collaborating_agents` on r2's session.
    r2 provenance has no B entry. Default behavior: no auto-carry. The harness
    did not name B on r2, so the system does not infer B is still a contributor.
    Answers the carry-forward question raised on OMP #93 (Oliver Zahn, 2026-12-12):
    symmetric with §6.9's `verified` rule in the opposite direction."""
    session1 = SessionContext(
        session_id="s7a", user_id="jordan", agent_id="A", collaborating_agents=["B"])
    r1 = store.remember(RememberRequest(body="v1", session=session1))

    session2 = SessionContext(
        session_id="s7b", user_id="jordan", agent_id="A")   # B not named
    store.remember(RememberRequest(
        body="v2 with B's phrasing still present",
        session=session2, identifier=r1.identifier, supersedes=[r1.rev]))

    head = store.lookup(r1.identifier).results[0]
    head_ids = {p.id for p in head.provenance}
    assert "B" not in head_ids, (
        "No auto-carry: without B in SessionContext.collaborating_agents, "
        "B's contribution does not inherit to the new revision."
    )


def test_9_8_revision_can_name_carry_forward(store):
    """r1 by {A, B}. r2 by A, SessionContext explicitly includes B because
    B's shaping persists in r2's body. r2 has a FRESH `contributed` entry for B,
    dated at r2's own write time (not r1's). Carry-forward is possible but
    requires a harness decision, never automatic."""
    session1 = SessionContext(
        session_id="s8a", user_id="jordan", agent_id="A", collaborating_agents=["B"])
    r1 = store.remember(RememberRequest(body="v1", session=session1))

    session2 = SessionContext(
        session_id="s8b", user_id="jordan", agent_id="A", collaborating_agents=["B"])
    store.remember(RememberRequest(
        body="v2 with B's wording kept",
        session=session2, identifier=r1.identifier, supersedes=[r1.rev]))

    head = store.lookup(r1.identifier).results[0]
    old = store.lookup(r1.identifier, rev=r1.rev).results[0]

    head_b = [p for p in head.provenance if p.id == "B"]
    old_b = next(p for p in old.provenance if p.id == "B")
    assert len(head_b) == 1
    assert head_b[0].contribution == "contributed"
    assert head_b[0].at != old_b.at, (
        "r2's B entry must be a fresh contributor entry at r2's write time, "
        "not a copy of r1's entry."
    )
