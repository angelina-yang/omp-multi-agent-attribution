"""OMP multi-agent attribution mock store.

In-memory implementation of the behavior rules in Section 3 of
omp-multi-agent-attribution-spec.md. Pure Python stdlib. No persistence,
no scope enforcement, no tombstones. Attribution only.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

Kind = Literal["human", "agent", "system"]
Contribution = Literal[
    "authored",
    "contributed",
    "instructed",
    "approved",
    "edited",
]


@dataclass
class Contributor:
    id: str
    kind: Kind
    contribution: Contribution
    at: Optional[str] = None


@dataclass
class SessionContext:
    session_id: str
    user_id: str
    agent_id: str
    collaborating_agents: list[str] = field(default_factory=list)
    origin: str = ""
    consent: Optional[str] = None


@dataclass
class RememberRequest:
    body: str
    session: SessionContext
    media_type: str = "text/plain"
    title: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    identifier: Optional[str] = None
    supersedes: list[str] = field(default_factory=list)


@dataclass
class Memory:
    identifier: str
    rev: str
    body: str
    media_type: str
    title: Optional[str]
    tags: list[str]
    provenance: list[Contributor]
    created_at: str


@dataclass
class Receipt:
    outcome: Literal["created", "updated", "rejected"]
    reason: Optional[str] = None


@dataclass
class RememberResponse:
    identifier: Optional[str]
    rev: Optional[str]
    receipt: Receipt


@dataclass
class RecallRequest:
    query: str
    session: SessionContext
    tags: list[str] = field(default_factory=list)
    limit: int = 10


@dataclass
class RecallResult:
    memory: Memory
    score: float


@dataclass
class RecallResponse:
    results: list[RecallResult]


@dataclass
class LookupResponse:
    results: list[Memory]
    error: Optional[str] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_rev() -> str:
    return uuid4().hex[:8]


def _build_provenance(session: SessionContext, at: str) -> list[Contributor]:
    """Build the provenance array from the SessionContext, never the request body.

    Spec 3.1.3:
      - caller.agent_id → authored
      - each collaborating_agents entry (deduped, excluding caller) → contributed
      - user_id → instructed
    """
    prov: list[Contributor] = [
        Contributor(id=session.agent_id, kind="agent", contribution="authored", at=at)
    ]
    seen = {session.agent_id}
    for peer in session.collaborating_agents:
        if peer in seen:
            continue
        seen.add(peer)
        prov.append(Contributor(id=peer, kind="agent", contribution="contributed", at=at))
    prov.append(Contributor(id=session.user_id, kind="human", contribution="instructed", at=at))
    return prov


class MemoryStore:
    """In-memory OMP mock store focused on attribution.

    State:
      - _revisions: {identifier: [Memory, ...]} in insertion order; last = head
      - _heads: {identifier: rev of current head}
    """

    def __init__(self) -> None:
        self._revisions: dict[str, list[Memory]] = {}
        self._heads: dict[str, str] = {}

    # -- remember ---------------------------------------------------------

    def remember(self, request: RememberRequest) -> RememberResponse:
        now = _now_iso()

        # Revise path
        if request.identifier is not None:
            if request.identifier not in self._revisions:
                return RememberResponse(
                    identifier=None, rev=None,
                    receipt=Receipt(outcome="rejected", reason="unknown_identifier"),
                )
            if not request.supersedes:
                return RememberResponse(
                    identifier=None, rev=None,
                    receipt=Receipt(outcome="rejected", reason="invalid"),
                )
            known_revs = {m.rev for m in self._revisions[request.identifier]}
            if not all(r in known_revs for r in request.supersedes):
                return RememberResponse(
                    identifier=None, rev=None,
                    receipt=Receipt(outcome="rejected", reason="invalid"),
                )
            new_rev = _short_rev()
            mem = Memory(
                identifier=request.identifier,
                rev=new_rev,
                body=request.body,
                media_type=request.media_type,
                title=request.title,
                tags=list(request.tags),
                provenance=_build_provenance(request.session, now),
                created_at=now,
            )
            self._revisions[request.identifier].append(mem)
            self._heads[request.identifier] = new_rev
            return RememberResponse(
                identifier=request.identifier, rev=new_rev,
                receipt=Receipt(outcome="updated"),
            )

        # Create path
        new_id = str(uuid4())
        new_rev = _short_rev()
        mem = Memory(
            identifier=new_id,
            rev=new_rev,
            body=request.body,
            media_type=request.media_type,
            title=request.title,
            tags=list(request.tags),
            provenance=_build_provenance(request.session, now),
            created_at=now,
        )
        self._revisions[new_id] = [mem]
        self._heads[new_id] = new_rev
        return RememberResponse(
            identifier=new_id, rev=new_rev,
            receipt=Receipt(outcome="created"),
        )

    # -- recall -----------------------------------------------------------

    def recall(self, request: RecallRequest) -> RecallResponse:
        q = request.query.lower() if request.query else ""
        tag_filter = set(request.tags or [])
        hits: list[tuple[str, Memory]] = []
        for identifier, head_rev in self._heads.items():
            mem = self._get_rev(identifier, head_rev)
            if mem is None:
                continue
            body_match = q in mem.body.lower() if q else True
            title_match = q in (mem.title or "").lower() if q else False
            if q and not (body_match or title_match):
                continue
            if tag_filter and not tag_filter.issubset(set(mem.tags)):
                continue
            hits.append((mem.created_at, mem))
        hits.sort(key=lambda t: t[0], reverse=True)
        results = [RecallResult(memory=m, score=1.0) for _, m in hits[: request.limit]]
        return RecallResponse(results=results)

    # -- lookup -----------------------------------------------------------

    def lookup(self, identifier: str, rev: Optional[str] = None) -> LookupResponse:
        if identifier not in self._revisions:
            return LookupResponse(results=[], error="not_found")
        if rev is None:
            head_rev = self._heads[identifier]
            mem = self._get_rev(identifier, head_rev)
            return LookupResponse(results=[mem] if mem else [], error=None if mem else "not_found")
        mem = self._get_rev(identifier, rev)
        if mem is None:
            return LookupResponse(results=[], error="not_found")
        return LookupResponse(results=[mem])

    # -- internals --------------------------------------------------------

    def _get_rev(self, identifier: str, rev: str) -> Optional[Memory]:
        for m in self._revisions.get(identifier, []):
            if m.rev == rev:
                return m
        return None
