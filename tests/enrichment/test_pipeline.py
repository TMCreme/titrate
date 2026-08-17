"""The wired pipeline: extract, match, check, score, persist — in that order.

``tests/enrichment/test_extraction.py`` owns the pipeline's *extraction* half —
supplier resolution, the one repair, the two transitions. This file owns
everything Wave 5 added to it, and the tests are of three kinds:

* **Scripted** tests drive :func:`ingest_and_extract` with a fake model client
  that refuses a call it was not given an answer for, so "the default cascade
  never makes a model call" and "consensus is not run unless asked for" are
  proven by construction rather than by counting afterwards.
* **Replay** tests run the real corpus through the committed fixtures. They are
  the only thing inside ``pytest`` that exercises ``fixtures/llm/consensus/``,
  which WAVE_4_REPORT §7 named as a gap for the adjudication fixtures.
* **A network test** replaces ``socket.connect`` with a guard and asserts on
  egress rather than on configuration. ``LLM__MODE=replay`` being set is a
  statement about a variable; zero outbound connections is a measurement.

The catalogue is seeded once for the module inside a transaction rolled back at
the end, for the reason ``test_matching.py`` gives: matching asserted against a
hand-built two-row catalogue would pass while the tier it describes resolved
nothing on the corpus the project is measured on.
"""

from __future__ import annotations

import contextlib
import json
import socket
from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
from pydantic import BaseModel
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from titrate.decision.confidence import (
    DEFAULT_AUTO_ACCEPT_MIN,
    Provenance,
    field_confidence,
    line_confidence,
    match_confidence,
)
from titrate.decision.confidence import (
    ConsensusOutcome as DecisionConsensusOutcome,
)
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent
from titrate.domain.models import CatalogueProduct, QuoteLine, Supplier
from titrate.domain.seed.catalogue import render_strength, seed_catalogue
from titrate.enrichment.extraction.consensus import (
    SUPPORTED_CONSENSUS_FIELDS,
    ConsensusService,
    consensus_schema,
)
from titrate.enrichment.extraction.schema import FieldProvenance, RawExtraction, RawLine
from titrate.enrichment.extraction.service import ExtractionService
from titrate.enrichment.matching.cascade import MatchingCascade
from titrate.enrichment.matching.types import MatchResult
from titrate.enrichment.pipeline import LineScore, LineScorer, ingest_and_extract
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.infra.llm.base import Effort, ModelCall, Purpose, StructuredResult, TextResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = REPO_ROOT / "fixtures" / "quotes"
MANIFEST = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
TRAIN = sorted(
    (quote for quote in MANIFEST["quotes"] if quote["split"] == "train"),
    key=lambda quote: str(quote["path"]),
)
CONSENSUS_BASELINE = REPO_ROOT / "eval" / "baselines" / "consensus.json"


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def catalogue(db_engine: Engine) -> Iterator[Session]:
    """The seeded WHO catalogue, on a transaction rolled back when the module ends."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        seed_catalogue(session)
        session.flush()
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture
def session(catalogue: Session) -> Iterator[Session]:
    """The seeded session, with this test's own writes undone at the end.

    A SAVEPOINT rather than a fresh transaction: re-seeding 346 products per test
    would cost more than the whole file, and a test that left a quote behind
    would change the next test's line numbering.
    """
    nested = catalogue.begin_nested()
    try:
        yield catalogue
    finally:
        if nested.is_active:
            nested.rollback()
        catalogue.expire_all()


@pytest.fixture
def product(session: Session) -> CatalogueProduct:
    """One seeded product carrying every component of the matching key, uniquely.

    Chosen by query rather than named, so a change to the WHO seed list fails
    here as "no unique product" instead of as a mysteriously unmatched line. The
    uniqueness matters: tier 1's equality is NULL-safe and its key is
    ``(inn, strength, unit, form)``, so a duplicated key would make the tier
    decline and the test would be measuring the wrong thing.
    """
    candidates = (
        session.execute(
            select(CatalogueProduct)
            .where(
                CatalogueProduct.strength_value.is_not(None),
                CatalogueProduct.strength_unit.is_not(None),
                CatalogueProduct.dosage_form.is_not(None),
            )
            .order_by(CatalogueProduct.inn_normalised)
        )
        .scalars()
        .all()
    )
    counted: dict[tuple[Any, ...], int] = {}
    for row in candidates:
        key = (row.inn_normalised, row.strength_value, row.strength_unit, row.dosage_form)
        counted[key] = counted.get(key, 0) + 1
    for row in candidates:
        key = (row.inn_normalised, row.strength_value, row.strength_unit, row.dosage_form)
        if counted[key] == 1:
            return row
    raise AssertionError("the seeded catalogue holds no product with a unique matching key")


# ------------------------------------------------------------------ test doubles


def make_call(purpose: Purpose, *, cost: str = "0.0100") -> ModelCall:
    return ModelCall(
        prompt_tokens=1000,
        completion_tokens=500,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal(cost),
        latency_ms=1234,
        model_id="claude-opus-5",
        purpose=purpose,
    )


class ScriptedLLM:
    """Answers extraction and consensus from a script, and refuses anything else.

    The refusal is the assertion. A cascade tier that reached for a model, or a
    second consensus call on a document that only warrants one, raises here
    rather than being noticed later in a bill.
    """

    def __init__(
        self,
        *extractions: RawExtraction,
        consensus_lines: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._extractions = list(extractions)
        self._consensus_lines = consensus_lines
        self.purposes: list[Purpose] = []
        self.schemas: list[type[BaseModel]] = []
        self.systems: list[str] = []
        self.users: list[str] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        self.purposes.append(purpose)
        self.schemas.append(schema)
        self.systems.append(system)
        self.users.append(user)
        if purpose == "consensus":
            if self._consensus_lines is None:
                raise AssertionError("a consensus call was made and none was scripted")
            return StructuredResult(
                value=schema(lines=list(self._consensus_lines)),
                call=make_call(purpose, cost="0.0200"),
            )
        if not self._extractions:
            raise AssertionError(
                f"unexpected extra model call (purpose={purpose!r}); "
                f"the client had already answered {len(self.purposes) - 1}"
            )
        return StructuredResult(value=self._extractions.pop(0), call=make_call(purpose))

    async def text(
        self, *, system: str, user: str, effort: Effort = "low", purpose: Purpose
    ) -> TextResult:  # pragma: no cover - nothing here uses the text API
        raise AssertionError("the pipeline must not use the text completion API")

    @property
    def call_count(self) -> int:
        return len(self.purposes)


def field_provenance(field: str, provenance: str = "verbatim") -> FieldProvenance:
    return FieldProvenance(field=field, provenance=provenance, span=None)  # type: ignore[arg-type]


def raw_line(**fields: Any) -> RawLine:
    provenance = [
        field_provenance(name) for name in fields if name != "line_no" and fields[name] is not None
    ]
    nulls = {name: None for name in RawLine.model_fields if name != "provenance"}
    return RawLine(**{**nulls, **fields}, provenance=provenance)


def raw_extraction(*lines: RawLine) -> RawExtraction:
    return RawExtraction(
        supplier_ref=None,
        quote_ref="Q-1",
        currency="USD",
        provenance=[field_provenance("quote_ref"), field_provenance("currency")],
        lines=list(lines),
    )


def line_for(product: CatalogueProduct, *, line_no: int = 1, unit_price: str = "0.2500") -> RawLine:
    """A quoted line naming a seeded product by its exact key, so tier 1 resolves it."""
    return raw_line(
        line_no=line_no,
        product_text=product.inn,
        inn=product.inn,
        strength_value=render_strength(product.strength_value),
        strength_unit=product.strength_unit,
        dosage_form=product.dosage_form,
        pack_size="100",
        quantity=1000,
        unit_price=unit_price,
        currency="USD",
        incoterm="FOB",
        shelf_life_months=30,
    )


def unmatchable_line(line_no: int = 2) -> RawLine:
    """A line naming nothing in the catalogue. Tier NONE is the correct answer."""
    return raw_line(
        line_no=line_no,
        product_text="Zzyzx Compound X",
        inn="Zzyzx Compound X",
        quantity=10,
        unit_price="1.0000",
        currency="USD",
    )


def consensus_line(**overrides: Any) -> dict[str, Any]:
    """One line of a consensus answer, every field of the schema spelled out.

    Nothing on the consensus schema carries a default (see that module's
    docstring), so the nulls are written rather than inferred — the same reason
    the extraction builders in ``test_extraction.py`` do it.
    """
    line: dict[str, Any] = {"product_text": None}
    for name in SUPPORTED_CONSENSUS_FIELDS:
        line[name] = None
        line[f"{name}_source"] = None
    return {**line, **overrides}


def add_supplier(session: Session, email: str) -> Supplier:
    supplier = Supplier(
        name=f"Supplier {email}",
        email=email,
        country="KE",
        is_approved=True,
        persona=PersonaName.COOPERATIVE.value,
        persona_seed=1,
    )
    session.add(supplier)
    session.flush()
    return supplier


def confidence_scorer(settings: Settings) -> LineScorer:
    """The adapter the composition root owes the pipeline.

    ``enrichment/`` is layer 3 and ``decision/confidence.py`` is layer 4, so the
    pipeline takes the scorer as a parameter and this is what a caller passes.
    Eight lines, and they are the whole of the coupling: everything else about
    the scoring rule stays inside the pure module where it is unit-tested.
    """
    required = frozenset(settings.confidence.required_fields)

    def score(
        *,
        match: MatchResult,
        provenance: Mapping[str, str],
        consensus: Mapping[str, str],
    ) -> LineScore:
        return line_confidence(
            match_confidence(match),
            {name: field_confidence(cast(Provenance, label)) for name, label in provenance.items()},
            {name: DecisionConsensusOutcome(value) for name, value in consensus.items()},
            required_fields=required,
        )

    return score


def corpus_path(quote: Mapping[str, Any]) -> Path:
    return CORPUS / str(quote["path"])


def quote_with(source_type: str) -> Mapping[str, Any]:
    return next(quote for quote in TRAIN if quote["source_type"] == source_type)


def lines_of(session: Session, quote_id: UUID) -> list[QuoteLine]:
    return list(
        session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == quote_id).order_by(QuoteLine.line_no)
        )
        .scalars()
        .all()
    )


def detail_of(session: Session, quote_id: UUID) -> Mapping[str, Any]:
    event = session.execute(select(QuoteEvent).where(QuoteEvent.quote_id == quote_id)).scalar_one()
    return cast(Mapping[str, Any], event.payload["detail"])


@contextlib.contextmanager
def no_egress() -> Iterator[list[Any]]:
    """Fail any outbound connection that is not loopback.

    Loopback is allowed deliberately — the suite talks to PostgreSQL on
    127.0.0.1 — so what this measures is egress, which is what costs money.
    """
    attempts: list[Any] = []
    real_connect = socket.socket.connect

    def guard(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in {"127.0.0.1", "::1", "localhost"}:
            attempts.append(address)
            raise AssertionError(f"outbound connection attempted to {address!r}")
        real_connect(self, address)

    socket.socket.connect = guard  # type: ignore[method-assign, assignment]
    try:
        yield attempts
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]


# --------------------------------------------------------------------- matching


class TestMatchingIsWiredIn:
    async def test_every_line_it_can_match_gets_a_product_id_and_a_tier(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product), unmatchable_line()))

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        rows = lines_of(session, quote.id)
        assert [row.matched_product_id for row in rows] == [product.id, None]
        assert [row.match_tier for row in rows] == ["exact", "none"]
        # Every line carries a tier, including the one that resolved to nothing:
        # "no catalogue product" and "never looked" must not be the same NULL.
        assert all(row.match_tier is not None for row in rows)

    async def test_the_default_cascade_cannot_make_a_model_call(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        # The scripted client raises on any call beyond the one extraction it was
        # given, so a cascade that reached tier 3 or 4 fails here rather than in a
        # bill. AGENT_CONTRACT §3.1 and WAVE_4_REPORT §8: build_cascade is the only
        # way to get the paid tiers, and nothing defaults to it.
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product), unmatchable_line()))

        await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        assert llm.purposes == ["extraction"]
        assert [tier.tier.value for tier in MatchingCascade().tiers] == ["exact", "fuzzy"]

    async def test_the_trace_lands_in_the_one_transition_event(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        # quote_line has no column for similarity or candidates_considered
        # (WAVE_4_REPORT §7). The trace carries both, per tier attempted, and the
        # event payload is where it lives — still exactly one event per quote.
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product), unmatchable_line()))

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        events = (
            session.execute(select(QuoteEvent).where(QuoteEvent.quote_id == quote.id))
            .scalars()
            .all()
        )
        assert len(events) == 1
        matching = detail_of(session, quote.id)["matching"]
        assert matching["matched"] == 1
        assert matching["tiers"] == ["exact", "none"]
        assert matching["traces"][0]["similarity"] == 1.0
        assert matching["traces"][0]["product_id"] == str(product.id)
        assert [attempt["tier"] for attempt in matching["traces"][1]["attempts"]] == [
            "exact",
            "fuzzy",
        ]

    async def test_a_quote_whose_extraction_failed_twice_is_still_matched(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        # Matching is free, and a partially-read line still deserves a catalogue
        # identity: it is what the reviewer needs in order to fix the reading.
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        broken = raw_extraction(line_for(product, unit_price="-1"))
        llm = ScriptedLLM(broken, broken)

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        assert quote.status is QuoteStatus.IN_REVIEW
        assert [row.match_tier for row in lines_of(session, quote.id)] == ["exact"]


# -------------------------------------------------------------------- consensus


class TestConsensusIsWiredIn:
    async def test_it_is_not_run_unless_a_service_is_handed_in(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product)))

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        assert "consensus" not in llm.purposes
        consensus = detail_of(session, quote.id)["consensus"]
        assert consensus["checked"] is False
        assert consensus["disagreements"] == []

    async def test_it_asks_for_exactly_the_three_configured_fields_and_no_others(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(
            raw_extraction(line_for(product)),
            consensus_lines=[consensus_line()],
        )

        await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            consensus=ConsensusService(llm, settings=settings),
        )

        assert llm.purposes == ["extraction", "consensus"]
        assert settings.confidence.consensus_fields == [
            "unit_price",
            "quantity",
            "strength_value",
        ]
        # The schema is what the constrained decoder is held to, so it is the
        # binding statement of what was asked for — not the prose of the prompt.
        line_model = consensus_schema(settings.confidence.consensus_fields)
        asked = set(llm.schemas[1].model_fields["lines"].annotation.__args__[0].model_fields)  # type: ignore[union-attr]
        assert asked == {
            "product_text",
            "unit_price",
            "unit_price_source",
            "quantity",
            "quantity_source",
            "strength_value",
            "strength_value_source",
        }
        assert asked == set(line_model.model_fields["lines"].annotation.__args__[0].model_fields)  # type: ignore[union-attr]
        # Nothing outside the three is named to the model either.
        for absent in ("pack_size", "currency", "incoterm", "lead_time_days", "shelf_life_months"):
            assert absent not in llm.users[1]

    async def test_one_call_serves_a_whole_document_however_many_lines_it_has(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(
            raw_extraction(line_for(product, line_no=1), unmatchable_line(line_no=2)),
            consensus_lines=[consensus_line(), consensus_line()],
        )

        await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            consensus=ConsensusService(llm, settings=settings),
        )

        assert llm.purposes.count("consensus") == 1

    async def test_it_is_skipped_for_an_extraction_that_failed_twice(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        broken = raw_extraction(line_for(product, unit_price="-1"))
        llm = ScriptedLLM(broken, broken, consensus_lines=[consensus_line()])

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            consensus=ConsensusService(llm, settings=settings),
        )

        assert quote.status is QuoteStatus.IN_REVIEW
        assert llm.purposes == ["extraction", "extraction_repair"]


# ------------------------------------------------------------------- confidence


class TestConfidenceIsPersisted:
    async def test_a_matched_verbatim_line_is_scored_and_written(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product)))

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            scorer=confidence_scorer(settings),
        )

        row = lines_of(session, quote.id)[0]
        assert row.confidence == Decimal("0.950")
        assert row.field_confidence is not None
        assert row.field_confidence["unit_price"] == "0.950"
        assert Decimal(str(row.confidence)) >= settings.confidence.auto_accept_min

    async def test_without_a_scorer_nothing_is_written_and_the_absence_is_recorded(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct
    ) -> None:
        # A pipeline that silently wrote no confidence would be indistinguishable,
        # in the event log, from one that scored every line at exactly nothing.
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(raw_extraction(line_for(product)))

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        row = lines_of(session, quote.id)[0]
        assert row.confidence is None
        assert row.field_confidence is None
        assert detail_of(session, quote.id)["confidence"]["scored"] is False

    async def test_a_consensus_disagreement_on_unit_price_clamps_it_and_stops_auto_accept(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(
            raw_extraction(line_for(product, unit_price="0.2500")),
            consensus_lines=[
                consensus_line(
                    product_text=product.inn,
                    # A second reading that read 0.30 where the first read 0.25.
                    unit_price="0.30",
                    unit_price_source="USD 0.30 per tablet",
                    quantity="1000",
                    strength_value=render_strength(product.strength_value),
                )
            ],
        )

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            consensus=ConsensusService(llm, settings=settings),
            scorer=confidence_scorer(settings),
        )

        row = lines_of(session, quote.id)[0]
        assert row.field_confidence is not None
        # Compared as a Decimal, not as text: the clamp is the constant
        # CONSENSUS_DISAGREEMENT_CONFIDENCE, which is written "0.40" while the
        # provenance scores are quantised to the column's 3dp.
        assert Decimal(row.field_confidence["unit_price"]) == Decimal("0.40")
        # unit_price is a required field and the line score is the minimum across
        # them, so one clamped field takes the whole line below auto-accept.
        assert row.confidence == Decimal("0.400")
        assert row.confidence < settings.confidence.auto_accept_min
        assert row.confidence < DEFAULT_AUTO_ACCEPT_MIN
        # The other two fields agreed and are untouched: the clamp is a min, not
        # a verdict on the line.
        assert row.field_confidence["quantity"] == "0.950"
        detail = detail_of(session, quote.id)
        assert detail["consensus"]["disagreements"] == [{"line_index": 0, "field": "unit_price"}]
        assert detail["consensus"]["sources"][0]["unit_price"] == "USD 0.30 per tablet"

    async def test_agreement_leaves_the_provenance_score_exactly_where_it_was(
        self, session: Session, virtual_clock: Clock, product: CatalogueProduct, settings: Settings
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(
            raw_extraction(line_for(product, unit_price="0.2500")),
            consensus_lines=[
                consensus_line(
                    product_text=product.inn,
                    unit_price="0.2500",
                    quantity="1000",
                    strength_value=render_strength(product.strength_value),
                )
            ],
        )

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            session,
            clock=virtual_clock,
            service=ExtractionService(llm),
            consensus=ConsensusService(llm, settings=settings),
            scorer=confidence_scorer(settings),
        )

        row = lines_of(session, quote.id)[0]
        assert row.field_confidence is not None
        assert row.field_confidence["unit_price"] == "0.950"
        assert row.confidence == Decimal("0.950")


# ----------------------------------------------------------------------- replay


class TestTheSuiteNeverCallsAModel:
    async def test_a_real_corpus_quote_runs_end_to_end_with_zero_egress(
        self, session: Session, virtual_clock: Clock, llm_client: Any, settings: Settings
    ) -> None:
        quote_data = TRAIN[0]
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])

        with no_egress() as attempts:
            quote = await ingest_and_extract(
                corpus_path(quote_data),
                session,
                llm=llm_client,
                clock=virtual_clock,
                settings=settings,
                scorer=confidence_scorer(settings),
            )

        assert attempts == []
        assert type(llm_client).__name__ == "ReplayLLMClient"
        assert quote.status is QuoteStatus.EXTRACTED
        rows = lines_of(session, quote.id)
        assert rows
        assert all(row.match_tier is not None for row in rows)
        assert all(row.confidence is not None for row in rows)

    @pytest.mark.skipif(
        not CONSENSUS_BASELINE.is_file(),
        reason="consensus has not been recorded; eval/baselines/consensus.json is absent",
    )
    async def test_the_recorded_consensus_fixtures_replay_through_the_pipeline(
        self, session: Session, virtual_clock: Clock, llm_client: Any, settings: Settings
    ) -> None:
        # The only thing inside pytest that exercises fixtures/llm/consensus/.
        # WAVE_4_REPORT §7 named "no test exercises the committed fixtures" as a
        # gap for adjudication; this closes it for consensus.
        baseline = json.loads(CONSENSUS_BASELINE.read_text(encoding="utf-8"))
        recorded = {record["quote_id"] for record in baseline["subset"]["quotes"]}
        quote_data = next(quote for quote in TRAIN if quote["quote_id"] in recorded)
        add_supplier(session, quote_data["ground_truth"]["supplier_email"])

        with no_egress() as attempts:
            quote = await ingest_and_extract(
                corpus_path(quote_data),
                session,
                llm=llm_client,
                clock=virtual_clock,
                settings=settings,
                consensus=ConsensusService(llm_client, settings=settings),
                scorer=confidence_scorer(settings),
            )

        assert attempts == []
        detail = detail_of(session, quote.id)
        assert detail["consensus"]["checked"] is True
        assert detail["consensus"]["fields"] == ["unit_price", "quantity", "strength_value"]
        # The recorded price travels with the replayed call, so the trace states
        # what the answer cost when it was bought — while this run bought nothing.
        assert Decimal(detail["consensus_cost_usd"]) > Decimal("0")
        assert all(row.confidence is not None for row in lines_of(session, quote.id))


class TestTheSubsetIsNamedWhereItCouldMislead:
    @pytest.mark.skipif(
        not CONSENSUS_BASELINE.is_file(),
        reason="consensus has not been recorded; eval/baselines/consensus.json is absent",
    )
    def test_the_baseline_says_how_many_quotes_it_covers_and_of_how_many(self) -> None:
        baseline = json.loads(CONSENSUS_BASELINE.read_text(encoding="utf-8"))
        subset = baseline["subset"]
        assert subset["split"] == "train"
        assert subset["quotes_in_split"] == len(TRAIN)
        assert subset["quotes_checked"] == len(subset["quotes"])
        assert subset["quotes_checked"] < subset["quotes_in_split"]
        assert "coverage" in subset and "of" in subset["coverage"]
