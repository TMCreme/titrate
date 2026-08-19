"""The golden sets — spec §10.4, plan.md Prompt 38 item 1.

Two questions, and the second is the one worth writing tests for:

1. Are the committed case files well formed, complete, and free of holdout
   material?
2. **Do they still hold anything down?** A golden set generated from the code it
   is meant to guard agrees with that code by construction. The policy set is
   the case where that risk is real and avoidable — it is generated from the
   ``oracle`` in ``tests/decision/test_policy.py``, which is written against the
   flag names rather than against ``select_action`` — so
   :class:`TestThePolicySetIsTheMatrix` compares three things that were derived
   separately: the committed file, the live matrix, and what the policy actually
   returns today.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from eval.golden import (
    CASES_FILENAME,
    SET_NAMES,
    GoldenSetMissingError,
    load_conversation_cases,
    load_extraction_cases,
    load_matching_cases,
    load_policy_cases,
    set_dir,
)
from eval.golden.build import (
    BUILDERS,
    SPLIT,
    HoldoutTouchedError,
    build_all,
    refuse_holdout,
    serialise,
)
from eval.golden.codec import (
    ACTION_KINDS,
    UnknownActionError,
    action_from_dict,
    action_to_dict,
    finding_from_dict,
    finding_to_dict,
    state_from_dict,
    state_to_dict,
)
from eval.run_eval import action_identity, run_policy_golden

from tests.decision.test_policy import ALL_FLAGS, NOW, oracle
from tests.factories import make_finding, make_state
from titrate.decision.agent_types import (
    Abandon,
    Accept,
    Action,
    Chase,
    Escalate,
    EscalationReason,
    Severity,
)
from titrate.decision.policy import select_action
from titrate.domain.schemas import ExtractedLine
from titrate.simulation.recording import DEFAULT_CONVERSATIONS_DIR, Conversation

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"


class TestTheSetsExist:
    @pytest.mark.parametrize("name", SET_NAMES)
    def test_every_set_has_a_cases_file_with_a_matching_count(self, name: str) -> None:
        document = json.loads((set_dir(name) / CASES_FILENAME).read_text(encoding="utf-8"))
        assert document["set"] == name
        assert document["split"] == SPLIT
        assert document["count"] == len(document["cases"])
        assert document["count"] > 0
        # Every set says where it came from. A golden case whose provenance is
        # unrecorded cannot be regenerated or argued with.
        assert document["seeded_from"]

    def test_a_missing_set_is_a_named_error_not_a_stack_trace(self, tmp_path: Path) -> None:
        with pytest.raises(GoldenSetMissingError, match="eval.golden.build"):
            load_policy_cases(root=tmp_path)

    def test_the_loaders_return_the_counts_the_files_declare(self) -> None:
        assert len(load_policy_cases()) == 256
        assert len(load_extraction_cases()) == 90
        assert len(load_conversation_cases()) == 7
        assert len(load_matching_cases()) > 200


class TestTheHoldoutIsNotInHere:
    """The single most important property of this tree. See build.py's docstring."""

    @pytest.mark.parametrize("name", SET_NAMES)
    def test_no_committed_case_file_mentions_the_holdout(self, name: str) -> None:
        text = (set_dir(name) / CASES_FILENAME).read_text(encoding="utf-8")
        assert "holdout" not in text.lower()

    def test_every_extraction_case_names_a_train_document(self) -> None:
        for case in load_extraction_cases():
            assert case.source_path.startswith("train/"), case.source_path
            assert case.absolute_source.is_file()

    def test_every_matching_case_was_first_seen_in_a_train_quote(self) -> None:
        for case in load_matching_cases():
            assert case.first_seen_in.startswith("train/"), case.first_seen_in

    def test_the_builder_refuses_any_split_but_train(self) -> None:
        with pytest.raises(HoldoutTouchedError, match="holdout"):
            refuse_holdout("holdout")
        refuse_holdout("train")  # the only value that returns


class TestTheSetsAreCurrent:
    """Regenerating from the fixtures must reproduce the committed files exactly.

    This is what keeps the golden sets *seeded* rather than *drifted*: a corpus
    regeneration, a re-recorded conversation or a new extraction prediction file
    fails here instead of leaving a golden set describing a world that no longer
    exists.
    """

    @pytest.mark.parametrize("name", [n for n in SET_NAMES if n != "conversations"])
    def test_the_committed_file_is_what_the_builder_produces(self, name: str) -> None:
        rebuilt = serialise(BUILDERS[name]())
        committed = (set_dir(name) / CASES_FILENAME).read_text(encoding="utf-8")
        assert rebuilt == committed, (
            f"the golden {name} set is stale. Regenerate with "
            "`python -m eval.golden.build` and read the diff before committing."
        )

    def test_rebuilding_into_a_temporary_root_writes_every_set(self, tmp_path: Path) -> None:
        built = build_all(root=tmp_path)
        assert set(built) == set(SET_NAMES)
        for name in SET_NAMES:
            assert (tmp_path / name / CASES_FILENAME).is_file()
        # The conversation copies travel with the index, or the set is unusable.
        assert len(list((tmp_path / "conversations").glob("*.json"))) == 8


class TestTheExtractionSet:
    def test_every_source_digest_matches_the_file_on_disk(self) -> None:
        for case in load_extraction_cases():
            digest = hashlib.sha256(case.absolute_source.read_bytes()).hexdigest()
            assert digest == case.source_sha256, (
                f"{case.source_path} has changed since the golden truth was written. "
                "Regenerate the golden set, or find out why the corpus moved."
            )

    def test_the_truth_record_is_the_shape_the_scorer_reads(self) -> None:
        from eval.score_extraction import ManifestTruthQuote

        for case in load_extraction_cases()[:5]:
            truth = ManifestTruthQuote.from_dict(case.truth_record())
            assert truth.quote_id == case.quote_id
            assert truth.split == "train"
            assert truth.lines

    def test_every_case_carries_at_least_one_truth_line(self) -> None:
        for case in load_extraction_cases():
            assert case.truth["lines"], case.case_id


class TestTheMatchingSet:
    def test_every_case_rebuilds_into_an_extracted_line(self) -> None:
        for case in load_matching_cases():
            line = ExtractedLine.model_validate(dict(case.line))
            assert line.product_text == case.product_text

    def test_every_case_names_a_catalogue_key_with_four_parts(self) -> None:
        for case in load_matching_cases():
            assert case.catalogue_key.count("|") == 3, case.catalogue_key

    def test_case_ids_are_unique_and_occurrences_account_for_the_corpus(self) -> None:
        cases = load_matching_cases()
        assert len({case.case_id for case in cases}) == len(cases)
        # 321 predicted lines in the corpus; the deduped set plus the collapsed
        # duplicates must not exceed it, or the builder counted something twice.
        assert sum(case.occurrences for case in cases) <= 321


class TestTheConversationSet:
    def test_each_case_has_its_frozen_trace_beside_it(self) -> None:
        for case in load_conversation_cases():
            conversation = Conversation.load(case.path())
            assert conversation.persona.value == case.persona
            assert conversation.seed == case.seed
            assert conversation.rounds == case.rounds

    def test_the_golden_copy_matches_the_fixture_it_was_copied_from(self) -> None:
        # Today they are identical, and the test exists to say so out loud: the
        # moment someone re-records a persona, this is what tells them the
        # golden set is now the *older* of the two and must be reviewed.
        for case in load_conversation_cases():
            source = REPO_ROOT / DEFAULT_CONVERSATIONS_DIR / case.filename
            assert case.path().read_bytes() == source.read_bytes(), (
                f"{case.filename} differs from fixtures/conversations/. A re-recording "
                "changed a persona; regenerate the golden set only after reading why."
            )

    def test_the_index_counts_agree_with_the_traces(self) -> None:
        for case in load_conversation_cases():
            conversation = Conversation.load(case.path())
            replies = sum(1 for turn in conversation.turns if turn.replied)
            assert replies == case.replies
            assert conversation.rounds - replies == case.silences


class TestThePolicySetIsTheMatrix:
    """plan.md Prompt 38: "export every state from the prompt-22 matrix"."""

    def test_there_are_exactly_two_to_the_eight_cases_and_no_duplicates(self) -> None:
        cases = load_policy_cases()
        assert len(cases) == 256
        assert len({case.case_id for case in cases}) == 256
        assert len({case.label for case in cases}) == 256

    def test_every_committed_case_carries_the_state_the_live_matrix_builds(self) -> None:
        for case, flags in zip(load_policy_cases(), ALL_FLAGS, strict=True):
            assert case.label == flags.label()
            assert case.state == flags.state()

    @pytest.mark.parametrize(
        ("case", "flags"),
        list(zip(load_policy_cases(), ALL_FLAGS, strict=True)),
        ids=[case.case_id for case in load_policy_cases()],
    )
    def test_every_case_replays_to_the_action_the_matrix_asserts(
        self, case: Any, flags: Any
    ) -> None:
        # Three independent derivations, all of which must agree:
        #   the committed file, the test module's oracle, and the policy itself.
        expected_type, expected_reason = oracle(flags)
        produced = select_action(case.state, datetime.fromisoformat(case.now))

        assert isinstance(produced, expected_type), f"{case.label} -> {produced!r}"
        if expected_reason is not None:
            assert isinstance(produced, Escalate)
            assert produced.reason is expected_reason
        assert action_identity(produced) == action_identity(case.expected)

    def test_the_whole_set_replays_green_through_the_harness(self) -> None:
        result = run_policy_golden(load_policy_cases())
        assert result.cases == 256
        assert result.disagreements == ()
        assert result.agreement == 1

    def test_the_exported_now_is_the_matrix_instant(self) -> None:
        for case in load_policy_cases():
            assert datetime.fromisoformat(case.now) == NOW

    def test_the_expected_action_never_carries_escalation_detail(self) -> None:
        # Deliberate: detail is evidence for the reviewer, not part of the
        # decision. build.py says so; this holds it.
        for case in load_policy_cases():
            if case.expected_payload["kind"] == "escalate":
                assert case.expected_payload["detail"] == {}

    def test_every_escalation_reason_the_matrix_reaches_is_represented(self) -> None:
        reasons = {
            case.expected_payload.get("reason")
            for case in load_policy_cases()
            if case.expected_payload["kind"] == "escalate"
        }
        assert reasons == {
            EscalationReason.RISK_BLOCKING.value,
            EscalationReason.RISK_ADVISORY.value,
            EscalationReason.EXTRACTION_FAILED.value,
            EscalationReason.ROUND_BUDGET_EXHAUSTED.value,
            EscalationReason.TIME_BUDGET_EXHAUSTED.value,
            EscalationReason.SUPPLIER_UNRESPONSIVE.value,
            EscalationReason.LOW_CONFIDENCE.value,
        }

    def test_a_corrupted_case_is_caught_rather_than_passing(self) -> None:
        """The set must be able to fail. Otherwise it holds nothing down."""
        cases = list(load_policy_cases())
        chase = next(c for c in cases if c.expected_payload["kind"] == "chase")
        broken = type(chase)(
            case_id=chase.case_id,
            label=chase.label,
            flags=chase.flags,
            now=chase.now,
            state_payload=chase.state_payload,
            expected_payload={"kind": "accept"},
        )
        result = run_policy_golden([broken])
        assert result.agreement == 0
        assert chase.case_id in result.disagreements[0]


class TestTheCodec:
    """Round trips. A lossy codec makes a golden set that agrees for a wrong reason."""

    def test_every_committed_state_survives_a_round_trip(self) -> None:
        for case in load_policy_cases():
            assert state_from_dict(state_to_dict(case.state)) == case.state

    def test_every_committed_action_survives_a_round_trip(self) -> None:
        for case in load_policy_cases():
            assert action_from_dict(action_to_dict(case.expected)) == case.expected

    def test_the_codec_covers_every_member_of_the_action_union(self) -> None:
        from typing import get_args

        assert {kind.lower() for kind in ACTION_KINDS} == {
            member.__name__.lower() for member in get_args(Action)
        }

    @pytest.mark.parametrize(
        "action",
        [
            Accept(),
            Chase({1: frozenset({"unit_price", "moq"}), 2: frozenset({"incoterm"})}),
            Escalate(EscalationReason.LOW_CONFIDENCE),
            Escalate(EscalationReason.RISK_BLOCKING, {"findings": (make_finding(),)}),
            Abandon("the supplier withdrew"),
        ],
    )
    def test_each_action_kind_round_trips(self, action: Action) -> None:
        assert action_from_dict(action_to_dict(action)) == action

    def test_an_unknown_kind_is_refused_rather_than_guessed(self) -> None:
        with pytest.raises(UnknownActionError, match="unknown action kind"):
            action_from_dict({"kind": "shrug"})

    def test_a_finding_round_trips_including_a_null_line_id(self) -> None:
        finding = make_finding(line_id=None, severity=Severity.ADVISORY)
        assert finding_from_dict(finding_to_dict(finding)) == finding

    def test_a_state_with_no_outstanding_fields_and_no_findings_round_trips(self) -> None:
        state = make_state(outstanding_fields={}, round_no=0, consecutive_no_progress=0)
        assert state_from_dict(state_to_dict(state)) == state

    def test_the_serialisation_is_stable_across_two_calls(self) -> None:
        # Set iteration order is the classic source of a golden file that churns
        # on every regeneration; state_to_dict sorts for exactly this reason.
        state = make_state(outstanding_fields={2: frozenset({"b", "a"}), 1: frozenset({"c"})})
        assert json.dumps(state_to_dict(state)) == json.dumps(state_to_dict(state))
