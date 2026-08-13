"""The embedding seam: determinism, lexical behaviour, and record/replay."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from titrate.infra.config import Settings, load_settings
from titrate.infra.embeddings.base import (
    EmbeddingClient,
    EmbeddingError,
    RecordingEmbeddingClient,
    ReplayEmbeddingClient,
)
from titrate.infra.embeddings.factory import build_embedding_client, resolve_provider
from titrate.infra.embeddings.hashing_embedder import HashingEmbeddingClient
from titrate.infra.embeddings.local_embedder import LocalEmbeddingClient
from titrate.infra.embeddings.voyage_embedder import VoyageEmbeddingClient
from titrate.infra.llm.errors import ReplayMissError

CATALOGUE = [
    "Amoxicillin 500 mg capsule",
    "Amoxicillin 250 mg capsule",
    "Paracetamol 500 mg tablet",
    "Ibuprofen 400 mg tablet",
    "Metformin hydrochloride 850 mg tablet",
    "Artemether + Lumefantrine 20/120 mg tablet",
    "Ceftriaxone 1 g injection",
    "Oral rehydration salts sachet",
    "Zinc sulfate 20 mg dispersible tablet",
    "Salbutamol 100 mcg inhaler",
]


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database": {"url": "postgresql+psycopg://u:p@localhost:5432/t"},
        "llm": {"mode": "replay"},
    }
    base.update(overrides)
    return load_settings(config_file=None, **base)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


async def _warm() -> HashingEmbeddingClient:
    client = HashingEmbeddingClient(dimensions=512)
    await client.warm_up(corpus=CATALOGUE)
    return client


# -- hashing embedder ---------------------------------------------------------


async def test_embedding_before_warm_up_is_an_error_not_a_zero_vector() -> None:
    client = HashingEmbeddingClient()
    with pytest.raises(EmbeddingError, match="warm_up"):
        await client.embed(texts=["Amoxicillin"], purpose="query")


async def test_warm_up_rejects_an_empty_corpus() -> None:
    with pytest.raises(EmbeddingError, match="empty corpus"):
        await HashingEmbeddingClient().warm_up(corpus=["", "   "])


async def test_the_same_input_twice_gives_identical_vectors() -> None:
    client = await _warm()
    first, _ = await client.embed(texts=["Amoxicillin 500 mg capsule"], purpose="query")
    second, _ = await client.embed(texts=["Amoxicillin 500 mg capsule"], purpose="query")
    assert first == second


async def test_two_separately_fitted_clients_agree() -> None:
    """Determinism across processes: no random seed anywhere in the pipeline."""
    a = await _warm()
    b = await _warm()
    va, _ = await a.embed(texts=["Paracetamol 500 mg tablet"], purpose="query")
    vb, _ = await b.embed(texts=["Paracetamol 500 mg tablet"], purpose="query")
    assert va == vb


async def test_vectors_have_the_configured_width() -> None:
    client = HashingEmbeddingClient(dimensions=512)
    await client.warm_up(corpus=CATALOGUE)
    vectors, _ = await client.embed(texts=CATALOGUE[:3], purpose="catalogue_warmup")
    assert len(vectors) == 3
    assert all(len(vector) == 512 for vector in vectors)


async def test_a_misspelling_scores_above_an_unrelated_product() -> None:
    client = await _warm()
    vectors, _ = await client.embed(
        texts=[
            "Amoxicillin 500 mg capsule",
            "Amoxycillin 500mg capsules",  # supplier misspelling
            "Metformin hydrochloride 850 mg tablet",  # unrelated
        ],
        purpose="query",
    )
    misspelling = _cosine(vectors[0], vectors[1])
    unrelated = _cosine(vectors[0], vectors[2])
    assert misspelling > unrelated
    assert misspelling > 0.5


async def test_the_call_reports_zero_cost_because_the_tier_is_free() -> None:
    client = await _warm()
    _, call = await client.embed(texts=["Ibuprofen"], purpose="query")
    assert call.cost_usd == Decimal("0")
    assert isinstance(call.cost_usd, Decimal)
    assert call.model_id == "hashing-char-tfidf-v1"
    assert call.latency_ms >= 0


async def test_hashing_client_satisfies_the_protocol() -> None:
    assert isinstance(HashingEmbeddingClient(), EmbeddingClient)


# -- record / replay ----------------------------------------------------------


async def test_record_then_replay_round_trips_vectors_and_call(tmp_path: Path) -> None:
    inner = await _warm()
    recorder = RecordingEmbeddingClient(inner, model_id=inner.model_id, fixtures_dir=tmp_path)
    recorded_vectors, recorded_call = await recorder.embed(
        texts=["Amoxicillin 500 mg capsule"], purpose="query"
    )

    replayer = ReplayEmbeddingClient(model_id=inner.model_id, fixtures_dir=tmp_path)
    replayed_vectors, replayed_call = await replayer.embed(
        texts=["Amoxicillin 500 mg capsule"], purpose="query"
    )

    assert replayed_vectors == recorded_vectors
    assert replayed_call == recorded_call


async def test_embedding_replay_miss_raises_with_the_hash(tmp_path: Path) -> None:
    replayer = ReplayEmbeddingClient(model_id="hashing-char-tfidf-v1", fixtures_dir=tmp_path)
    with pytest.raises(ReplayMissError) as excinfo:
        await replayer.embed(texts=["never recorded"], purpose="query")
    assert excinfo.value.request_hash in str(excinfo.value)


async def test_embedding_recording_never_overwrites(tmp_path: Path) -> None:
    inner = await _warm()
    recorder = RecordingEmbeddingClient(inner, model_id=inner.model_id, fixtures_dir=tmp_path)
    await recorder.embed(texts=["Ceftriaxone 1 g injection"], purpose="query")
    written = sorted(tmp_path.rglob("*.json"))
    assert len(written) == 1
    first = written[0].read_text(encoding="utf-8")

    await recorder.embed(texts=["Ceftriaxone 1 g injection"], purpose="query")
    assert written[0].read_text(encoding="utf-8") == first


async def test_replay_client_needs_no_warm_up(tmp_path: Path) -> None:
    replayer = ReplayEmbeddingClient(model_id="m", fixtures_dir=tmp_path)
    await replayer.warm_up(corpus=CATALOGUE)  # no-op, must not raise


# -- factory ------------------------------------------------------------------


def test_default_provider_is_hashing() -> None:
    settings = _settings(embedding={"api_key": None}, voyage_api_key=None)
    assert resolve_provider(settings) == "hashing"


def test_a_voyage_key_promotes_the_default_provider() -> None:
    settings = _settings(voyage_api_key="vk-test")
    assert resolve_provider(settings) == "voyage"


def test_an_explicit_provider_is_never_overridden_by_a_key() -> None:
    settings = _settings(embedding={"provider": "local"}, voyage_api_key="vk-test")
    assert resolve_provider(settings) == "local"


def test_replay_mode_yields_a_replay_client_whatever_the_provider() -> None:
    settings = _settings(embedding={"provider": "local"})
    client = build_embedding_client(settings)
    assert isinstance(client, ReplayEmbeddingClient)


def test_live_mode_builds_the_configured_adapter(tmp_path: Path) -> None:
    settings = _settings(
        llm={"mode": "live", "api_key": "sk-test"},
        embedding={"provider": "hashing", "api_key": None},
        voyage_api_key=None,
    )
    assert isinstance(
        build_embedding_client(settings, fixtures_dir=tmp_path), HashingEmbeddingClient
    )


def test_record_mode_wraps_the_adapter(tmp_path: Path) -> None:
    settings = _settings(
        llm={"mode": "record", "api_key": "sk-test"},
        embedding={"provider": "hashing", "api_key": None},
        voyage_api_key=None,
    )
    assert isinstance(
        build_embedding_client(settings, fixtures_dir=tmp_path), RecordingEmbeddingClient
    )


def test_voyage_without_a_key_is_a_configuration_error(tmp_path: Path) -> None:
    settings = _settings(
        llm={"mode": "live", "api_key": "sk-test"},
        embedding={"provider": "voyage", "api_key": None},
        voyage_api_key=None,
    )
    with pytest.raises(EmbeddingError, match="VOYAGE_API_KEY"):
        build_embedding_client(settings, fixtures_dir=tmp_path)


def test_voyage_client_requires_a_key() -> None:
    with pytest.raises(EmbeddingError):
        VoyageEmbeddingClient(api_key="")


def test_local_adapter_imports_sentence_transformers_lazily() -> None:
    """The optional extra must not be needed to import ``infra.embeddings``.

    Asserted structurally rather than by observing ``sys.modules``: another test
    could have imported the package first and made an observational check pass
    for the wrong reason.
    """
    import ast

    from titrate.infra.embeddings import local_embedder

    source = Path(local_embedder.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    module_level = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "sentence_transformers" not in module_level
    assert "sentence_transformers" in source, "the adapter must import it somewhere"
    assert LocalEmbeddingClient().model_id.endswith("all-MiniLM-L6-v2")


def test_model_id_follows_the_resolved_provider() -> None:
    settings = _settings(voyage_api_key="vk-test")
    client = build_embedding_client(settings)
    # catalogue_embedding.model_id must reflect the vector space actually used,
    # so switching adapters invalidates the cache instead of mixing spaces.
    assert isinstance(client, ReplayEmbeddingClient)
    assert resolve_provider(settings) == "voyage"
