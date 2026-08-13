"""Cross-module agreement checks for the seams three agents built in parallel.

Nothing here tests behaviour. Every assertion below covers a *duplication* that
exists for a defensible reason and would otherwise drift silently:

- ``infra.config`` and ``infra.llm.base`` each declare the seven-purpose
  ``Purpose`` literal. ``config`` does not import it, deliberately, so that
  configuration never grows a dependency on the LLM layer. The cost of that
  choice is two copies, and the price of two copies is this file.
- ``config/default.yaml`` restates the per-purpose model and effort table from
  AGENT_CONTRACT §3. The contract says swapping a purpose to another model must
  be a one-line YAML edit, which is only true while the YAML is complete.
- ``infra.llm.pricing`` prices models by id. A YAML edit naming a model with no
  price would not fail until a live call tried to cost itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from titrate.infra import config as config_module
from titrate.infra.llm import base as llm_base
from titrate.infra.llm.pricing import PRICING

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"

# AGENT_CONTRACT §3, transcribed. The contract table is the source of truth for
# both the YAML and this file; if they disagree, the YAML is wrong.
CONTRACT_EFFORT: dict[str, str] = {
    "extraction": "low",
    "extraction_repair": "medium",
    "adjudication": "low",
    "consensus": "medium",
    "drafting": "low",
    "simulation": "low",
    "generation": "medium",
}


def _literal_values(literal: Any) -> tuple[str, ...]:
    return tuple(get_args(literal))


@pytest.fixture(scope="module")
def default_yaml() -> dict[str, Any]:
    loaded = yaml.safe_load(CONFIG_FILE.read_text())
    assert isinstance(loaded, dict)
    return loaded


def test_purpose_literal_agrees_across_config_and_llm() -> None:
    assert _literal_values(config_module.Purpose) == _literal_values(llm_base.Purpose)


def test_purposes_tuple_matches_its_own_literal() -> None:
    assert _literal_values(config_module.Purpose) == config_module.PURPOSES


def test_effort_literal_agrees_across_config_and_llm() -> None:
    assert _literal_values(config_module.Effort) == _literal_values(llm_base.Effort)


def test_contract_names_exactly_seven_purposes() -> None:
    assert len(config_module.PURPOSES) == 7
    assert set(config_module.PURPOSES) == set(CONTRACT_EFFORT)


@pytest.mark.parametrize("table_name", ["DEFAULT_MODELS", "DEFAULT_EFFORT"])
def test_code_defaults_cover_every_purpose(table_name: str) -> None:
    table: dict[str, str] = getattr(config_module, table_name)
    assert set(table) == set(config_module.PURPOSES)


@pytest.mark.parametrize("section", ["models", "effort"])
def test_default_yaml_covers_every_purpose(default_yaml: dict[str, Any], section: str) -> None:
    """A purpose missing from the YAML is a purpose that cannot be swapped by config."""
    configured = default_yaml["llm"][section]
    assert set(configured) == set(config_module.PURPOSES), (
        f"llm.{section} in config/default.yaml does not match the seven purposes"
    )


def test_default_yaml_effort_matches_the_contract(default_yaml: dict[str, Any]) -> None:
    assert default_yaml["llm"]["effort"] == CONTRACT_EFFORT


def test_every_effort_value_is_a_valid_effort(default_yaml: dict[str, Any]) -> None:
    valid = set(_literal_values(config_module.Effort))
    assert set(default_yaml["llm"]["effort"].values()) <= valid


def test_every_configured_model_has_a_price(default_yaml: dict[str, Any]) -> None:
    """Cost attribution (spec §10.2) is only possible if every model is priced."""
    llm_section = default_yaml["llm"]
    configured = set(llm_section["models"].values()) | {llm_section["model_id"]}
    unpriced = sorted(configured - set(PRICING))
    assert not unpriced, f"models configured but absent from the pricing table: {unpriced}"


def test_llm_mode_literal_is_the_three_documented_modes() -> None:
    assert set(_literal_values(config_module.LLMMode)) == {"live", "record", "replay"}


def test_default_yaml_ships_in_replay_mode(default_yaml: dict[str, Any]) -> None:
    """The committed default must never be able to bill anyone who just clones it."""
    assert default_yaml["llm"]["mode"] == "replay"


def test_default_yaml_does_not_carry_a_database_url(default_yaml: dict[str, Any]) -> None:
    """Required, and environment-only, so a misconfigured deploy fails at startup."""
    assert "url" not in default_yaml.get("database", {})


def test_purpose_literal_is_reused_not_redefined_in_model_call() -> None:
    """``ModelCall.purpose`` must be the frozen literal, not a bare ``str``."""
    annotations = {f.name: f.type for f in llm_base.ModelCall.__dataclass_fields__.values()}
    assert annotations["purpose"] == "Purpose"


def test_effort_values_are_ordered_cheapest_first() -> None:
    """Order is load-bearing: the contract's table reads as an escalation ladder."""
    assert _literal_values(llm_base.Effort) == ("low", "medium", "high", "xhigh", "max")


def test_every_purpose_is_safe_as_a_path_segment() -> None:
    """``RecordingLLMClient`` writes ``{fixtures_dir}/{purpose}/{hash}.json``.

    A purpose carrying a separator or a parent reference would write outside the
    fixtures directory, so the literal's values are a path-safety constraint and
    not only a naming one.
    """
    for purpose in config_module.PURPOSES:
        assert isinstance(purpose, str)
        assert purpose, "empty purpose"
        assert Path(purpose).name == purpose, f"{purpose!r} is not a single path segment"
        assert purpose not in {".", ".."}
