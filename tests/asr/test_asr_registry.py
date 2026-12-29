import re

import pytest
from fake_engine import FakeEngine, definition

from anyverbatim.asr import registry
from anyverbatim.asr.protocol import EngineDef
from anyverbatim.errors import ConfigError, DependencyError

EXPECTED = {"w-prod", "w-vad", "w-vad-lid", "w-runs-lid", "c-lid", "q-base", "q-ctx", "f-aed", "m-4bit"}


def test_every_hypothesis_is_registered_with_a_pinned_revision() -> None:
    assert set(registry.HYPOTHESES) == EXPECTED
    for hypothesis_id, entry in registry.HYPOTHESES.items():
        assert entry.spec.id == hypothesis_id
        assert re.fullmatch(r"[0-9a-f]{40}", entry.spec.revision)
        assert entry.factory.startswith("anyverbatim.asr.engines.")


def test_whisper_control_decodes_whole_files_and_the_rest_share_the_chunk_plan() -> None:
    assert registry.get("w-prod").spec.max_chunk_s is None
    for hypothesis_id in EXPECTED - {"w-prod"}:
        assert registry.get(hypothesis_id).spec.max_chunk_s == 30.0


def test_variants_distinguish_what_the_spec_shares() -> None:
    assert registry.get("q-base").spec.repo == registry.get("q-ctx").spec.repo
    assert [registry.get(i).spec.supports_context for i in ("q-base", "q-ctx")] == [False, True]
    assert registry.get("w-prod").variant["mode"] == "whole_file"
    assert registry.get("w-vad").variant["mode"] == "chunk"
    assert registry.get("m-4bit").spec.sample_rate == 24_000
    assert registry.get("m-4bit").variant["tokenizer_repo"] == "mlx-community/MiMo-Audio-Tokenizer"


def test_cohere_names_the_whisper_weights_it_falls_back_on_and_detects_with() -> None:
    cohere, whisper = registry.get("c-lid"), registry.get("w-vad-lid")
    assert (cohere.variant["fallback_repo"], cohere.variant["fallback_revision"]) == (
        whisper.spec.repo,
        whisper.spec.revision,
    )
    assert registry.detection_languages(cohere) == registry.WHISPER_LANGUAGES


def test_unknown_hypothesis_lists_the_known_ones() -> None:
    with pytest.raises(ConfigError, match="w-prod"):
        registry.get("nope")


def test_build_engine_imports_the_factory_by_dotted_path() -> None:
    engine = registry.build_engine(definition(marker=1))
    assert isinstance(engine, FakeEngine)
    assert engine.variant == {"language": "pass", "marker": 1}


def test_a_missing_adapter_is_a_dependency_error() -> None:
    missing = EngineDef(definition().spec, "anyverbatim.asr.engines.not_there.create", {})
    with pytest.raises(DependencyError, match="not_there"):
        registry.build_engine(missing)
    wrong_name = EngineDef(definition().spec, "fake_engine.nope", {})
    with pytest.raises(DependencyError, match="nope"):
        registry.build_engine(wrong_name)


def test_whisper_passes_the_metadata_language_and_the_challengers_detect_their_own() -> None:
    policies = {hypothesis_id: entry.language_policy() for hypothesis_id, entry in registry.HYPOTHESES.items()}
    assert policies == {
        "w-prod": "pass",
        "w-vad": "pass",
        "w-vad-lid": "detect",
        "w-runs-lid": "detect",
        "c-lid": "detect",
        "q-base": "auto",
        "q-ctx": "auto",
        "f-aed": "auto",
        "m-4bit": "auto",
    }
    assert registry.get("q-base").engine_language("zh+en") is None
    assert registry.get("w-prod").engine_language("zh") == "zh"
    assert registry.get("w-prod").engine_language(None) is None
    assert registry.get("w-runs-lid").engine_language("zh") == "zh"


def test_the_language_id_variants_share_the_whisper_control_weights_and_differ_in_how_they_decode() -> None:
    control = registry.get("w-vad")
    for hypothesis_id, mode in (("w-vad-lid", "chunk"), ("w-runs-lid", "runs")):
        entry = registry.get(hypothesis_id)
        assert (entry.spec.repo, entry.spec.revision, entry.factory) == (
            control.spec.repo,
            control.spec.revision,
            control.factory,
        )
        assert entry.variant == {"mode": mode, "language": "detect", "zh_prompt": False}
    assert [registry.get(i).decodes_runs() for i in ("w-prod", "w-vad", "w-vad-lid", "w-runs-lid")] == [
        False,
        False,
        False,
        True,
    ]


def test_only_the_default_for_unknown_languages_marks_missing_speech() -> None:
    marking = [name for name in registry.HYPOTHESES if registry.get(name).variant.get("mark_untranscribed")]

    assert marking == ["c-lid"]
