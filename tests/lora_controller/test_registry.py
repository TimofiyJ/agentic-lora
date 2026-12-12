from lora_controller.models import AdapterMeta
from lora_controller.registry import AdapterRegistry


def test_adapter_meta_passthrough_defaults_false():
    meta = AdapterMeta(path="x", description="d", rank=1, base_model="m")
    assert meta.passthrough is False


def test_registry_loads_passthrough_field(tmp_path):
    config = tmp_path / "adapters.yaml"
    config.write_text(
        "adapters:\n"
        "  code:\n"
        "    path: \"__passthrough__\"\n"
        "    description: \"Python code\"\n"
        "    rank: 0\n"
        "    base_model: meta-llama/Llama-3.1-8B-Instruct\n"
        "    passthrough: true\n"
        "    tags: [code]\n"
    )
    registry = AdapterRegistry(config)
    meta = registry.get("code")
    assert meta is not None
    assert meta.passthrough is True
    assert meta.base_model == "meta-llama/Llama-3.1-8B-Instruct"


import shutil
from pathlib import Path

import pytest

from lora_controller.registry import RegistryConflict, RegistryError

REPO_ADAPTERS_YAML = Path(__file__).resolve().parents[2] / "adapters.yaml"


@pytest.fixture
def yaml_copy(tmp_path):
    path = tmp_path / "adapters.yaml"
    shutil.copy(REPO_ADAPTERS_YAML, path)
    return path


def _hf_meta(**overrides):
    fields = dict(
        hf_repo="pavan01729/adaptive-minds-loras",
        revision="3f9ce1",
        subfolder="qwen2.5-7b/qwen25_sql_v1",
        description="Translates questions into SQL.",
        rank=32,
        base_model="Qwen/Qwen2.5-7B-Instruct",
        tags=["sql", "lorahouse"],
    )
    fields.update(overrides)
    return AdapterMeta(**fields)


def test_upsert_then_delete_restores_file_byte_for_byte(yaml_copy):
    original = yaml_copy.read_text()
    registry = AdapterRegistry(yaml_copy, max_lora_rank=64)

    assert registry.upsert("sql", _hf_meta()) is None
    written = yaml_copy.read_text()
    assert "# sql adapter disabled" in written
    assert "#   tags: [sql, code, database]" in written
    assert written.startswith(original.rstrip("\n"))
    assert "  sql:\n    hf_repo: pavan01729/adaptive-minds-loras\n" in written
    assert "tags: [sql, lorahouse]" in written
    assert registry.get("sql").subfolder == "qwen2.5-7b/qwen25_sql_v1"
    assert AdapterRegistry(yaml_copy).get("sql") == registry.get("sql")

    registry.delete("sql")
    assert yaml_copy.read_text() == original
    assert "sql" not in registry
    assert list(yaml_copy.parent.iterdir()) == [yaml_copy]


def test_upsert_existing_entry_edits_in_place_and_keeps_neighbours(yaml_copy):
    original = yaml_copy.read_text()
    registry = AdapterRegistry(yaml_copy)
    old = registry.get("medical")

    previous = registry.upsert("medical", old.model_copy(update={"description": "New medical text"}))

    assert previous == old
    text = yaml_copy.read_text()
    assert 'description: "New medical text"' in text
    assert text.replace('"New medical text"', '"' + old.description + '"') == original
    assert registry.get("medical").description == "New medical text"


def test_upsert_expected_path_and_create_only_preconditions(yaml_copy):
    registry = AdapterRegistry(yaml_copy)
    medical = registry.get("medical")
    original = yaml_copy.read_text()

    with pytest.raises(RegistryConflict):
        registry.upsert("medical", medical, expected_path="/somewhere/else")
    with pytest.raises(RegistryConflict):
        registry.upsert("medical", medical, create_only=True)
    with pytest.raises(RegistryConflict):
        registry.delete("medical", expected_path="/somewhere/else")
    assert yaml_copy.read_text() == original

    registry.upsert("medical", medical, expected_path=medical.path)


def test_reload_with_bad_yaml_keeps_previous_registry(yaml_copy):
    registry = AdapterRegistry(yaml_copy)
    before = registry.all()

    yaml_copy.write_text("adapters:\n  broken: [unclosed\n")
    with pytest.raises(RegistryError):
        registry.reload()
    assert registry.all() == before

    yaml_copy.write_text("adapters:\n  nodesc:\n    path: /x\n    rank: 8\n    base_model: m\n")
    with pytest.raises(RegistryError, match="nodesc"):
        registry.reload()
    assert registry.all() == before


def test_rank_above_max_lora_rank_rejected_except_passthrough(yaml_copy):
    registry = AdapterRegistry(yaml_copy, max_lora_rank=64)
    original = yaml_copy.read_text()

    with pytest.raises(RegistryError, match="max_lora_rank"):
        registry.upsert("big", _hf_meta(rank=128))
    assert yaml_copy.read_text() == original

    registry.upsert("pt", AdapterMeta(path="__passthrough__", description="d", rank=128, base_model="m", passthrough=True))
    assert "pt" in registry


def test_adapter_meta_requires_a_source_and_safe_subfolder():
    with pytest.raises(ValueError, match="path"):
        AdapterMeta(description="d", rank=8, base_model="m")
    with pytest.raises(ValueError, match="subfolder"):
        _hf_meta(subfolder="../etc")
    with pytest.raises(ValueError, match="hf_repo"):
        _hf_meta(hf_repo="../../evil")
    assert _hf_meta(subfolder="/a/b/").subfolder == "a/b"
