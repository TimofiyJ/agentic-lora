import torch

from doc_knowledge.lora_merge import adapter_scaling, load_adapter, merge_adapters, merge_states, save_adapter

KEY = "base_model.model.model.layers.0.mlp.down_proj"


def _adapter(r, alpha, d_in=6, d_out=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    config = {"r": r, "lora_alpha": alpha, "target_modules": ["down_proj"], "base_model_name_or_path": "m"}
    state = {
        f"{KEY}.lora_A.weight": torch.randn(r, d_in, generator=g),
        f"{KEY}.lora_B.weight": torch.randn(d_out, r, generator=g),
    }
    return config, state


def _delta(config, state, prefix=KEY):
    return adapter_scaling(config) * state[f"{prefix}.lora_B.weight"] @ state[f"{prefix}.lora_A.weight"]


def test_merged_delta_equals_sum_of_deltas():
    adapters = [_adapter(2, 32, seed=0), _adapter(2, 32, seed=1), _adapter(16, 16, seed=2)]
    merged, rank = merge_states(adapters)
    assert rank == 20
    expected = sum(_delta(c, s) for c, s in adapters)
    assert torch.allclose(_delta({"r": 1, "lora_alpha": 1}, merged), expected, atol=1e-5)


def test_weights_scale_each_adapter():
    adapters = [_adapter(2, 32, seed=0), _adapter(2, 32, seed=1)]
    merged, _ = merge_states(adapters, weights=[0.5, 2.0])
    expected = 0.5 * _delta(*adapters[0]) + 2.0 * _delta(*adapters[1])
    assert torch.allclose(_delta({"r": 1, "lora_alpha": 1}, merged), expected, atol=1e-5)


def test_missing_module_is_zero_padded():
    a = _adapter(2, 4, seed=0)
    other = "base_model.model.model.layers.1.mlp.up_proj"
    b_config = {**_adapter(3, 3)[0], "target_modules": ["up_proj"]}
    b_state = {f"{other}.lora_A.weight": torch.randn(3, 6), f"{other}.lora_B.weight": torch.randn(5, 3)}
    merged, rank = merge_states([a, (b_config, b_state)])
    assert rank == 5
    assert merged[f"{KEY}.lora_A.weight"].shape == (5, 6)
    assert torch.allclose(_delta({"r": 1, "lora_alpha": 1}, merged), _delta(*a), atol=1e-5)
    assert torch.allclose(_delta({"r": 1, "lora_alpha": 1}, merged, other), _delta(b_config, b_state, other), atol=1e-5)


def test_merge_adapters_round_trip(tmp_path):
    dirs = []
    for i, (config, state) in enumerate([_adapter(2, 32, seed=0), _adapter(2, 32, seed=1)]):
        scaled = {**state, f"{KEY}.lora_B.weight": state[f"{KEY}.lora_B.weight"] * adapter_scaling(config)}
        dirs.append(save_adapter(tmp_path / f"a{i}", scaled, 2, ["down_proj"], "m", dtype=torch.float32))
    out = merge_adapters(dirs, tmp_path / "merged")
    config, state = load_adapter(out)
    assert config["r"] == 4 and config["lora_alpha"] == 4
    assert config["target_modules"] == ["down_proj"]
    assert state[f"{KEY}.lora_B.weight"].shape == (5, 4)


def test_shared_tail_rank_is_kept_once(tmp_path):
    r_chunk, r_bias = 3, 2
    bias_a, bias_b = torch.randn(r_bias, 6), torch.randn(5, r_bias)
    dirs, chunk_deltas = [], []
    for i in range(3):
        a_chunk, b_chunk = torch.randn(r_chunk, 6), torch.randn(5, r_chunk)
        chunk_deltas.append(b_chunk @ a_chunk)
        state = {f"{KEY}.lora_A.weight": torch.cat([a_chunk, bias_a]), f"{KEY}.lora_B.weight": torch.cat([b_chunk, bias_b], dim=1)}
        dirs.append(save_adapter(tmp_path / f"d{i}", state, r_chunk + r_bias, ["down_proj"], "m", dtype=torch.float32))
    config, state = load_adapter(merge_adapters(dirs, tmp_path / "merged", shared_tail_rank=r_bias))
    assert config["r"] == 3 * r_chunk + r_bias
    expected = sum(chunk_deltas) + bias_b @ bias_a
    merged = _delta(config, {k: v.float() for k, v in state.items()})
    # stored in bf16, so allow bf16 rounding
    assert torch.allclose(merged, expected, rtol=2e-2, atol=5e-2)
