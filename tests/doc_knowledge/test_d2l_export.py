import torch

from doc_knowledge.d2l_export import lora_dict_to_peft_state


def test_peft_state_keys_shapes_and_delta():
    n_layers, r, d_in, d_out = 3, 4, 7, 5
    a = torch.randn(1, n_layers, r, d_in)
    b = torch.randn(1, n_layers, r, d_out)
    state, rank = lora_dict_to_peft_state({"down_proj": {"A": a, "B": b}}, [2, 5, 9], scaling=3.0)

    assert rank == r
    assert len(state) == 2 * n_layers
    key = "base_model.model.model.layers.5.mlp.down_proj"
    assert state[f"{key}.lora_A.weight"].shape == (r, d_in)
    assert state[f"{key}.lora_B.weight"].shape == (d_out, r)

    # D2L forward: delta_x = (x @ A^T) @ B * scaling  ==  x @ (B_peft @ A_peft)^T
    x = torch.randn(2, d_in)
    d2l = (x @ a[0, 1].T) @ b[0, 1] * 3.0
    peft = x @ (state[f"{key}.lora_B.weight"] @ state[f"{key}.lora_A.weight"]).T
    assert torch.allclose(d2l, peft, atol=1e-5)
