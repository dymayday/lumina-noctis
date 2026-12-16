from types import SimpleNamespace

import pytest
import torch

import swarm


def test_fresh_gemma_captures_all_projections_with_shared_kv(tmp_path, monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.gemma4 import Model, ModelArgs
    import gemma_mlx

    prompts = ['first', 'second', 'third', 'fourth']

    def tokenize(texts, **kwargs):
        assert texts == prompts
        assert kwargs == dict(return_tensors='pt', padding=True, truncation=True, max_length=384)
        ids = torch.arange(1, 81).reshape(4, 20)
        ids[0, :2] = 0
        return SimpleNamespace(input_ids=ids, attention_mask=ids.ne(0).long())

    def load(path):
        model = Model(ModelArgs(vocab_size=128, text_config=dict(
            num_hidden_layers=42, num_kv_shared_layers=18, hidden_size=32, intermediate_size=64,
            num_attention_heads=2, head_dim=16, global_head_dim=16, hidden_size_per_layer_input=0)))
        model.set_dtype(mx.bfloat16)
        model.eval()
        return model, {}

    (tmp_path / 'generation_config.json').write_text('{"eos_token_id":[1,106,50],"top_k":64}')
    monkeypatch.setattr(gemma_mlx, 'load_model', load)
    monkeypatch.setattr(gemma_mlx.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenize)
    cfg = swarm.MLXGemmaConfig(hf_model_id=str(tmp_path), n_players=4, k_ref=16)
    policy = gemma_mlx.GemmaPolicy(cfg, fresh=True)
    assert len(policy.adapters) == 258
    assert not torch.equal(policy.adapters[1].A_pers, policy.adapters[2].A_pers)
    policy.capture(prompts)
    for m in policy.adapters:
        assert m.A_pers.dtype == m.B_pers.dtype == torch.bfloat16
        assert m.A_pers.count_nonzero() and not m.B_pers.count_nonzero()
        assert m.V_in_ref.shape == (m.in_features, 16)
        assert (m.A_pers.float() @ m.V_in_ref).abs().max() < 0.01
        assert m.base_layer.capture is None and not m._ref_chunks
    with pytest.raises(RuntimeError, match='fresh Gemma'):
        gemma_mlx.GemmaPolicy(cfg).capture(prompts)
