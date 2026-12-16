import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx_lm.models.cache import ArraysCache, BatchKVCache, BatchRotatingKVCache, RotatingKVCache
from mlx_lm.models.gemma4_text import logit_softcap
from mlx_lm.sample_utils import apply_top_p
from mlx_lm.utils import load_model
from principia.evolution.gemma4_dual_lora import Gemma4DualLoRALinear
from qwen_mlx import MLXLogProbability, QwenPolicy, adapter_targets, to_mlx
from transformers import AutoTokenizer


class GemmaProjection(torch.nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel
        self.out_features, self.in_features = kernel.weight.shape
        if isinstance(kernel, nn.QuantizedLinear):
            self.in_features = self.in_features * 32 // kernel.bits
        self.register_buffer('weight', torch.empty(0))
        self.trunk = self.increment = self.personal = None
        self.capture = None

    def forward(self, x):
        if self.capture is not None:
            samples = x.reshape(-1, self.in_features)
            samples = samples[::max(1, len(samples) // 64)].astype(mx.float32)
            self.capture.append(torch.from_numpy(np.array(samples)))
        out = self.kernel(x)
        if self.trunk is not None:
            a, b, scale = self.trunk
            hidden = (x @ a.T).astype(mx.float32)
            out = out + ((hidden @ b.T) * scale).astype(out.dtype)
        if self.increment is not None:
            a, b, v, scale = self.increment
            inputs = x.astype(mx.float32)
            projected = inputs - (inputs @ v) @ v.T
            out = out + (((projected @ a.T) @ b.T) * scale).astype(out.dtype)
        if self.personal is not None:
            a, b, scale = self.personal
            hidden = (x @ a.swapaxes(-1, -2)).astype(b.dtype)
            out = out + (hidden @ b.swapaxes(-1, -2)).astype(out.dtype) * scale
        return out


def restore_targets(net, cfg):
    adapters = []
    for layer in net.layers:
        for block, name in adapter_targets(layer):
            if not hasattr(block, name):
                continue
            projection = GemmaProjection(getattr(block, name))
            state = Gemma4DualLoRALinear(projection, 0, cfg.r_pers)
            state.n_players = cfg.n_players
            state.A_pers.data = torch.empty(cfg.n_players, cfg.r_pers, state.in_features, dtype=torch.bfloat16)
            state.B_pers.data = torch.empty(cfg.n_players, state.out_features, cfg.r_pers, dtype=torch.bfloat16)
            setattr(block, name, projection)
            adapters.append(state)
    if len(adapters) != 258:
        raise ValueError('Expected all 258 Gemma projections')
    return adapters


def fresh_targets(net, cfg):
    states = []
    for layer in net.layers:
        for block, name in adapter_targets(layer):
            if not hasattr(block, name):
                continue
            projection = GemmaProjection(getattr(block, name))
            state = Gemma4DualLoRALinear(projection, cfg.n_players, cfg.r_pers, seed_offset=len(states))
            state.B_pers.data = state.B_pers.data.to(torch.bfloat16)
            setattr(block, name, projection)
            states.append(state)
    return states


def select_gemma(adapters, players, params=()):
    trainable = iter(params)
    for m in adapters:
        layer = m.base_layer
        layer.personal = layer.increment = layer.trunk = None
        rank = m.A_trunk_frozen.shape[0]
        if m.enable_trunk and rank:
            layer.trunk = (to_mlx(m.A_trunk_frozen).astype(mx.bfloat16),
                           to_mlx(m.B_trunk_frozen), m.trunk_alpha / rank)
        if m.enable_trunk and m.A_trunk_inc is not None:
            a, b = next(trainable), next(trainable)
            layer.increment = (a, b, to_mlx(m.V_in_ref), m.trunk_alpha / a.shape[0])
        if m.enable_personal and players is not None:
            a = to_mlx(m.A_pers[players]).astype(mx.bfloat16)
            b = next(trainable) if params else to_mlx(m.B_pers[players]).astype(mx.bfloat16)
            layer.personal = (a, b, m.pers_alpha / m.r_pers)


def sample_gemma(logits, temperature, top_k, top_p):
    scores = logits.astype(mx.float32) / temperature
    cutoff = mx.topk(scores, top_k).min(axis=-1, keepdims=True)
    scores = mx.where(scores >= cutoff, scores, -mx.inf)
    logprobs = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    return mx.random.categorical(apply_top_p(logprobs, top_p))


class CheckpointedLayer:
    def __init__(self, layer):
        self.layer = layer
        self.layer_type = getattr(layer, 'layer_type', None)
        self.is_linear = getattr(layer, 'is_linear', False)
        self.projections = [getattr(block, name) for block, name in adapter_targets(layer) if hasattr(block, name)]

    def forward(self, updates, *args, **kwargs):
        for projection, (personal, increment) in zip(self.projections, updates, strict=True):
            projection.personal, projection.increment = personal, increment
        return self.layer(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        updates = [(p.personal, p.increment) for p in self.projections]
        return mx.checkpoint(self.forward)(updates, *args, **kwargs)


class AllLayerPolicy(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        path = Path(cfg.hf_model_id)
        self.tok = AutoTokenizer.from_pretrained(path, padding_side='left', local_files_only=True)
        cache = getattr(cfg, 'mlx_cache_mib', 512)
        if cache >= 0:
            mx.set_cache_limit(cache * 1024**2)
        self.net, config = load_model(path)
        self.configure(cfg, path, config)
        self.training_layers = [CheckpointedLayer(layer) for layer in self.net.layers]
        self.score_seconds = dict(reference_scoring=0., old_scoring=0.)
        self.prompt_digest = hashlib.sha256()
        self.cache_hits = 0

    def record_prompts(self, prompts):
        for ids in prompts:
            self.prompt_digest.update(np.asarray([len(ids), *ids], dtype='<i4'))

    def batch_cache(self, padding):
        cache = []
        for c in self.net.make_cache():
            if isinstance(c, RotatingKVCache):
                cache.append(BatchRotatingKVCache(c.max_size, padding))
            elif isinstance(c, ArraysCache):
                cache.append(ArraysCache(len(c.cache), left_padding=padding))
            else:
                cache.append(BatchKVCache(padding))
        return cache

    def generate(self, input_ids, attention_mask, max_new_tokens, temperature, top_p, pad_token_id, **kwargs):
        select_gemma(self.adapters, self.adapters[0].active_player_ids)
        self.record_prompts([row[mask.bool()].tolist() for row, mask in zip(input_ids, attention_mask, strict=True)])
        padding = (attention_mask == 0).sum(1).tolist()
        cache = self.batch_cache(padding)
        tokens = mx.array(input_ids.numpy(), dtype=mx.int32)
        while tokens.shape[1] > 512:
            self.net.language_model.model(tokens[:, :512], cache=cache)
            mx.eval([c.state for c in cache])
            tokens = tokens[:, 512:]
        finished = [False] * len(padding)
        results = []
        for _ in range(max_new_tokens):
            hidden = self.net.language_model.model(tokens, cache=cache)
            sample = sample_gemma(self.logits(hidden[:, -1]), temperature, self.top_k, top_p)
            ids = sample.tolist()
            results.append([pad_token_id if done else token for done, token in zip(finished, ids)])
            finished = [done or token in self.stop for done, token in zip(finished, ids)]
            if all(finished):
                break
            tokens = sample[:, None]
        return torch.cat((input_ids, torch.tensor(results).T), dim=1)

    def logits(self, hidden):
        return self.net.language_model.model.embed_tokens.as_linear(hidden)

    def logprob(self, prompt, text, player, row):
        start = time.perf_counter()
        prefix = self.tok(prompt, truncation=True, max_length=8192).input_ids
        ids = self.tok(prompt + text, truncation=True, max_length=9216).input_ids
        offset = max(1, len(prefix))
        if len(ids) <= offset:
            return torch.tensor(0.)
        tokens = mx.array([ids[:-1]])
        targets = mx.array([ids[offset:]])

        def score(params):
            select_gemma(self.adapters, player, params)
            hidden = self.net.language_model.model(tokens)
            logits = self.logits(hidden[:, offset - 1:]).astype(mx.float32)
            return -nn.losses.cross_entropy(logits, targets, reduction='mean')

        if not torch.is_grad_enabled():
            result = torch.tensor(score([]).item())
            self.score_seconds['reference_scoring' if player is None else 'old_scoring'] += time.perf_counter() - start
            return result
        if player is None:
            tensors = [p for m in self.adapters for p in (m.A_trunk_inc, m.B_trunk_inc)]
        else:
            tensors = [m.B_active_slice[m.active_slot_ids[row]] for m in self.adapters]
        model = self.net.language_model.model
        original = model.layers
        try:
            for layer in original:
                if getattr(layer, 'is_linear', False):
                    layer.linear_attn.train()
            model.layers = self.training_layers
            return MLXLogProbability.apply(score, *tensors)
        finally:
            model.layers = original
            for layer in original:
                if getattr(layer, 'is_linear', False):
                    layer.linear_attn.eval()
            for m in self.adapters:
                m.base_layer.personal = m.base_layer.increment = None


class GemmaPolicy(AllLayerPolicy):
    def __init__(self, cfg, *, fresh=False):
        self.fresh = fresh
        super().__init__(cfg)

    def configure(self, cfg, path, config):
        generation = json.loads((path / 'generation_config.json').read_text())
        self.stop = set(generation['eos_token_id'])
        self.top_k = generation['top_k']
        if not self.fresh:
            self.adapters = restore_targets(self.net, cfg)
            return
        if (config.get('quantization') or len(self.net.layers) != 42
                or self.net.language_model.model.embed_tokens.weight.dtype != mx.bfloat16):
            raise ValueError('Expected a BF16 Gemma 4 E4B backbone')
        self.cfg = cfg
        self.adapters = fresh_targets(self.net, cfg)
        if len(self.adapters) != 258:
            raise ValueError('Expected all 258 Gemma projections')

    def capture(self, prompts):
        if not self.fresh:
            raise RuntimeError('Reference capture requires fresh Gemma adapters')
        inputs = self.tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=384)
        padding = (inputs.attention_mask == 0).sum(1).tolist()
        tokens = mx.array(inputs.input_ids.numpy(), dtype=mx.int32)
        for m in self.adapters:
            m.base_layer.capture = m._ref_chunks
        try:
            mx.eval(self.net.language_model.model(tokens, cache=self.batch_cache(padding)))
        finally:
            for m in self.adapters:
                m.base_layer.capture = None
        for m in self.adapters:
            m.finalize_ref_subspace_(k_ref=self.cfg.k_ref)
            if m.V_in_ref.shape[1] != self.cfg.k_ref:
                raise RuntimeError('Incomplete Gemma reference subspace')
        torch.manual_seed(self.cfg.seed)
        mx.random.seed(self.cfg.seed)
        self.fresh = False

    def logits(self, hidden):
        return logit_softcap(self.net.language_model.final_logit_softcapping, super().logits(hidden))


class FullQwenPolicy(AllLayerPolicy):
    format_prompt = QwenPolicy.format_prompt
    capture = QwenPolicy.capture

    def configure(self, cfg, path, config):
        quant = config.get('quantization')
        expected = {'bits': 4, 'group_size': 64, 'mode': 'affine'} if cfg.precision == '4bit' else None
        if (quant != expected or len(self.net.layers) != 32 or not self.net.language_model.args.tie_word_embeddings
                or (not quant and self.net.model.embed_tokens.weight.dtype != mx.bfloat16)):
            raise ValueError('Unexpected Qwen3.5-4B precision or architecture')
        self.cfg = cfg
        self.backend = 'mlx'
        self.served = 0
        self.frozen = False
        self.stop = {self.tok.eos_token_id, self.tok.pad_token_id}
        self.top_k = cfg.top_k
        mx.random.seed(cfg.seed)
        self.adapters = fresh_targets(self.net, cfg)
        if len(self.adapters) != 176:
            raise ValueError('Expected all 176 Qwen projections')
