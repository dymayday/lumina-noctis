import hashlib
import json
import re
import time
from collections import deque
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx_lm.generate import PromptProcessingBatch, StopSequences, generate_step
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load_model
from principia.evolution.gemma4_dual_lora import Gemma4DualLoRALinear
from transformers import AutoTokenizer


def omlx_request(port, path, payload=None):
    client = HTTPConnection('127.0.0.1', port, timeout=120 if payload else 2)
    try:
        if payload is None:
            client.request('GET', path)
        else:
            client.request('POST', path, json.dumps(payload), {'Content-Type': 'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise OSError(f'oMLX {path}: HTTP {response.status}')
        return json.loads(response.read())
    finally:
        client.close()


def to_mlx(tensor):
    return mx.array(tensor.detach().float().numpy())


class MLXLogProbability(torch.autograd.Function):
    @staticmethod
    def forward(ctx, score_fn, *params):
        score, gradients = mx.value_and_grad(score_fn)([to_mlx(p) for p in params])
        finite = mx.stack([mx.isfinite(g).all() for g in gradients]).all()
        mx.eval(score, gradients, finite)
        if not finite.item():
            raise FloatingPointError('Nonfinite MLX adapter gradient')
        ctx.save_for_backward(*(torch.from_numpy(np.array(g)) for g in gradients))
        return torch.tensor(score.item())

    @staticmethod
    def backward(ctx, scale):
        return None, *(scale * g for g in ctx.saved_tensors)


class PackedProjection(torch.nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel
        self.register_buffer('weight', torch.from_numpy(np.asarray(kernel.weight)))
        self.out_features, packed = self.weight.shape
        self.in_features = packed * 32 // kernel.bits
        self.updates = []
        self.capture = None

    def forward(self, x):
        if self.capture is not None:
            samples = x.reshape(-1, self.in_features)
            samples = samples[::max(1, len(samples) // 64)].astype(mx.float32)
            self.capture.append(torch.from_numpy(np.array(samples)))
        out = self.kernel(x)
        for a, b, scale in self.updates:
            delta = ((x @ a.swapaxes(-1, -2)) @ b.swapaxes(-1, -2)) * scale
            out = out + delta.astype(out.dtype)
        return out


def adapter_targets(layer):
    if getattr(layer, 'is_linear', False):
        for name in ('in_proj_qkv', 'out_proj'):
            yield layer.linear_attn, name
    else:
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            yield layer.self_attn, name
    for name in ('gate_proj', 'up_proj', 'down_proj'):
        yield layer.mlp, name


def attach_adapters(net, cfg):
    states = []
    for block, name in adapter_targets(net.layers[-1]):
        projection = PackedProjection(getattr(block, name))
        state = Gemma4DualLoRALinear(projection, cfg.n_players, cfg.r_pers, seed_offset=len(states))
        setattr(block, name, projection)
        states.append(state)
    return states


def select_adapters(states, player, trainable=()):
    params = iter(trainable)
    for m in states:
        updates = []
        if m.enable_trunk:
            rank = m.A_trunk_frozen.shape[0]
            if rank:
                updates.append((to_mlx(m.A_trunk_frozen), to_mlx(m.B_trunk_frozen), m.trunk_alpha / rank))
            if m.A_trunk_inc is not None:
                a, b = next(params), next(params)
                v = to_mlx(m.V_in_ref)
                updates.append((a - (a @ v) @ v.T, b, m.trunk_alpha / a.shape[0]))
        if m.enable_personal and player is not None:
            b = next(params) if trainable else to_mlx(m.B_pers[player])
            updates.append((to_mlx(m.A_pers[player]), b, m.pers_alpha / m.r_pers))
        m.base_layer.updates = updates


class QwenPolicy(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.path = Path(cfg.hf_model_id)
        self.tok = AutoTokenizer.from_pretrained(self.path, padding_side='left', local_files_only=True)
        self.net = None
        self.adapters = []
        self.served = 0
        self.prompt_digest = hashlib.sha256()
        self.reference_inputs = deque(maxlen=2)
        self.cache_hits = 0
        self.score_seconds = dict(reference_scoring=0., old_scoring=0.)
        self.frozen = cfg.arm == '3_frozen_rag'
        if not self.frozen and cfg.backend == 'omlx':
            raise ValueError('oMLX cannot train online adapters')
        self.backend = 'mlx'
        if self.frozen and cfg.backend != 'mlx':
            try:
                models = omlx_request(cfg.omlx_port, '/v1/models')
                if self.path.name not in [m['id'] for m in models['data']]:
                    raise OSError(f'oMLX does not list {self.path.name}')
                self.backend = 'omlx'
            except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
                self.fallback(exc)
        if self.backend == 'mlx':
            self.load_direct()
        print(f'{self.path.name}: {self.backend}', flush=True)

    def fallback(self, exc):
        if self.cfg.backend != 'auto':
            raise RuntimeError(f'oMLX failed: {exc}') from exc
        print(f'oMLX unavailable ({exc}); switching to direct MLX', flush=True)
        self.backend = 'mlx'

    def load_direct(self):
        if self.cfg.mlx_cache_mib >= 0:
            mx.set_cache_limit(self.cfg.mlx_cache_mib * 1024**2)
        self.net, _ = load_model(self.path)
        mx.random.seed(self.cfg.seed)
        if not self.frozen:
            self.adapters = attach_adapters(self.net, self.cfg)
        if self.cfg.score_cache == 'reference':
            model = self.net.language_model.model
            last = model.layers[-1]
            if (model.pipeline_size != 1 or last.is_linear or self.cfg.scoring != 'selected'
                    or {m.base_layer for m in self.adapters} != {getattr(b, n) for b, n in adapter_targets(last)}):
                raise ValueError('Reference caching requires selected scoring and only final-block Qwen adapters')

    def format_prompt(self, raw):
        if self.cfg.lean_filenames == 'stable':
            raw = re.sub(r'(?<=/principia_lean_certs/tmp)[a-z0-9_]{1,8}', lambda m: '0' * len(m[0]), raw)
        return self.tok.apply_chat_template(
            [{'role': 'user', 'content': raw}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )

    def capture(self, prompts):
        if self.frozen:
            return
        ids = self.tok(prompts, max_length=384, truncation=True)['input_ids']
        for m in self.adapters:
            m.base_layer.capture = m._ref_chunks
        for length in sorted(set(map(len, ids))):
            mx.eval(self.net.model(mx.array([row for row in ids if len(row) == length])))
        for m in self.adapters:
            m.base_layer.capture = None
            m.finalize_ref_subspace_(k_ref=self.cfg.k_ref)
            if m.V_in_ref.shape[1] != self.cfg.k_ref:
                raise RuntimeError('Incomplete Qwen reference subspace')
        torch.manual_seed(self.cfg.seed)

    def complete(self, ids, player, limit, temperature, top_p):
        if self.backend == 'omlx':
            try:
                response = omlx_request(self.cfg.omlx_port, '/v1/completions', {
                    'model': self.path.name, 'prompt': self.tok.decode(ids), 'max_tokens': limit,
                    'temperature': temperature, 'top_p': top_p, 'top_k': 0, 'seed': self.cfg.seed + self.served,
                })
                if response['model'] != self.path.name:
                    raise ValueError('Unexpected oMLX model')
                text = response['choices'][0]['text']
                if not isinstance(text, str):
                    raise ValueError('Missing oMLX completion')
                usage = response.get('usage')
                if isinstance(usage, dict) and (usage.get('completion_tokens') or 0) > limit:
                    raise ValueError('oMLX exceeded the generation budget')
                tokens = self.tok.encode(text, add_special_tokens=False)
                self.served += 1
                return tokens[:limit]
            except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
                self.fallback(exc)
                self.load_direct()

        select_adapters(self.adapters, player)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        tokens = []
        for token, _ in generate_step(mx.array(ids), self.net, max_tokens=limit, sampler=sampler):
            tokens.append(token)
            if token in (self.tok.eos_token_id, self.tok.pad_token_id):
                break
        return tokens

    def complete_batch(self, prompts, players, limit, temperature, top_p):
        count = len(prompts)
        stop = StopSequences([[self.tok.eos_token_id], [self.tok.pad_token_id]])
        batch = PromptProcessingBatch(
            model=self.net, uids=list(range(count)),
            caches=[make_prompt_cache(self.net) for _ in prompts],
            samplers=[None] * count, fallback_sampler=make_sampler(temp=temperature, top_p=top_p),
            logits_processors=[()] * count, stop_sequences=[stop] * count,
            max_tokens=[limit] * count, prefill_step_size=512,
        )
        select_adapters(self.adapters, players)
        generation = batch.generate(prompts)
        results = [[] for _ in prompts]
        while generation:
            previous = len(generation)
            for response in generation.next():
                results[response.uid].append(response.token)
            if 0 < len(generation) < previous:
                select_adapters(self.adapters, [players[i] for i in generation.uids])
        return results

    def record_prompts(self, prompts):
        for ids in prompts:
            self.prompt_digest.update(np.asarray([len(ids), *ids], dtype='<i4'))

    def generate(self, input_ids, attention_mask, max_new_tokens, temperature, top_p, pad_token_id, **kwargs):
        players = self.adapters[0].active_player_ids.tolist() if self.adapters else [None] * len(input_ids)
        prompts = [row[mask.bool()].tolist() for row, mask in zip(input_ids, attention_mask, strict=True)]
        self.record_prompts(prompts)
        width = self.cfg.batch_size if self.backend == 'mlx' else 1
        completions = []
        for start in range(0, len(prompts), width):
            chunk = prompts[start:start + width]
            if len(chunk) == 1:
                completions.append(self.complete(chunk[0], players[start], max_new_tokens, temperature, top_p))
            else:
                completions.extend(self.complete_batch(
                    chunk, players[start:start + width], max_new_tokens, temperature, top_p,
                ))
        outputs = [torch.tensor(tokens, dtype=input_ids.dtype) for tokens in completions]
        padded = torch.nn.utils.rnn.pad_sequence(outputs, batch_first=True, padding_value=pad_token_id)
        if self.backend == 'mlx':
            mx.synchronize()
        return torch.cat((input_ids, padded), dim=1)

    def cached_hidden(self, model, ids, player, row):
        last = model.layers[-1]
        if player is None:
            if row == 0:
                self.reference_inputs.clear()
            hidden = model.embed_tokens(mx.array([ids]))
            causal = create_attention_mask(hidden)
            ssm = create_ssm_mask(hidden)
            for layer in model.layers[:-1]:
                hidden = layer(hidden, mask=ssm if layer.is_linear else causal)
            mx.eval(hidden)
            self.reference_inputs.append((ids, hidden))
        else:
            if not self.reference_inputs:
                return model(mx.array([ids]))
            key, hidden = self.reference_inputs.popleft()
            if key != ids:
                return model(mx.array([ids]))
            self.cache_hits += 1
            causal = create_attention_mask(hidden)
        return model.norm(last(hidden, mask=causal))

    def logprob(self, prompt, completion, player, row):
        start = time.perf_counter()
        no_grad = not torch.is_grad_enabled()
        prefix = self.tok.encode(prompt, add_special_tokens=False)[:8192]
        targets = self.tok.encode(completion.strip(), add_special_tokens=False)
        if not targets:
            return torch.tensor(0.)
        ids = prefix + targets[:-1]
        cached = no_grad and self.cfg.score_cache == 'reference'
        tokens = None if cached else mx.array([ids])
        lm = self.net.language_model
        head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head

        def score(params):
            select_adapters(self.adapters, player, params)
            if cached:
                hidden = self.cached_hidden(lm.model, ids, player, row)
            else:
                hidden = lm.model(tokens)
            logits = head(hidden[:, -len(targets):]).astype(mx.float32)
            return -nn.losses.cross_entropy(logits, mx.array([targets]), reduction='mean')

        try:
            if no_grad:
                return torch.tensor(score([]).item())
            if player is None:
                tensors = [p for m in self.adapters for p in (m.A_trunk_inc, m.B_trunk_inc)]
            else:
                tensors = [m.B_active_slice[m.active_slot_ids[row]] for m in self.adapters]
            return MLXLogProbability.apply(score, *tensors)
        finally:
            for m in self.adapters:
                m.base_layer.updates = []
            if no_grad:
                self.score_seconds['reference_scoring' if player is None else 'old_scoring'] += time.perf_counter() - start
