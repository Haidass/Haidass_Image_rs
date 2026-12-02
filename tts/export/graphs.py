"""Sampling-free, dynamic SPEC v1 ONNX export adapters."""

import math
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import onnx
import torch
import torch.nn.functional as F
from torch import nn


def positional(embedding, position, indices):
    frequency = torch.exp(
        torch.arange(0, position.embedding_dim, 2, dtype=torch.float32, device=embedding.device)
        * (-math.log(10000.0) / position.embedding_dim)
    )
    phase = indices.float()[:, None] * frequency
    encoded = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
    return embedding * position.x_scale + encoded.unsqueeze(0) * position.alpha


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, phoneme_ids, bert_features):
        x = self.model.ar_text_embedding(phoneme_ids) + self.model.bert_proj(bert_features.transpose(1, 2))
        return positional(x, self.model.ar_text_position, torch.arange(x.shape[1], device=x.device))


def transformer_layer(layer, x, heads, past_k=None, past_v=None, mask=None):
    q, k, v = F.linear(x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, dim=-1)
    if past_k is not None:
        k = torch.cat((past_k, k), dim=1)
        v = torch.cat((past_v, v), dim=1)
    head_dim = layer.self_attn.head_dim
    query, key, value = (y.reshape(1, -1, heads, head_dim).transpose(1, 2) for y in (q, k, v))
    scores = (query * (head_dim ** -0.5)) @ key.transpose(-1, -2)
    if mask is not None:
        scores = scores.masked_fill(mask, -torch.inf)
    attended = (scores.softmax(dim=-1) @ value).transpose(1, 2).reshape_as(x)
    x = layer.norm1(x + layer.self_attn.out_proj(attended))
    x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))
    return x, k, v


def prefix_mask(text_len, total_len, device):
    positions = torch.arange(total_len, device=device)
    query, key = positions[:, None], positions[None, :]
    return (key >= text_len) & ((query < text_len) | (key > query))


class Prefill(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, prompts):
        y = positional(
            self.model.ar_audio_embedding(prompts), self.model.ar_audio_position,
            torch.arange(prompts.shape[1], device=x.device),
        )
        hidden = torch.cat((x, y), dim=1)
        mask = prefix_mask(x.shape[1], hidden.shape[1], x.device)
        keys, values = [], []
        for layer in self.model.h.layers:
            hidden, key, value = transformer_layer(layer, hidden, self.model.num_head, mask=mask)
            keys.append(key)
            values.append(value)
        return self.model.ar_predict_layer(hidden[:, -1]), torch.stack(keys), torch.stack(values)


class Step(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, next_token, y_pos, k_cache, v_cache):
        hidden = positional(self.model.ar_audio_embedding(next_token), self.model.ar_audio_position, y_pos)
        keys, values = [], []
        for index, layer in enumerate(self.model.h.layers):
            hidden, key, value = transformer_layer(layer, hidden, self.model.num_head, k_cache[index], v_cache[index])
            keys.append(key)
            values.append(value)
        return self.model.ar_predict_layer(hidden[:, 0]), torch.stack(keys), torch.stack(values)


class Vits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pred_semantic, text_seq, ge, speed, noise_scale):
        model = self.model
        quantized = F.interpolate(model.quantizer.decode(pred_semantic), scale_factor=2, mode="nearest")
        lengths = torch._shape_as_tensor(quantized)[2:3]
        text_lengths = torch._shape_as_tensor(text_seq)[1:2]
        text_ge = model.ge_to512(ge.transpose(1, 2)).transpose(1, 2) if model.is_v2pro else ge
        hidden, _, _, mask, *_ = model.enc_p(quantized, lengths, text_seq, text_lengths, text_ge)
        # The official encoder resizes its hidden states before computing posterior statistics.
        new_lengths = torch.where(speed == 1, lengths, (lengths / speed).long() + 1).clamp(min=1)
        hidden = F.interpolate(hidden, size=[new_lengths[0]], mode="linear", align_corners=False)
        mask = F.interpolate(mask, size=[new_lengths[0]], mode="nearest")
        mean, log_scale = (model.enc_p.proj(hidden) * mask).chunk(2, dim=1)
        latent = mean + torch.randn_like(mean) * log_scale.exp() * noise_scale
        return model.dec(model.flow(latent, mask, g=ge, reverse=True) * mask, g=ge)


def relative_embeddings(attention, weights, length):
    window = attention.window_size
    position = torch.arange(1 - length, length, device=weights.device)
    weight = weights[:, (position + window).clamp(0, 2 * window)]
    return weight * (position.abs() <= window)[None, :, None].to(weight.dtype)


@contextmanager
def dynamic_relative_attention(vits):
    # Upstream Pad/Slice chooses a Python branch from the traced example length.
    # Gather the same centered, zero-padded weights for every runtime length.
    layers = [layer for layer in vits.enc_p.modules() if getattr(layer, "window_size", None) is not None
              and hasattr(layer, "_get_relative_embeddings")]
    for layer in layers:
        layer._get_relative_embeddings = MethodType(relative_embeddings, layer)
    try:
        yield
    finally:
        for layer in layers:
            del layer._get_relative_embeddings


def export(module, args, path, inputs, outputs, axes, output_shapes=None):
    torch.onnx.export(
        module.eval(), args, str(path), input_names=inputs, output_names=outputs,
        dynamic_axes=axes, opset_version=17, dynamo=False,
    )
    validate_onnx(path, output_shapes)


def validate_onnx(path, output_shapes=None):
    model = onnx.load(str(path), load_external_data=False)
    if {item.version for item in model.opset_import if not item.domain} != {17}:
        raise ValueError(f"Expected ONNX opset 17: {path}")

    def check(message):
        if isinstance(message, onnx.TensorProto) and (
            message.data_location == onnx.TensorProto.EXTERNAL or message.external_data
        ):
            raise ValueError(f"External tensor in {path}: {message.name}")
        for field, value in message.ListFields():
            if field.message_type:
                repeated = getattr(field, "is_repeated", None)
                if repeated is None:
                    repeated = field.label == field.LABEL_REPEATED
                if repeated:
                    for item in value:
                        check(item)
                else:
                    check(value)

    check(model)
    if output_shapes is not None:
        # Legacy tracing can attach symbolic names to fixed dimensions after
        # Split / Concat. Declare their actual contract sizes for Rust callers.
        changed = False
        for result, shape in zip(model.graph.output, output_shapes, strict=True):
            for dim, size in zip(result.type.tensor_type.shape.dim, shape, strict=True):
                if size is not None and dim.WhichOneof("value") != "dim_value":
                    dim.dim_value = size
                    changed = True
                if size is not None and dim.dim_value != size:
                    raise ValueError(f"Unexpected static output shape for {result.name} in {path}")
        if changed:
            onnx.save(model, str(path))
    del model
    onnx.checker.check_model(str(path))


def quantize(source, target, *, include_convolutions=False):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # Quantize constant linear weights, preserving the attention score MatMuls.
    ops = ["MatMul", "Gemm"]
    if include_convolutions:
        ops.append("Conv")
    quantize_dynamic(
        str(source), str(target), op_types_to_quantize=ops,
        weight_type=QuantType.QUInt8 if include_convolutions else QuantType.QInt8,
        per_channel=not include_convolutions, use_external_data_format=False,
        extra_options={"MatMulConstBOnly": True},
    )
    validate_onnx(target)
    model = onnx.load(str(target), load_external_data=False)
    integer_ops = {"MatMulInteger", "QLinearMatMul", "DynamicQuantizeMatMul", "ConvInteger"}
    if not any(node.op_type in integer_ops for node in model.graph.node):
        raise ValueError(f"No operators quantized in {target}")


def export_voice(t2s, vits, target):
    target = Path(target)
    # Prefer explicit masks and per-layer KV lists, matching the upstream fused CPU decoder.
    cache = torch.zeros(24, 1, 15, 512)
    export(
        Encoder(t2s), (torch.zeros(1, 9, dtype=torch.long), torch.zeros(1, 1024, 9)),
        target / "t2s_encoder.onnx", ["phoneme_ids", "bert_features"], ["x"],
        {"phoneme_ids": {1: "L_all"}, "bert_features": {2: "L_all"}, "x": {1: "L_all"}},
        [(1, None, 512)],
    )
    export(
        Prefill(t2s), (torch.zeros(1, 9, 512), torch.zeros(1, 6, dtype=torch.long)),
        target / "t2s_fsdec.onnx", ["x", "prompts"], ["logits", "k_cache", "v_cache"],
        {"x": {1: "L_all"}, "prompts": {1: "L_prompt"}, "k_cache": {2: "T_prefill"}, "v_cache": {2: "T_prefill"}},
        [(1, 1025), (24, 1, None, 512), (24, 1, None, 512)],
    )
    export(
        Step(t2s), (torch.ones(1, 1, dtype=torch.long), torch.tensor([6]), cache, cache.clone()),
        target / "t2s_sdec.onnx", ["next_token", "y_pos", "k_cache", "v_cache"],
        ["logits", "new_k_cache", "new_v_cache"],
        {"k_cache": {2: "T_past"}, "v_cache": {2: "T_past"},
         "new_k_cache": {2: "T_next"}, "new_v_cache": {2: "T_next"}},
        [(1, 1025), (24, 1, None, 512), (24, 1, None, 512)],
    )
    with dynamic_relative_attention(vits):
        export(
            Vits(vits), (torch.ones(1, 1, 7, dtype=torch.long), torch.zeros(1, 9, dtype=torch.long),
                         torch.zeros(1, vits.gin_channels, 1), torch.ones(1), torch.zeros(1)),
            target / "vits.onnx", ["pred_semantic", "text_seq", "ge", "speed", "noise_scale"], ["audio"],
            {"pred_semantic": {2: "T_sem"}, "text_seq": {1: "L_text"}, "audio": {2: "T_audio"}},
            [(1, 1, None)],
        )
