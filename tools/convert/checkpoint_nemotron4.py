"""NVIDIA's Hugging Face layout of Nemotron 4 (`config.json` with `model_type: nemotron4`, `*.safetensors`, `tokenizer.json`) for
checkpoint_mistral5.py, which writes the pack. Mistral 5 Nano and Nemotron 4 Lightning are one architecture in two layouts, so this
file only translates:

  settings   config.json in params.json's terms (`params`); what this architecture does not run is an error
  names      NVIDIA's tensor names under Mistral's. A decoder layer with experts is two sublayers of the layer pattern, and its
             tensors go under the first one
  rows       a DeltaProduct mixer's projections and convolutions are one matrix each, and the values, keys and update gates
             go Householder step by step with the heads inside; Mistral's go head by head with the steps inside. The image
             encoder's queries and keys hold the two channels of a rotary pair half a head apart; Mistral's are neighbours
  experts    Model Optimizer's NVFP4, one tensor a projection with the experts first, kept as NVFP4 blocks (type 40): codes and
             scales unchanged, the FP32 scales in the blob's tail. The up matrix's stands there twice, as gate and as up: the
             card's kernels run an expert without a gate as two halves of one

Needs numpy.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

import checkpoint as C
import checkpoint_mistral5 as M
import model_sections as S
import tokenizer
from checkpoint_experts import nvfp4_rows

NVFP4 = 40
TEXT = "model.language_model."
PATTERN = {"linear_attention": "M", "full_attention": "*", "mlp": "-", "shortcut_moe_gdp": "ME", "shortcut_moe_attn": "*E"}

# NVIDIA's names -> Mistral's, for the tensors that are the same in both
TOP = {
    TEXT + "embed_tokens.weight": "tok_embeddings.weight",
    TEXT + "norm.weight": "norm.weight",
    TEXT + "residual_readout.logit": "wide_residual_readout.read_logit",
    "lm_head.weight": "output.weight",
    TEXT + "mtp.layers.0.enorm.weight": "mtp_norm_e.weight",
    TEXT + "mtp.layers.0.hnorm.weight": "mtp_norm_h.weight",
    TEXT + "mtp.layers.0.eh_proj.weight": "mtp_linear.weight",
    TEXT + "mtp.layers.0.final_layernorm.weight": "mtp_norm.weight",
    "model.vision_tower.patch_conv.weight": "vision_encoder.patch_conv.weight",
    "model.vision_tower.ln_pre.weight": "vision_encoder.ln_pre.weight",
    "model.multi_modal_projector.norm.weight": "pre_mm_projector_norm.weight",
    "model.multi_modal_projector.patch_merger.merging_layer.weight": "patch_merger.merging_layer.weight",
    "model.multi_modal_projector.linear_1.weight": "vision_language_adapter.w_in.weight",
    "model.multi_modal_projector.linear_2.weight": "vision_language_adapter.w_out.weight",
}
CONNECTION = {"read_logit": "reader.read_logit", "write_logit": "writer.write_logit",
              "retention_logit": "writer.discount.retention_logit"}
# inside a decoder layer, by what it holds: a dense MLP, or a mixer of one of two kinds and, with experts, the rest of BLOCK
MLP = {
    "input_layernorm.weight": "ffn_norm.weight",
    "mlp.up_proj.weight": "ffn.ffn.w1.weight",
    "mlp.down_proj.weight": "ffn.ffn.w2.weight",
    **{f"residual_connection.{a}": f"ffn_connection.{b}" for a, b in CONNECTION.items()},
}
BLOCK = {
    "input_layernorm.weight": "attention_norm.weight",
    **{f"{kind}residual_connection.{a}": f"attention_connection.{b}" for kind in ("", "mixer_") for a, b in CONNECTION.items()},
    **{f"moe_residual_connection.{a}": f"ffn_connection.{b}" for a, b in CONNECTION.items()},
    "shortcut_input_layernorm.weight": "shortcut_moe_pre_norm.weight",
    "shortcut_read.logit": "shortcut_moe_reader.read_logit",
    "pre_moe_layernorm.weight": "ffn_norm.weight",
    "moe.gate.weight": "gate.weight",
    "moe.gate.e_score_correction_bias": "router_biases",
    "moe.fc1_latent_proj.weight": "routed_expert_down_proj.weight",
    "moe.fc2_norm.weight": "routed_expert_norm.weight",
    "moe.fc2_latent_proj.weight": "routed_expert_up_proj.weight",
    "moe.shared_experts.up_proj.weight": "shared_experts.w1.weight",
    "moe.shared_experts.down_proj.weight": "shared_experts.w2.weight",
}
ATTENTION = {
    "self_attn.q_proj.weight": "attention.wq.weight",
    "self_attn.k_proj.weight": "attention.wk.weight",
    "self_attn.v_proj.weight": "attention.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "self_attn.indexer.q_proj.weight": "attention.indexer.wq_b.weight",
    "self_attn.indexer.k_proj.weight": "attention.indexer.wk.weight",
}
DELTA = {   # and the two fused matrices (Checkpoint._delta)
    "mixer.out_proj.weight": "attention.wo.weight",
    "mixer.norm.weight": "attention.o_norm.weight",
    "mixer.A_log": "attention.decay.A_log",
    "mixer.dt_bias": "attention.decay.dt_bias",
}
VISION = {
    "attention_norm.weight": "attention_norm.weight",
    "attention.q_proj.weight": "attention.wq.weight",
    "attention.k_proj.weight": "attention.wk.weight",
    "attention.v_proj.weight": "attention.wv.weight",
    "attention.o_proj.weight": "attention.wo.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
}
# text_config settings with one value that this architecture runs
FIXED = {"tie_word_embeddings": False, "num_key_value_heads": 1, "attention_dropout": 0.0, "mlp_hidden_act": "relu2",
         "moe_use_norm_before_up_proj": True, "moe_shortcut_post_norm": False, "wide_residual_learned_retention": True,
         "mtp_use_repeated_layer": True, "index_num_heads": None}


def params(cfg: dict) -> dict:
    """config.json in the terms of Mistral's params.json."""
    t = cfg.get("text_config") or {}

    def need(key):
        if t.get(key) is None:
            raise S.ConvertError(f"config.json: text_config has no {key}")
        return t[key]
    for key, want in FIXED.items():
        if t.get(key, want) != want:
            raise S.ConvertError(f"config.json: {key} is {t[key]!r}, and this architecture runs {want!r}")
    layers = need("layer_types")
    unknown = sorted(set(layers) - set(PATTERN))
    if unknown:
        raise S.ConvertError(f"config.json: unknown layer types {unknown}")
    pattern = "".join(PATTERN[x] for x in layers)
    if need("gdp_num_groups") != need("gdp_num_heads"):
        raise S.ConvertError("config.json: DeltaProduct keys shared between heads (gdp_num_groups) are not run")
    if need("moe_shared_expert_intermediate_size") != need("moe_intermediate_size"):
        raise S.ConvertError("config.json: a shared expert of another width than the routed ones is not run")
    if t.get("gdp_norm_eps", need("rms_norm_eps")) != t["rms_norm_eps"]:
        raise S.ConvertError("config.json: a DeltaProduct norm with an epsilon of its own is not run")
    clamp, depth = t.get("gdp_g_clamp_value"), int(t.get("num_nextn_predict_layers") or 0)
    return {
        "dim": need("hidden_size"), "n_layers": len(pattern), "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": need("activation_clamp_value"), "nope": "nope",
        "hidden_dim": need("intermediate_size"), "n_heads": need("num_attention_heads"), "n_kv_heads": 1, "head_dim": need("head_dim"),
        "norm_eps": t["rms_norm_eps"], "vocab_size": need("vocab_size"), "max_position_embeddings": need("max_position_embeddings"),
        "dsa": {"topk": need("index_topk"), "n_heads": None, "head_dim": need("index_head_dim"), "norm_eps": t.get("index_norm_eps", 1e-6)},
        "moe": {"num_experts": need("n_routed_experts"), "num_experts_per_tok": need("num_experts_per_tok"), "num_shared_experts": 1,
                "routed_scale": need("routed_scaling_factor"), "expert_hidden_dim": t["moe_intermediate_size"],
                "expert_latent_dim": need("moe_latent_size"), "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": need("moe_router_bias_space")},
        "gdp": {"n_qk_heads": t["gdp_num_heads"], "n_v_heads": t["gdp_num_heads"], "qk_head_dim": need("gdp_key_head_dim"),
                "v_head_dim": need("gdp_head_dim"), "conv_kernel_size": need("gdp_conv_kernel"), "output_gate": "mamba2",
                "num_householder": need("gdp_num_householder"),
                "decay": {"activation": "softplus", "lower_bound": None if clamp is None else -clamp}},
        "residual": {"wide_residual": {"num_residuals": need("wide_residual_num_streams"),
                                       "retention": {"max_forget": need("wide_residual_retention_max_forget")}}},
        "mtp": {"n_layers": 1 if depth else 0, "depth": depth, "shortcut_moe": not t.get("moe_shortcut_disable_mtp", False)},
    }


def steps_first(heads: int, steps: int, dim: int) -> np.ndarray:
    """Where a file that goes step by step, head by head inside a step, holds the rows of one that goes head by head."""
    return np.arange(steps * heads * dim).reshape(steps, heads, dim).transpose(1, 0, 2).reshape(-1)


def rotary_pairs(heads: int, dim: int) -> np.ndarray:
    """Where a file with the two channels of a rotary pair half a head apart holds the rows of one with them side by side."""
    return (np.arange(heads)[:, None, None] * dim + np.arange(dim).reshape(2, dim // 2).T[None]).reshape(-1)


class Checkpoint(M.Checkpoint):
    """NVIDIA's files under Mistral's names: `t` as in the base class, and `rows` for the tensors that are rows of another."""
    NAME = "Nemotron-4 NVFP4"
    LICENSE = ("nvidia-open-model-license", "NVIDIA Open Model License")
    SETTINGS = {"config_sha256": "config.json", "tokenizer_sha256": "tokenizer.json"}
    NOTES = {"experts_nvfp4": "E2M1 codes, E4M3 scales and FP32 matrix scales unchanged, in NVFP4_PLANES blocks (type 40)",
             "mxfp8_own": "BF16 rounded once to E4M3 under the smallest power-of-two block-32 scale"}
    block_scales = False

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        for f in self.SETTINGS.values():
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        if self.config.get("model_type") != "nemotron4":
            raise S.ConvertError(f"config.json: model_type {self.config.get('model_type')!r}, expected 'nemotron4'")
        self.text = self.config.get("text_config") or {}
        self.params = params(self.config)
        self.files = sorted(self.dir.glob("*.safetensors"))
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no *.safetensors")
        self.theirs: dict[str, tuple[str, int, str, list[int], int]] = {}
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.theirs[k] = (str(p), base + a, v["dtype"], list(v["shape"]), b - a)
        self.t, self.rows, self.names = {}, {}, {}
        g = M.Geometry(self.params)
        for theirs, ours in TOP.items():
            self._same(theirs, ours)
        at = 0
        for l, kind in enumerate(self.text["layer_types"]):
            self._block(f"{TEXT}layers.{l}.", f"layers.{at}.", PATTERN[kind], g)
            at += len(PATTERN[kind])
        if g.mtp:
            self._block(TEXT + "mtp.layers.0.block.", "mtp_layers.0.", "*E", g)
        self._vision()
        for name, (_, _, dtype, shape, size) in self.t.items():
            item = M.ITEM_BYTES.get(dtype)
            if item and math.prod(shape) * item != size and name not in self.rows:
                raise S.ConvertError(f"{self.names[name]}: {size} bytes for {dtype} {shape}")
        known = set(self.names.values()) | {n for p in self._expert_prefixes(g) for n in Experts.names(p)}
        self.unused = sorted(set(self.theirs) - known)

    # ---- names
    def _same(self, theirs: str, ours: str) -> None:
        self.names.setdefault(ours, theirs)
        if theirs in self.theirs:
            self.t[ours], self.names[ours] = self.theirs[theirs], theirs

    def _part(self, theirs: str, ours: str, rows: np.ndarray) -> None:
        """`ours` is the rows `rows` of `theirs`, whose middle dimensions of one (a convolution's) are left out."""
        self.names[ours] = theirs
        if theirs in self.theirs:
            p, off, dtype, shape, size = self.theirs[theirs]
            total, cols = shape[0], math.prod(shape[1:])
            if rows.size and rows.max() < total:
                self.t[ours] = (p, off, dtype, [rows.size, cols], size // total * rows.size)
                self.rows[ours] = (rows, size // total)

    def _block(self, theirs: str, ours: str, kind: str, g) -> None:
        for a, b in (MLP if kind == "-" else BLOCK | (DELTA if kind[0] == "M" else ATTENTION)).items():
            self._same(theirs + a, ours + b)
        if kind[0] == "M":
            self._delta(theirs, ours, g)

    def _delta(self, theirs: str, ours: str, g) -> None:
        H, N, K, V = g.gdp_heads, g.gdp_n, g.gdp_k, g.gdp_v
        for matrix, parts in (("mixer.in_proj.weight", (("wo_gate", H, 1, V), ("wv", H, N, V), ("wk", H, N, K), ("wq", H, 1, K),
                                                        ("w_beta", H, N, 1), ("w_decay", H, 1, 1))),
                              ("mixer.conv1d.weight", (("v_conv1d", H, N, V), ("k_conv1d", H, N, K), ("q_conv1d", H, 1, K)))):
            first = 0
            for name, heads, steps, dim in parts:
                self._part(theirs + matrix, f"{ours}attention.{name}.weight", first + steps_first(heads, steps, dim))
                first += heads * steps * dim
            have = self.theirs.get(theirs + matrix)
            if have and have[3][0] != first:
                raise S.ConvertError(f"{theirs}{matrix}: {have[3][0]} rows, expected {first}")

    def _vision(self) -> None:
        v = self.config.get("vision_config") or {}
        for l in range(int(v.get("num_hidden_layers", 0))):
            a, b = f"model.vision_tower.transformer.layers.{l}.", f"vision_encoder.transformer.layers.{l}."
            heads, width = int(v["num_attention_heads"]), int(v["hidden_size"])
            for theirs, ours in VISION.items():
                if theirs in ("attention.q_proj.weight", "attention.k_proj.weight"):
                    self._part(a + theirs, b + ours, rotary_pairs(heads, width // heads))
                else:
                    self._same(a + theirs, b + ours)
        if v:
            self.params["vision_encoder"] = self._vision_params(v)

    def _vision_params(self, v: dict) -> dict:
        p = self.dir / "processor_config.json"
        words = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        added = {a["content"]: int(a["id"]) for a in json.loads((self.dir / "tokenizer.json").read_text(encoding="utf-8")).get("added_tokens", [])}
        rope = (v.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return {**{k: v.get(k) for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size")},
                "max_image_size": v.get("image_size"), "rope_theta": rope, "spatial_merge_size": self.config.get("spatial_merge_size", 2),
                "image_token_id": self.config.get("image_token_id"), "image_break_token_id": added.get(words.get("image_break_token")),
                "image_end_token_id": added.get(words.get("image_end_token"))}

    def need(self, name: str, dtype, shape=None):
        if name not in self.t:
            raise S.ConvertError(f"missing tensor {self.names.get(name, name)} (Mistral's {name})")
        try:
            return super().need(name, dtype, shape)
        except S.ConvertError as e:
            raise S.ConvertError(f"{self.names[name]}: {e}") from None

    # ---- bytes
    def runs(self, name: str, step: int = M.ROWS_PER_JOB):
        if name not in self.rows:
            yield from super().runs(name, step)
            return
        p, off, _, _, _ = self.t[name]
        rows, row = self.rows[name]
        cuts = np.flatnonzero(np.diff(rows) != 1) + 1
        for a, b in zip([0, *cuts.tolist()], [*cuts.tolist(), rows.size]):
            for r0 in range(a, b, step):
                yield p, off + int(rows[r0]) * row, r0, min(step, b - r0)

    def raw(self, name: str) -> bytes:
        if name not in self.rows:
            return super().raw(name)
        row = self.rows[name][1]
        return b"".join(M._pread(p, off, n * row) for p, off, _, n in self.runs(name))

    def values(self, name: str, rows: tuple[int, int] | None = None) -> np.ndarray:
        if name not in self.rows:
            return super().values(name, rows)
        _, _, dtype, shape, _ = self.t[name]
        raw = self.raw(name)
        x = M.bf16_to_f32(raw, shape) if dtype == "BF16" else np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        return x if rows is None else x[rows[0]:rows[1]]

    # ---- what the pack takes from the release
    def sampling(self) -> dict:
        p = self.dir / "generation_config.json"
        gen = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        return {k: float(gen[name]) for k, name in (("temp", "temperature"), ("top_p", "top_p"), ("min_p", "min_p")) if name in gen}

    def tokenizer_kv(self) -> dict:
        split = "|".join(tokenizer.PRE_PATTERNS["mistral5"])
        return {**C.tokenizer_kv(self, "mistral5", split), "mistral5.tokenizer.pattern": split}

    @staticmethod
    def _expert_prefixes(g) -> list[str]:
        layers = [f"{TEXT}layers.{l}." for l, i in enumerate(i for i, c in enumerate(g.pattern) if c != "E") if i in g.moe]
        return layers + ([TEXT + "mtp.layers.0.block."] if g.mtp else [])

    def experts(self, g) -> "Experts":
        return Experts(self, g)


def _expert_job(args):
    """Blobs of a run of experts: [up | down] as NVFP4 blocks and the FP32 tail {up, up, down, 0}."""
    label, n, parts = args
    got = []
    for (wp, woff), (sp, soff), scales, rows, cols in parts:
        codes = np.frombuffer(M._pread(wp, woff, n * rows * cols // 2), np.uint8).reshape(n, rows, cols // 2)
        fine = np.frombuffer(M._pread(sp, soff, n * rows * cols // 16), np.uint8).reshape(n, rows, cols // 16)
        if (fine >= 0x7F).any():
            return f"{label}: an E4M3 scale is negative or NaN"
        if not (np.isfinite(scales).all() and (scales > 0).all()):
            return f"{label}: a matrix scale is not finite and positive"
        got.append((codes, fine, scales))
    out = []
    for e in range(n):
        out += [nvfp4_rows(codes[e], fine[e]).tobytes() for codes, fine, _ in got]
        out.append(np.array([got[0][2][e], got[0][2][e], got[1][2][e], 0.0], dtype="<f4").tobytes())
    return b"".join(out)


class Experts(M.Experts):
    """The `experts` section from NVFP4: per layer with experts n_expert blobs of [up | down | FP32 scales], codes unchanged."""
    TYPE = NVFP4
    ROLES = ("up_proj", "down_proj")
    job = staticmethod(_expert_job)

    def __init__(self, ck: Checkpoint, g):
        self.ck, self.g = ck, g
        self.blob_bytes = g.ff_exp * S.nvfp4_row_bytes(g.latent) + g.latent * S.nvfp4_row_bytes(g.ff_exp) + S.NVFP4_TAIL
        self.prefixes = ck._expert_prefixes(g)
        for p in self.prefixes:
            for role, rows, cols in self._shapes():
                name = f"{p}moe.experts.{role}"
                for n, dtypes, shape in ((name, ("U8",), [g.n_expert, rows, cols // 2]),
                                         (name + "_scale", ("F8_E4M3",), [g.n_expert, rows, cols // 16]),
                                         (name + "_scale_2", ("F32",), None)):
                    have = ck.theirs.get(n)
                    if have is None:
                        raise S.ConvertError(f"missing tensor {n}: routed experts are read from NVFP4")
                    if have[2] not in dtypes or (shape is not None and have[3] != shape) or \
                            (shape is None and math.prod(have[3]) not in (1, g.n_expert)):
                        raise S.ConvertError(f"{n}: {have[2]} {have[3]}, expected {dtypes[0]} {shape or [g.n_expert]}")
        self.layers = [(l, l * g.n_expert * self.blob_bytes, self.blob_bytes) for l in range(len(self.prefixes))]
        self.total = len(self.prefixes) * g.n_expert * self.blob_bytes

    def _shapes(self):
        g = self.g
        return (("up_proj", g.ff_exp, g.latent), ("down_proj", g.latent, g.ff_exp))

    @classmethod
    def names(cls, prefix: str) -> list[str]:
        return [f"{prefix}moe.experts.{role}{k}" for role in cls.ROLES for k in ("", "_scale", "_scale_2", "_input_scale")]

    def jobs(self):
        g, t = self.g, self.ck.theirs
        for p in self.prefixes:
            scales = {}
            for role in self.ROLES:
                path, off, _, _, size = t[f"{p}moe.experts.{role}_scale_2"]
                scales[role] = np.broadcast_to(np.frombuffer(M._pread(path, off, size), "<f4"), (g.n_expert,))
            for e0 in range(0, g.n_expert, M.EXPERTS_PER_JOB):
                n = min(M.EXPERTS_PER_JOB, g.n_expert - e0)
                parts = []
                for role, rows, cols in self._shapes():
                    (wp, woff), (sp, soff) = (t[f"{p}moe.experts.{role}{k}"][:2] for k in ("", "_scale"))
                    parts.append(((wp, woff + e0 * rows * cols // 2), (sp, soff + e0 * rows * cols // 16),
                                  scales[role][e0:e0 + n].copy(), rows, cols))
                yield f"{p}moe.experts {e0} to {e0 + n - 1}", n, parts
