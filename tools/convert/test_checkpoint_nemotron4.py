"""End-to-end tests for tools/convert/checkpoint_nemotron4.py: one synthetic mini model is written in Mistral's layout
(test_checkpoint_mistral5.make_release) and, by the row orders and names NVIDIA's own loader states, in the Hugging Face layout of
Nemotron 4. Both are converted with convert.py --checkpoint, and every tensor the two models share has to come out the same; what
Nemotron 4 has of its own (NVFP4 experts, a one-head indexer, the router's, decay's and drafter's switches) is checked by itself."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_mistral5 as M  # noqa: E402
import checkpoint_nemotron4 as N  # noqa: E402
import model_sections as S  # noqa: E402
import test_checkpoint_mistral5 as T  # noqa: E402
import tokenizer  # noqa: E402
from checkpoint_experts import nvfp4_rows  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

TEXT = "model.language_model."
KIND = {"M": "linear_attention", "*E": "shortcut_moe_attn", "ME": "shortcut_moe_gdp", "-": "mlp"}
LAYERS = ["M", "*E", "ME", "-"]   # M*EME- of the mini release


def config(**text) -> dict:
    p = T.params()
    moe, gdp, v = p["moe"], p["gdp"], p["vision_encoder"]
    return {
        "architectures": ["Nemotron4ForConditionalGeneration"], "model_type": "nemotron4", "image_token_id": 10, "spatial_merge_size": 2,
        "vision_config": {"model_type": "pixtral", "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
                          **{k: v[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                                               "image_size", "patch_size")}},
        "text_config": {
            "model_type": "nemotron4_text", "vocab_size": p["vocab_size"], "hidden_size": p["dim"], "layer_types": [KIND[x] for x in LAYERS],
            "max_position_embeddings": p["max_position_embeddings"], "tie_word_embeddings": False, "rms_norm_eps": p["norm_eps"],
            "num_attention_heads": p["n_heads"], "num_key_value_heads": 1, "head_dim": p["head_dim"], "index_topk": 16,
            "index_head_dim": 128, "intermediate_size": p["hidden_dim"], "mlp_hidden_act": "relu2", "activation_clamp_value": 16.0,
            "gdp_num_heads": gdp["n_v_heads"], "gdp_num_groups": gdp["n_qk_heads"], "gdp_head_dim": gdp["v_head_dim"],
            "gdp_key_head_dim": gdp["qk_head_dim"], "gdp_num_householder": 3, "gdp_conv_kernel": 4, "gdp_norm_eps": p["norm_eps"],
            "gdp_g_clamp_value": 5.0, "n_routed_experts": moe["num_experts"], "num_experts_per_tok": moe["num_experts_per_tok"],
            "moe_intermediate_size": moe["expert_hidden_dim"], "moe_shared_expert_intermediate_size": moe["expert_hidden_dim"],
            "moe_latent_size": moe["expert_latent_dim"], "routed_scaling_factor": moe["routed_scale"], "moe_router_bias_space": "logit",
            "moe_shortcut_disable_mtp": True, "wide_residual_num_streams": 3, "wide_residual_retention_max_forget": 0.1,
            "num_nextn_predict_layers": 3, **text}}


def householder_major(x, heads, steps):
    return x.reshape(heads, steps, -1, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)


def half_split_pairs(x, heads):
    return x.reshape(heads, -1, 2, x.shape[1]).swapaxes(1, 2).reshape(x.shape)


def write_nvidia(src: pathlib.Path, root: pathlib.Path, rng, cfg=None, edit=None) -> dict:
    """The mini release `src` in NVIDIA's layout; returns the routed experts written, {prefix: {role: (codes, scales, FP32)}}."""
    cfg = cfg or config()
    ck = M.Checkpoint(src)
    g = M.Geometry(ck.params)
    kind = {"BF16": "<u2", "F32": "<f4"}

    def get(name):
        return np.frombuffer(ck.raw(name), kind[ck.t[name][2]]).reshape(ck.t[name][3])
    out, experts = {}, {}

    def put(theirs, x, dtype="BF16"):
        out[theirs] = (dtype, x)

    def same(theirs, ours):
        if ours in ck.t:
            put(theirs, get(ours), ck.t[ours][2])
    for theirs, ours in N.TOP.items():
        same(theirs, ours)
    at, H, steps = 0, g.gdp_heads, g.gdp_n
    places = []
    for l, x in enumerate(LAYERS):
        places.append((f"{TEXT}layers.{l}.", f"layers.{at}.", x))
        at += len(x)
    for a, b, x in places + [(TEXT + "mtp.layers.0.block.", "mtp_layers.0.", "*E")]:
        single = "mixer_" if x.endswith("E") else ""
        for theirs, ours in (N.MLP if x == "-" else N.BLOCK | (N.DELTA if x[0] == "M" else N.ATTENTION)).items():
            if x != "-" and theirs.startswith(("residual_connection", "mixer_residual_connection")) and \
                    not theirs.startswith(single + "residual_connection"):
                continue
            if "indexer" not in theirs and not (a.endswith("block.") and theirs == "shortcut_input_layernorm.weight"):
                same(a + theirs, b + ours)
        if x[0] == "M":
            w = {k: get(f"{b}attention.{k}.weight") for k in ("wo_gate", "wv", "wk", "wq", "w_beta", "w_decay")}
            put(a + "mixer.in_proj.weight", np.concatenate([
                w["wo_gate"], householder_major(w["wv"], H, steps), householder_major(w["wk"], H, steps), w["wq"],
                householder_major(w["w_beta"], H, steps), w["w_decay"]]))
            c = {k: get(f"{b}attention.{k}_conv1d.weight") for k in "vkq"}
            put(a + "mixer.conv1d.weight", np.concatenate([householder_major(c["v"], H, steps), householder_major(c["k"], H, steps),
                                                           c["q"]])[:, None, :])
        if x[0] == "*":
            for k in ("q_proj", "k_proj"):
                put(f"{a}self_attn.indexer.{k}.weight", T.bf16(rng.normal(0, 0.02, size=(128, g.n_embd))))
        if x.endswith("E"):
            experts[a] = {}
            for role, rows, cols in (("up_proj", g.ff_exp, g.latent), ("down_proj", g.latent, g.ff_exp)):
                codes = rng.integers(0, 256, size=(g.n_expert, rows, cols // 2), dtype=np.uint8)
                fine = rng.integers(1, 0x70, size=(g.n_expert, rows, cols // 16), dtype=np.uint8)
                whole = rng.uniform(1e-4, 1e-2, size=g.n_expert).astype("<f4")
                name = f"{a}moe.experts.{role}"
                out[name], out[name + "_scale"], out[name + "_scale_2"] = ("U8", codes), ("F8_E4M3", fine), ("F32", whole)
                out[name + "_input_scale"] = ("F32", np.ones(g.n_expert, "<f4"))
                experts[a][role] = (codes, fine, whole)
    for l in range(2):
        a, b = f"model.vision_tower.transformer.layers.{l}.", f"vision_encoder.transformer.layers.{l}."
        for theirs, ours in N.VISION.items():
            x = get(b + ours)
            put(a + theirs, half_split_pairs(x, 2) if theirs in ("attention.q_proj.weight", "attention.k_proj.weight") else x,
                ck.t[b + ours][2])
    if edit:
        edit(out)
    root.mkdir(parents=True, exist_ok=True)
    names = sorted(out)
    for i, part in enumerate((names[::2], names[1::2])):
        T.write_safetensors(root / f"model-0000{i + 1}-of-00002.safetensors", {n: out[n] for n in part})
    (root / "config.json").write_text(json.dumps(cfg))
    tk = T.tekken()
    toks, merges = M.tekken_bpe(tk)
    spell = ["".join(M._bytes_to_unicode()[c] for c in t) for t in toks]
    words = {3: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 2: "</s>", 1: "<s>"}
    added = [{"id": i, "content": words.get(i, f"<SPECIAL_{i}>"), "special": True} for i in range(1000)]
    (root / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {t: 1000 + i for i, t in enumerate(spell)}, "merges": [[spell[a], spell[b]] for a, b in merges]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "|".join(tokenizer.PRE_PATTERNS["mistral5"])}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}]},
        "added_tokens": added}))
    (root / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "add_bos_token": True}))
    (root / "processor_config.json").write_text(json.dumps({"image_break_token": "[IMG_BREAK]", "image_end_token": "[IMG_END]"}))
    (root / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_p": 0.95}))
    return experts


def tensors(pack: pathlib.Path) -> dict:
    mf = ModelFile(str(pack))
    meta = json.loads(mf.read("meta"))
    raw = mf.read("gguf")
    return {n: (e["type"], e["shape"], raw[e["offset"]:e["offset"] + e["bytes"]]) for n, e in meta["tensors"].items()}


@needs_regex
class TestNemotron4Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.src, cls.root, cls.out = base / "mistral", base / "nvidia", base / "nemotron.basalt"
        T.make_release(cls.src, np.random.default_rng(5))
        cls.written = write_nvidia(cls.src, cls.root, np.random.default_rng(6))
        cls.proc = T.convert(cls.root, cls.out)
        cls.other = base / "nano.basalt"
        cls.nano = T.convert(cls.src, cls.other)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def setUp(self):
        self.assertEqual(self.proc.returncode, 0, f"stdout:\n{self.proc.stdout}\nstderr:\n{self.proc.stderr}")
        self.assertEqual(self.nano.returncode, 0, self.nano.stderr)

    def test_shared_tensors_are_the_same_in_both_layouts(self):
        ours, nano = tensors(self.out), tensors(self.other)
        own = {n for n in nano if "idx_" in n} | {"mtp.moe_norm"}
        self.assertEqual(set(nano) - own, {n for n in ours if "idx_" not in n})
        release = {n: e["how"] for n, e in json.loads(ModelFile(str(self.other)).read("meta"))["tensors"].items()}
        again = 0
        for n in sorted(set(nano) - own):
            self.assertEqual(ours[n][:2], nano[n][:2], n)
            if release[n] != "mxfp8_release":
                self.assertEqual(ours[n][2], nano[n][2], n)
            else:   # Mistral rounds these with scales of its own; NVIDIA's layout has none
                again += 1
        self.assertGreater(again, 4)
        ck = M.Checkpoint(self.src)
        want = b"".join(M.mxfp8_scaled(ck.values(f"layers.1.attention.{k}.weight"), None) for k in ("wq", "wk", "wv"))
        self.assertEqual(ours["blk.1.attn_qkv"][2], want)

    def test_one_head_indexer(self):
        ours = tensors(self.out)
        ck = N.Checkpoint(self.root)
        self.assertEqual({n for n in ours if n.startswith("blk.1.idx_")}, {"blk.1.idx_q", "blk.1.idx_kw"})
        name = TEXT + "layers.1.self_attn.indexer.{}_proj.weight"
        p, off, _, shape, n = ck.theirs[name.format("k")]
        self.assertEqual(ours["blk.1.idx_kw"], ("BF16", [128, 128], M._pread(p, off, n)))
        p, off, _, shape, n = ck.theirs[name.format("q")]
        self.assertEqual(ours["blk.1.idx_q"][2], M.mxfp8_scaled(M.bf16_to_f32(M._pread(p, off, n), shape), None))

    def test_experts_keep_their_codes_and_scales(self):
        mf = ModelFile(str(self.out))
        blob = 128 * 36 + 64 * 72 + 16
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [f"{i} 40 40 {i * 4 * blob} {blob}" for i in range(3)])
        raw = mf.read("experts")
        self.assertEqual(len(raw), 3 * 4 * blob)
        for l, prefix in enumerate((TEXT + "layers.1.", TEXT + "layers.2.", TEXT + "mtp.layers.0.block.")):
            up, down = self.written[prefix]["up_proj"], self.written[prefix]["down_proj"]
            for e in range(4):
                want = nvfp4_rows(up[0][e], up[1][e]).tobytes() + nvfp4_rows(down[0][e], down[1][e]).tobytes() + \
                    np.array([up[2][e], up[2][e], down[2][e], 0], "<f4").tobytes()
                at = (l * 4 + e) * blob
                self.assertEqual(raw[at:at + blob], want, f"{prefix} expert {e}")

    def test_settings(self):
        kv = json.loads(ModelFile(str(self.out)).read("meta"))["gguf_kv"]
        nano = json.loads(ModelFile(str(self.other)).read("meta"))["gguf_kv"]
        own = {"mistral5.attention.indexer.scoring": "dot", "mistral5.expert_router_bias_space": "logit", "mistral5.nextn_shortcut": False}
        for k, v in own.items():
            self.assertEqual(kv[k], v, k)
            self.assertNotIn(k, nano)
        self.assertAlmostEqual(kv["mistral5.gdp.decay_clamp"], 5.0)
        self.assertEqual(kv["mistral5.attention.indexer.head_count"], 1)
        self.assertEqual((kv["general.file_type"], nano["general.file_type"]), (40, 39))
        self.assertAlmostEqual(kv["general.sampling.temp"], 0.6, places=6)
        self.assertNotIn("general.sampling.min_p", kv)
        skip = {"general.name", "general.license", "general.file_type", "mistral5.attention.indexer.head_count", "mistral5.tokenizer.version",
                "tokenizer.ggml.unknown_token_id"}
        for k, v in nano.items():
            if k not in skip and not k.startswith(("general.sampling", "tokenizer.ggml.tokens", "mistral5.tokenizer")):
                self.assertEqual(kv[k], v, k)

    def test_verify_accepts_the_pack_and_refuses_another_release(self):
        r = T.verify(self.out, self.root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        other = pathlib.Path(self.td.name) / "other"
        write_nvidia(self.src, other, np.random.default_rng(7))
        self.assertNotEqual(T.verify(self.out, other).returncode, 0)

    def test_nothing_of_the_checkpoint_is_left_unread(self):
        self.assertEqual(N.Checkpoint(self.root).unused, [])

    def check_refused(self, pattern, edit=None, **text):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "bad"
            write_nvidia(self.src, root, np.random.default_rng(6), config(**text), edit)
            r = T.convert(root, pathlib.Path(td) / "bad.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertRegex(r.stderr + r.stdout, pattern)

    def test_what_the_architecture_does_not_run_is_refused(self):
        self.check_refused("unknown layer types", layer_types=["linear_attention", "shortcut_moe_attn", "shortcut_moe_gdp", "mamba"])
        self.check_refused("gdp_num_groups", gdp_num_groups=1)
        self.check_refused("no index_topk", index_topk=None)
        self.check_refused("index_num_heads", index_num_heads=4)

    def test_damaged_tensors_are_refused_by_their_own_name(self):
        q = TEXT + "layers.1.self_attn.q_proj.weight"
        self.check_refused(f"missing tensor {q}", lambda t: t.pop(q))
        name = TEXT + "layers.2.moe.experts.up_proj_scale"

        def nan(t):
            fine = t[name][1].copy()
            fine[1, 2, 3] = 0x7F
            t[name] = ("F8_E4M3", fine)
        self.check_refused("layers.2.moe.experts 0 to 3: an E4M3 scale is negative or NaN", nan)
        mixer = TEXT + "layers.0.mixer.in_proj.weight"
        self.check_refused("in_proj.weight: .* rows, expected", lambda t: t.update({mixer: ("BF16", np.concatenate([t[mixer][1]] * 2))}))


class TestRowOrders(unittest.TestCase):
    def test_orders_undo_nvidias(self):
        x = np.arange(4 * 3 * 8)[:, None]
        self.assertTrue(np.array_equal(householder_major(x, 4, 3)[N.steps_first(4, 3, 8)], x))
        y = np.arange(4 * 16)[:, None]
        self.assertTrue(np.array_equal(half_split_pairs(y, 4)[N.rotary_pairs(4, 16)], y))

    def test_a_release_without_settings_is_refused(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(S.ConvertError, "config.json not found"):
            M.release(td)


if __name__ == "__main__":
    unittest.main()
