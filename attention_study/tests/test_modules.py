"""Tests unitaires : dimensions, gradients, nombre de paramètres, contraintes, équivalence avec l'original.
Lancer depuis benchmark/ :  python -m pytest attention_study/tests -q
"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))

from attention_study.modules import (SE, CBAM, TripletAttention, TAMLegacy, ScalarGain, FixedGain,
                                     GaborBank, TextureAttentionX, STAGE_CHANNELS, STAGE_GABOR)
from attention_study.models import (BASE_VARIANTS, parse_tag, make_attention, build_from_tag,
                                    AttentionResNet50, count_params)

STAGE_HW = {1: 56, 2: 28, 3: 14, 4: 7}
TAMX_IDS = [k for k, v in BASE_VARIANTS.items() if v.kind == "tamx"]


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------- dimensions
@pytest.mark.parametrize("vid", [k for k in BASE_VARIANTS if k != "E0"])
@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_output_shape_and_finite(vid, stage):
    torch.manual_seed(0)
    mod = make_attention(BASE_VARIANTS[vid], stage).eval()
    c, hw = STAGE_CHANNELS[stage], STAGE_HW[stage]
    x = torch.relu(torch.randn(2, c, hw, hw))
    y = mod(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


# ---------------------------------------------------------------- identité à l'init
@pytest.mark.parametrize("vid", TAMX_IDS)
@pytest.mark.parametrize("stage", [1, 4])
def test_tamx_is_identity_at_init(vid, stage):
    mod = make_attention(BASE_VARIANTS[vid], stage).eval()
    x = torch.relu(torch.randn(2, STAGE_CHANNELS[stage], STAGE_HW[stage], STAGE_HW[stage]))
    assert torch.equal(mod(x), x)


def test_legacy_tam_init_is_constant_gain_1p5():
    x = torch.relu(torch.randn(2, 64, 7, 7))
    assert torch.allclose(TAMLegacy(64)(x), 1.5 * x)


# ---------------------------------------------------------------- gradients
def _perturbed(vid, stage=3):
    torch.manual_seed(0)
    mod = make_attention(BASE_VARIANTS[vid], stage)
    mod.gain.data.fill_(0.3)                      # sort du point d'identité
    x = torch.relu(torch.randn(4, STAGE_CHANNELS[stage], STAGE_HW[stage], STAGE_HW[stage]))
    return mod, x


@pytest.mark.parametrize("vid", ["E5", "E5u", "E7"])
def test_learnable_gabor_params_receive_gradient(vid):
    mod, x = _perturbed(vid)
    mod(x).pow(2).mean().backward()
    for n in ("theta", "raw_sigma", "raw_wavelength", "raw_gamma"):
        g = getattr(mod.bank, n).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, n
    assert mod.gain.grad is not None


@pytest.mark.parametrize("vid", ["E4b", "E6", "K4"])
def test_fixed_bank_has_no_trainable_gabor_params(vid):
    mod, x = _perturbed(vid)
    assert not any(n.startswith("bank.") for n, _ in mod.named_parameters())
    mod(x).pow(2).mean().backward()
    assert mod.reduce[0].weight.grad.abs().sum() > 0      # le reste est bien entraîné


def test_channel_head_receives_gradient():
    mod, x = _perturbed("E7")
    mod(x).pow(2).mean().backward()
    assert mod.channel_head.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- spatial vs canal
def test_spatial_gate_shared_across_channels_and_channel_gate_is_not():
    for vid, expect_varying in (("E4b", False), ("E6", True)):
        mod, x = _perturbed(vid)
        mod.eval()
        if expect_varying:      # init aléatoire des têtes : on s'assure d'un biais de canal non nul
            torch.nn.init.normal_(mod.channel_head.bias, std=1.0)
        x = x.abs() + 0.5                               # strictement positif : rapport y/x bien défini
        ratio = mod(x) / x
        std_over_channels = ratio.std(dim=1).mean().item()
        assert (std_over_channels > 1e-3) == expect_varying, (vid, std_over_channels)


# ---------------------------------------------------------------- contraintes Gabor
def test_constrained_bounds_hold_under_extreme_raw_values():
    for k in (3, 5, 9):
        bank = GaborBank(k=k, sigma=1.0, wavelength=2.5, gamma=0.5, mode="learn_c")
        for n in ("raw_sigma", "raw_wavelength", "raw_gamma"):
            getattr(bank, n).data.uniform_(-60, 60)
        v = bank.values()
        for n in ("sigma", "wavelength", "gamma"):
            lo, hi = bank.bounds[n]
            assert (v[n] >= lo - 1e-6).all() and (v[n] <= hi + 1e-6).all(), (k, n)
        ker = bank.kernels()
        assert torch.isfinite(ker).all()
        assert ker.abs().sum(dim=(1, 2, 3)).allclose(torch.ones(8), atol=1e-4)
        assert ker.sum(dim=(1, 2, 3)).abs().max() < 1e-5


def test_unconstrained_stays_positive_but_can_leave_bounds():
    bank = GaborBank(k=5, mode="learn")
    bank.raw_wavelength.data.fill_(math.log(50.0))
    assert (bank.values()["wavelength"] > bank.bounds["wavelength"][1]).all()
    assert (bank.values()["sigma"] > 0).all()


def test_init_values_match_requested_for_all_stages():
    for stage, kw in STAGE_GABOR.items():
        bank = GaborBank(mode="learn_c", **kw)
        v = bank.values()
        for n in ("sigma", "wavelength", "gamma"):
            assert torch.allclose(v[n], torch.full((8,), kw[n]), atol=1e-4), (stage, n)
        fixed = GaborBank(mode="fixed", **kw)
        assert torch.allclose(bank.kernels(), fixed.kernels(), atol=1e-5)     # même point de départ


def test_kernel_not_larger_than_feature_map_for_default_stages():
    for s, kw in STAGE_GABOR.items():
        assert kw["k"] // 2 < STAGE_HW[s]


def test_oversized_kernel_raises_clear_error():
    mod = TextureAttentionX(16, stage=4, gabor_kw=dict(k=9))
    with pytest.raises(ValueError):
        mod(torch.randn(1, 16, 3, 3))


# ---------------------------------------------------------------- orientations conservées
def test_fixed_bank_is_orientation_selective():
    bank = GaborBank(k=7, sigma=2.0, wavelength=4.0, mode="fixed")
    ys = torch.arange(28).float()
    horiz = torch.sin(2 * math.pi * ys / 4)[:, None].expand(28, 28)
    vert = horiz.t()
    out = []
    for img in (horiz, vert):
        r = torch.nn.functional.conv2d(img[None, None], bank.kernels(), padding=3).abs().mean(dim=(0, 2, 3))
        out.append(int(r.argmax()))
    assert out[0] != out[1]


# ---------------------------------------------------------------- comptes de paramètres
def test_param_counts_of_reference_modules():
    assert n_trainable(SE(2048)) == 526_464
    assert n_trainable(CBAM(2048)) == 524_386
    assert n_trainable(TripletAttention()) == 300
    leg = TAMLegacy(2048)
    assert n_trainable(leg) == 2 and sum(b.numel() for b in leg.buffers()) == 8 * 9 * 9
    assert n_trainable(ScalarGain()) == 1 and n_trainable(FixedGain()) == 0


@pytest.mark.parametrize("vid,learn,chan", [("E4b", 0, False), ("E5", 32, False), ("E5u", 32, False),
                                            ("E6", 0, True), ("E7", 32, True)])
def test_param_count_tamx_matches_formula(vid, learn, chan):
    c, m, d, O = 2048, 8, 32, 8
    expected = (c * m + 2 * m                 # reduce conv + BN
                + learn                       # 4 paramètres x 8 orientations (theta, sigma, lambda, gamma)
                + (m * O) * d + 2 * d         # embed conv + BN
                + d * 1 + 1                   # tête spatiale
                + (d * c + c if chan else 0)  # tête canal
                + 1)                          # gain
    if learn:
        expected += 0
    mod = make_attention(BASE_VARIANTS[vid], 4)
    assert n_trainable(mod) == expected


# ---------------------------------------------------------------- reproductibilité / init
def test_same_seed_same_init():
    def build():
        torch.manual_seed(7)
        return make_attention(BASE_VARIANTS["E7"], 3)
    a, b = build().state_dict(), build().state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_fc_init_identical_across_variants_for_same_seed():
    ws = []
    for tag in ("E0", "E1_L4", "E5_L3", "E7_L2"):
        torch.manual_seed(123)
        ws.append(build_from_tag(tag, 17, pretrained=False).net.fc.weight.clone())
    assert all(torch.equal(ws[0], w) for w in ws[1:])


def test_parse_tag_rules():
    assert parse_tag("E0")[2] == 0 and parse_tag("E5_L3")[2] == 3
    for bad in ("E5", "E0_L4", "E9_L4", "E5_L5"):
        with pytest.raises(ValueError):
            parse_tag(bad)


# ---------------------------------------------------------------- réseau complet
@pytest.mark.parametrize("tag", ["E0", "E5_L3", "E7_L4", "E3_L1"])
def test_full_network_forward_backward(tag):
    torch.manual_seed(0)
    net = build_from_tag(tag, 17, pretrained=False)
    net.train()
    x = torch.randn(2, 3, 224, 224)
    out = net(x)
    assert out.shape == (2, 17)
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_bfloat16_autocast_forward_is_finite():
    mod, x = _perturbed("E7", stage=4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(mod(x)).all()


# ---------------------------------------------------------------- équivalence avec l'original
def _load_original():
    p = BENCH / "benchmark_attention_v2.py"
    if not p.exists():
        pytest.skip("benchmark_attention_v2.py absent")
    sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location("orig_bench", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name,new_cls,c", [("TAM", TAMLegacy, 64), ("SE", SE, 64), ("CBAM", CBAM, 64),
                                            ("TripletAttention", TripletAttention, None)])
def test_legacy_copies_match_original(name, new_cls, c):
    orig = _load_original()
    torch.manual_seed(0)
    o = getattr(orig, name)(c) if c else getattr(orig, name)()
    n = new_cls(c) if c else new_cls()
    n.load_state_dict(o.state_dict())               # mêmes noms de paramètres/buffers
    if name == "TAM":                               # sortir du point de gate constant
        for mod in (o, n):
            mod.proj.weight.data.fill_(5.0)
    x = torch.relu(torch.randn(2, 64, 7, 7))
    o.eval(); n.eval()
    assert torch.allclose(o(x), n(x), atol=1e-6)
