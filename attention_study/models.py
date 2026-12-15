"""ResNet50 avec insertion configurable d'un module d'attention + registre des expériences.

Tag d'expérience : "<ID>_L<stage>" (ex. "E5_L3"), sauf "E0" (aucune attention).
stage i = sortie de layer{i} = conv{i+1}_x : 1->conv2_x (256 canaux), 2->conv3_x (512),
3->conv4_x (1024), 4->conv5_x (2048, avant le Global Average Pooling).
"""
from dataclasses import dataclass
import re

import torch
import torch.nn as nn
from torchvision import models as tvm

from .modules import (SE, CBAM, TripletAttention, TAMLegacy, ScalarGain, FixedGain,
                      TextureAttentionX, STAGE_CHANNELS)


@dataclass(frozen=True)
class Spec:
    kind: str                      # none|se|cbam|triplet|tam_legacy|scalar_gain|fixed_gain|tamx
    gabor_mode: str = "fixed"      # tamx : fixed|learn|learn_c|rand|none
    channel_cond: bool = False
    desc: str = ""


# Numérotation alignée sur le plan E0-E7 de l'étude ; K* = contrôles ; E4b / E5u = variantes d'isolation.
BASE_VARIANTS = {
    "E0":  Spec("none", desc="ResNet50 sans attention (protocole de référence)"),
    "E1":  Spec("se", desc="SE (r=16)"),
    "E2":  Spec("cbam", desc="CBAM"),
    "E3":  Spec("triplet", desc="Triplet Attention"),
    "E4":  Spec("tam_legacy", desc="TAM historique (copie verbatim de benchmark_attention_v2)"),
    "E4b": Spec("tamx", "fixed", False, "TAM-X Gabor fixe, masque spatial (isole la refonte vs E4)"),
    "E5":  Spec("tamx", "learn_c", False, "TAM-X Gabor apprenable CONTRAINT, masque spatial (H1)"),
    "E5u": Spec("tamx", "learn", False, "TAM-X Gabor apprenable NON borné, masque spatial (H1)"),
    "E6":  Spec("tamx", "fixed", True, "TAM-X Gabor fixe + conditionnement par canal (H2)"),
    "E7":  Spec("tamx", "learn_c", True, "TAM-X Gabor apprenable contraint + canal (H1+H2)"),
    "K1":  Spec("scalar_gain", desc="Contrôle : gain scalaire appris X*(1+sigmoid(b))"),
    "K2":  Spec("fixed_gain", desc="Contrôle : gain fixe X*1.5"),
    "K3":  Spec("tamx", "none", False, "Contrôle : TAM-X sans filtrage spatial (|reduce(X)|)"),
    "K4":  Spec("tamx", "rand", False, "Contrôle : TAM-X avec filtres aléatoires fixes"),
}

_TAG = re.compile(r"^(?P<id>[A-Za-z0-9]+?)(?:_L(?P<stage>[1-4]))?$")


def parse_tag(tag):
    mt = _TAG.match(tag)
    if not mt or mt["id"] not in BASE_VARIANTS:
        raise ValueError(f"tag inconnu : {tag!r}. IDs valides : {sorted(BASE_VARIANTS)}")
    vid, stage = mt["id"], mt["stage"]
    spec = BASE_VARIANTS[vid]
    if spec.kind == "none":
        if stage:
            raise ValueError("E0 n'a pas de stage")
        return vid, spec, 0
    if stage is None:
        raise ValueError(f"{vid} : préciser le stage explicitement (ex. {vid}_L4) ; pas de défaut implicite")
    return vid, spec, int(stage)


def make_attention(spec, stage):
    c = STAGE_CHANNELS.get(stage)
    return {
        "none": lambda: nn.Identity(),
        "se": lambda: SE(c),
        "cbam": lambda: CBAM(c),
        "triplet": lambda: TripletAttention(),
        "tam_legacy": lambda: TAMLegacy(c),
        "scalar_gain": lambda: ScalarGain(),
        "fixed_gain": lambda: FixedGain(),
        "tamx": lambda: TextureAttentionX(c, stage=stage, gabor_mode=spec.gabor_mode,
                                          channel_cond=spec.channel_cond),
    }[spec.kind]()


class AttentionResNet50(nn.Module):
    def __init__(self, n_classes, spec, stage, pretrained=True):
        super().__init__()
        self.spec, self.stage = spec, stage
        # Même ordre de construction que train_multi_arch.build_model : backbone puis fc.
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
        self.net = net
        # Le module d'attention est construit APRÈS fc : l'init de fc est identique à E0 pour une même graine.
        self.attn = make_attention(spec, stage)

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        for i, layer in enumerate((n.layer1, n.layer2, n.layer3, n.layer4), start=1):
            x = layer(x)
            if i == self.stage:
                x = self.attn(x)
        return n.fc(torch.flatten(n.avgpool(x), 1))

    def attention_parameters(self):
        return list(self.attn.parameters())


def build_from_tag(tag, n_classes, pretrained=True):
    _, spec, stage = parse_tag(tag)
    return AttentionResNet50(n_classes, spec, stage, pretrained)


def count_params(module):
    tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
    fr = sum(p.numel() for p in module.parameters() if not p.requires_grad)
    buf = sum(b.numel() for b in module.buffers())
    return dict(trainable=tr, frozen=fr, buffers=buf)
