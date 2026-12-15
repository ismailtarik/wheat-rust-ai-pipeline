"""Modules d'attention pour l'étude contrôlée sur le benchmark blé.

Organisation
------------
1. Modules HÉRITÉS (copies verbatim de benchmark_attention_v2.py, NON modifiées) :
   SE, CBAM, TripletAttention, TAMLegacy (= TAM de E4). Un test unitaire vérifie
   l'équivalence numérique avec l'original. Ne pas modifier : elles servent de
   références reproductibles.
2. Contrôles : ScalarGain (gain scalaire appris), FixedGain (gain fixe).
3. Nouveaux modules : GaborBank (fixe / apprenable / apprenable contraint / aléatoire)
   et TextureAttentionX (TAM-X : orientations conservées, identité à l'init,
   conditionnement par canal optionnel).

Les choix de conception de la partie 3 sont des HYPOTHÈSES de travail ; aucun résultat
expérimental n'est présumé.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# 1. Modules hérités (verbatim de benchmark_attention_v2.py)
# --------------------------------------------------------------------------- #

class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, h, 1), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(self.pool(x))


class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 1)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True).values], 1)))


class CBAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ca = ChannelAttention(c)
        self.sa = SpatialAttention(7)

    def forward(self, x):
        return self.sa(self.ca(x))


class TripletGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        z = torch.cat([x.max(1, keepdim=True).values, x.mean(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.bn(self.conv(z)))


class TripletAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.cw = TripletGate()
        self.hc = TripletGate()
        self.hw = TripletGate()

    def forward(self, x):
        a = self.cw(x.permute(0, 2, 1, 3).contiguous()).permute(0, 2, 1, 3).contiguous()
        b = self.hc(x.permute(0, 3, 2, 1).contiguous()).permute(0, 3, 2, 1).contiguous()
        c = self.hw(x)
        return (a + b + c) / 3.0


def make_gabor_bank(k=9, sigma=2.0, wavelength=4.0, gamma=0.5):
    if k % 2 == 0:
        raise ValueError("Gabor kernel size must be odd")
    coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernels = []
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        xr = xx * np.cos(theta) + yy * np.sin(theta)
        yr = -xx * np.sin(theta) + yy * np.cos(theta)
        g = torch.exp(-(xr ** 2 + gamma ** 2 * yr ** 2) / (2 * sigma ** 2))
        kernel = g * torch.cos(2 * np.pi * xr / wavelength)
        kernel = kernel - kernel.mean()
        kernels.append(kernel / (kernel.abs().sum() + 1e-8))
    return torch.stack(kernels).unsqueeze(1)


class TAMLegacy(nn.Module):
    """TAM de E4 (benchmark_attention_v2.py). Moyenne des canaux -> 8 Gabor fixes 9x9
    -> moyenne de |réponse| -> sigmoid(conv1x1 scalaire) -> X*(1+gate). 2 paramètres."""

    def __init__(self, c):
        super().__init__()
        self.register_buffer("gabor_bank", make_gabor_bank())
        self.proj = nn.Conv2d(1, 1, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        texture = x.mean(1, keepdim=True)
        responses = F.conv2d(texture, self.gabor_bank, padding=self.gabor_bank.shape[-1] // 2)
        strength = responses.abs().mean(1, keepdim=True)
        gate = torch.sigmoid(self.proj(strength))
        return x * (1.0 + gate)


# --------------------------------------------------------------------------- #
# 2. Contrôles
# --------------------------------------------------------------------------- #

class ScalarGain(nn.Module):
    """Contrôle K1 : X*(1+sigmoid(b)), b scalaire appris, init 0 (=> x1.5 comme TAMLegacy à l'init).
    Aucune information de texture. Si TAMLegacy ne fait pas mieux, il se comporte comme un gain."""

    def __init__(self, c=None):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x * (1.0 + torch.sigmoid(self.b))


class FixedGain(nn.Module):
    """Contrôle K2 : X*1.5 fixe, 0 paramètre."""

    def __init__(self, c=None, gain=1.5):
        super().__init__()
        self.register_buffer("g", torch.tensor(float(gain)))

    def forward(self, x):
        return x * self.g


# --------------------------------------------------------------------------- #
# 3. TAM-X
# --------------------------------------------------------------------------- #

# Profondeur d'insertion : stage i = sortie de layer{i} (conv{i+1}_x).
# Carte à 224x224 : 56, 28, 14, 7. Noyau choisi <= taille de carte (padding réfléchi).
# Valeurs d'initialisation = choix de conception, à ne PAS ajuster sur le test.
STAGE_CHANNELS = {1: 256, 2: 512, 3: 1024, 4: 2048}
STAGE_GABOR = {
    1: dict(k=9, sigma=2.0, wavelength=4.0, gamma=0.5),
    2: dict(k=7, sigma=1.75, wavelength=4.0, gamma=0.5),
    3: dict(k=5, sigma=1.5, wavelength=3.0, gamma=0.5),
    4: dict(k=5, sigma=1.25, wavelength=3.0, gamma=0.5),
}


def _gabor_kernels(theta, sigma, wavelength, gamma, k):
    """theta, sigma, wavelength, gamma : tenseurs (O,). Retourne (O,1,k,k), moyenne nulle, norme L1 = 1."""
    coords = torch.arange(k, dtype=theta.dtype, device=theta.device) - (k - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    th, sg, wl, gm = (v.view(-1, 1, 1) for v in (theta, sigma, wavelength, gamma))
    xr = xx * torch.cos(th) + yy * torch.sin(th)
    yr = -xx * torch.sin(th) + yy * torch.cos(th)
    g = torch.exp(-(xr ** 2 + gm ** 2 * yr ** 2) / (2 * sg ** 2)) * torch.cos(2 * math.pi * xr / wl)
    g = g - g.mean(dim=(1, 2), keepdim=True)
    g = g / (g.abs().sum(dim=(1, 2), keepdim=True) + 1e-8)
    return g.unsqueeze(1)


def _inv_bounded(v, lo, hi):
    p = (v - lo) / (hi - lo)
    if not 0.0 < p < 1.0:
        raise ValueError(f"valeur d'init {v} hors de l'intervalle ouvert ({lo}, {hi})")
    return math.log(p / (1 - p))


class GaborBank(nn.Module):
    """Banc de n_orient filtres de Gabor réels (phase cosinus), (O,1,k,k).

    mode
      fixed    : tous les paramètres en buffers (non entraînables).
      learn    : theta, sigma, wavelength, gamma entraînables par orientation ; sigma/lambda/gamma
                 sont paramétrés en log (positivité seule, AUCUNE borne supérieure).
      learn_c  : idem, mais sigma, lambda, gamma bornés par sigmoïde dans
                 sigma in [0.5, k/2], lambda in [2, k], gamma in [0.25, 1]
                 (lambda >= 2 : Nyquist ; lambda <= k : au moins une période dans le noyau ;
                 sigma <= k/2 : enveloppe non tronquée brutalement). theta est périodique : non borné.
      rand     : noyaux aléatoires fixes, centrés, normalisés L1 (contrôle « pas spécifique à Gabor »).
    """
    MODES = ("fixed", "learn", "learn_c", "rand")

    def __init__(self, n_orient=8, k=5, sigma=1.5, wavelength=3.0, gamma=0.5, mode="fixed", rand_seed=0):
        super().__init__()
        if k % 2 == 0:
            raise ValueError("k doit être impair")
        if mode not in self.MODES:
            raise ValueError(f"mode inconnu : {mode}")
        self.k, self.O, self.mode = k, n_orient, mode
        self.bounds = dict(sigma=(0.5, k / 2), wavelength=(2.0, float(k)), gamma=(0.25, 1.0))
        theta0 = torch.arange(n_orient, dtype=torch.float32) * math.pi / n_orient
        ones = torch.ones(n_orient)
        init = dict(sigma=sigma, wavelength=wavelength, gamma=gamma)
        if mode == "fixed":
            self.register_buffer("theta", theta0)
            for n, v in init.items():
                self.register_buffer(n, ones * v)
        elif mode == "rand":
            g = torch.Generator().manual_seed(rand_seed)
            ker = torch.randn(n_orient, 1, k, k, generator=g)
            ker = ker - ker.mean(dim=(2, 3), keepdim=True)
            ker = ker / (ker.abs().sum(dim=(2, 3), keepdim=True) + 1e-8)
            self.register_buffer("rand_kernels", ker)
        elif mode == "learn":
            self.theta = nn.Parameter(theta0.clone())
            for n, v in init.items():
                setattr(self, f"raw_{n}", nn.Parameter(ones * math.log(v)))
        else:  # learn_c
            self.theta = nn.Parameter(theta0.clone())
            for n, v in init.items():
                lo, hi = self.bounds[n]
                setattr(self, f"raw_{n}", nn.Parameter(ones * _inv_bounded(v, lo, hi)))

    def values(self):
        """Valeurs effectives (theta, sigma, wavelength, gamma), chacune (O,)."""
        if self.mode == "fixed":
            return dict(theta=self.theta, sigma=self.sigma, wavelength=self.wavelength, gamma=self.gamma)
        if self.mode == "rand":
            raise RuntimeError("mode rand : pas de paramètres de Gabor")
        out = dict(theta=self.theta)
        for n in ("sigma", "wavelength", "gamma"):
            raw = getattr(self, f"raw_{n}")
            if self.mode == "learn":
                out[n] = torch.exp(raw).clamp_min(1e-3)
            else:
                lo, hi = self.bounds[n]
                out[n] = lo + (hi - lo) * torch.sigmoid(raw)
        return out

    def kernels(self):
        if self.mode == "rand":
            return self.rand_kernels
        with torch.autocast(device_type="cuda", enabled=False):
            v = self.values()
            return _gabor_kernels(v["theta"].float(), v["sigma"].float(), v["wavelength"].float(),
                                  v["gamma"].float(), self.k)

    @torch.no_grad()
    def describe(self):
        if self.mode == "rand":
            return {"mode": "rand"}
        v = self.values()
        d = {n: [round(float(t), 5) for t in v[n]] for n in v}
        d["theta_deg"] = [round(math.degrees(float(t)) % 180.0, 3) for t in v["theta"]]
        d["mode"] = self.mode
        return d


class TextureAttentionX(nn.Module):
    """TAM-X : attention guidée par la texture, orientations conservées, identité à l'init.

        t  = BN(Conv1x1_{C->m}(X))                         réduction apprise des canaux
        r  = |depthwise_Gabor_{O orientations}(pad_reflect(t))|     (B, m*O, H, W)
        u  = ReLU(BN(Conv1x1_{mO->d}(r)))                  embedding de texture (B, d, H, W)
        l  = Conv1x1_{d->1}(u)                      [+ Conv1x1_{d->C}(u) si channel_cond]
        X' = X * (1 + gain * tanh(l)),   gain init 0  =>  X' = X exactement à l'initialisation.

    gabor_mode : fixed | learn | learn_c | rand | none  (none : r = |t|, sans filtrage spatial)
    channel_cond : False -> masque spatial (B,1,H,W) partagé par tous les canaux ;
                   True  -> logit additif spatial + canal, donc gate (B,C,H,W) dépendant du canal ET
                   de la texture locale (facteur de rang faible, d=32 << C).
    """

    def __init__(self, c, stage=4, m=8, d=32, n_orient=8, gabor_mode="fixed", channel_cond=False,
                 gabor_kw=None, gain_init=0.0, rand_seed=0):
        super().__init__()
        if gabor_mode not in GaborBank.MODES + ("none",):
            raise ValueError(gabor_mode)
        self.m, self.d, self.stage = m, d, stage
        self.gabor_mode, self.channel_cond = gabor_mode, channel_cond
        self.reduce = nn.Sequential(nn.Conv2d(c, m, 1, bias=False), nn.BatchNorm2d(m))
        if gabor_mode == "none":
            self.bank, in_ch = None, m
        else:
            kw = dict(STAGE_GABOR[stage])
            kw.update(gabor_kw or {})
            self.bank = GaborBank(n_orient=n_orient, mode=gabor_mode, rand_seed=rand_seed, **kw)
            in_ch = m * n_orient
        self.embed = nn.Sequential(nn.Conv2d(in_ch, d, 1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.spatial_head = nn.Conv2d(d, 1, 1)
        self.channel_head = nn.Conv2d(d, c, 1) if channel_cond else None
        self.gain = nn.Parameter(torch.tensor(float(gain_init)))
        self.record = False
        self.last_stats = None

    def forward(self, x):
        t = self.reduce(x)
        if self.bank is None:
            r = t.abs()
        else:
            p = self.bank.k // 2
            if p >= min(t.shape[-2:]):
                raise ValueError(f"noyau {self.bank.k}x{self.bank.k} trop grand pour la carte {tuple(t.shape[-2:])}")
            w = self.bank.kernels().repeat(self.m, 1, 1, 1).to(t.dtype)       # (m*O,1,k,k), groups=m
            r = F.conv2d(F.pad(t, (p, p, p, p), mode="reflect"), w, groups=self.m).abs()
        u = self.embed(r)
        logit = self.spatial_head(u)
        if self.channel_head is not None:
            logit = logit + self.channel_head(u)
        a = torch.tanh(logit)
        if self.record:
            with torch.no_grad():
                a32 = a.float()
                self.last_stats = dict(a_mean=a32.mean().item(), a_std_spatial=a32.std(dim=(2, 3)).mean().item(),
                                       a_std_channel=(a32.std(dim=1).mean().item() if a32.shape[1] > 1 else 0.0),
                                       gain=float(self.gain))
        return x * (1.0 + self.gain * a)
