"""Lance les variantes d'attention avec EXACTEMENT le protocole de train_multi_arch.py
(mêmes prétraitements, Adam, ReduceLROnPlateau, early stopping sur val macro-F1, AMP).
Seul build_model est remplacé. Sorties au même format : <out>/<tag>/seed<k>/{metrics.json,
test_predictions.csv,history.csv,best.pt} + variant_info.json + learned_gabor.json.

Exemple (benchmark/ comme répertoire courant) :
  python -m attention_study.run_experiments --manifest <classification_manifest_group.csv> \
      --out runs/attn --variants E0 E1 E2 E3 E4 --stages 4 --seeds 42 43 44
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_multi_arch as tma                                   # noqa: E402
from attention_study.models import (BASE_VARIANTS, build_from_tag, count_params, parse_tag)  # noqa: E402
from attention_study.modules import TextureAttentionX            # noqa: E402

_STATE = {}


def _build(tag, n_classes, pretrained=True):
    model = build_from_tag(tag, n_classes, pretrained)
    _STATE["model"] = model
    return model


def _install_module_lr_mult(mult):
    """Applique lr*mult aux paramètres du module d'attention, pour TOUTES les variantes (E0 n'en a pas).
    mult=1.0 => protocole de référence strict (aucun patch)."""
    if mult == 1.0:
        return
    import torch.optim as optim
    base_adam = optim.Adam

    def adam(params, lr, **kw):
        model = _STATE["model"]
        att = {id(p) for p in model.attn.parameters()}
        rest = [p for p in model.parameters() if id(p) not in att]
        groups = [{"params": rest, "lr": lr}]
        if att:
            groups.append({"params": list(model.attn.parameters()), "lr": lr * mult})
        return base_adam(groups, lr=lr, **kw)
    optim.Adam = adam


def _dump_info(run_dir, tag):
    import torch
    model = _STATE["model"]
    vid, spec, stage = parse_tag(tag)
    info = dict(tag=tag, id=vid, stage=stage, desc=spec.desc, spec=spec.__dict__,
                total=count_params(model), attention=count_params(model.attn))
    (run_dir / "variant_info.json").write_text(json.dumps(info, indent=2))
    ck = run_dir / "best.pt"
    if ck.exists() and isinstance(model.attn, TextureAttentionX):
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        out = dict(gain=float(model.attn.gain))
        if model.attn.bank is not None:
            out["gabor"] = model.attn.bank.describe()
        (run_dir / "learned_gabor.json").write_text(json.dumps(out, indent=2))


def _publish(run_dir, final_dir):
    """Copie scratch -> destination (Drive). metrics.json en DERNIER : sa présence = run complet (reprise sûre)."""
    final_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(run_dir.iterdir()):
        if f.name != "metrics.json":
            shutil.copy2(f, final_dir / f.name)
    shutil.copy2(run_dir / "metrics.json", final_dir / "metrics.json")
    shutil.rmtree(run_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", help=f"IDs parmi {sorted(BASE_VARIANTS)}")
    ap.add_argument("--stages", nargs="+", type=int, default=[4], choices=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--manifest")
    ap.add_argument("--out")
    ap.add_argument("--split-col", default="new_split")
    ap.add_argument("--path-col", default="v3_destination_path")
    ap.add_argument("--class-col", default="canonical_class")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--module-lr-mult", type=float, default=1.0,
                    help="1.0 = protocole de référence (P1). Une autre valeur = protocole de sensibilité (P2), "
                         "à appliquer à TOUTES les variantes.")
    ap.add_argument("--scratch", default=None,
                    help="dossier LOCAL (ex. /content/scratch) : entraînement hors Drive, puis copie du run complet "
                         "vers --out (Drive). Recommandé sur Colab.")
    ap.add_argument("--keep-ckpt", choices=["all", "none"], default="all",
                    help="none : supprime best.pt après l'évaluation (économise ~100 Mo/run sur Drive)")
    ap.add_argument("--no-pretrained", action="store_true", help="debug uniquement")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for k, v in BASE_VARIANTS.items():
            print(f"{k:4s} {v.desc}")
        return

    for need in ("variants", "manifest", "out"):
        if not getattr(a, need):
            ap.error(f"--{need} est requis")
    tags = []
    for v in a.variants:
        if BASE_VARIANTS[v].kind == "none":
            tags.append(v)
        else:
            tags += [f"{v}_L{s}" for s in a.stages]

    df = pd.read_csv(a.manifest)
    for c in (a.split_col, a.path_col, a.class_col):
        assert c in df.columns, f"colonne absente : {c!r}"
    df["_split"] = df[a.split_col].astype(str).str.lower().replace({"validation": "val"})
    classes = sorted(df[a.class_col].unique())
    df["label_idx"] = df[a.class_col].map({c: i for i, c in enumerate(classes)})
    print("partitions :", df["_split"].value_counts().to_dict(), "| classes :", len(classes))

    tma.build_model = _build
    _install_module_lr_mult(a.module_lr_mult)

    for tag in tags:
        parse_tag(tag)
        for seed in a.seeds:
            final_dir = Path(a.out) / tag / f"seed{seed}"
            if (final_dir / "metrics.json").exists():
                print("skip (déjà fait) :", final_dir)
                continue
            run_dir = Path(a.scratch) / tag / f"seed{seed}" if a.scratch else final_dir
            if a.scratch and run_dir.exists():
                shutil.rmtree(run_dir)          # run interrompu : on repart de zéro
            run_dir.mkdir(parents=True, exist_ok=True)
            ns = argparse.Namespace(arch=tag, manifest=a.manifest, epochs=a.epochs, patience=a.patience,
                                    lr=a.lr, workers=a.workers, no_pretrained=a.no_pretrained,
                                    holdout_source=None, source_col=None, path_col=a.path_col)
            r = tma.train_one(ns, seed, df, classes, run_dir)
            r.update(module_lr_mult=a.module_lr_mult, tag=tag)
            (run_dir / "metrics.json").write_text(json.dumps(r, indent=2))
            _dump_info(run_dir, tag)
            if a.keep_ckpt == "none":
                (run_dir / "best.pt").unlink(missing_ok=True)
            if a.scratch:
                _publish(run_dir, final_dir)
            print(f"==> {tag} seed {seed}: acc {r['accuracy']:.4f} F1 {r['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
