"""Utilitaires Google Colab : préparation du manifeste pour un disque local + contrôles d'intégrité.

Pourquoi : lire 12 484 images depuis Google Drive pendant l'entraînement est très lent et sujet aux erreurs
d'E/S ; on copie les images sur le disque local de Colab (/content/data) et on réécrit les chemins du manifeste.
"""
import os
from pathlib import Path

import pandas as pd


def detect_prefix(paths):
    """Plus grand dossier commun à tous les chemins (à confirmer visuellement avant de copier)."""
    dirs = [os.path.dirname(str(p)) for p in paths]
    return os.path.commonpath(dirs)


def prepare_manifest(manifest_in, manifest_out, new_root, old_prefix=None, path_col="v3_destination_path",
                     split_col="new_split", group_col="group_id", class_col="canonical_class",
                     check_files=True, strict=True):
    """Réécrit path_col : old_prefix -> new_root, puis contrôle :
      * existence de tous les fichiers (si check_files) ;
      * AUCUN group_id présent dans plusieurs partitions (split par groupes effectif) ;
      * effectifs par partition et par classe.
    Retourne (DataFrame, rapport dict)."""
    df = pd.read_csv(manifest_in)
    for c in (path_col, split_col, class_col):
        if c not in df.columns:
            raise KeyError(f"colonne absente du manifeste : {c!r}")
    old = old_prefix or detect_prefix(df[path_col])
    rel = df[path_col].astype(str).map(lambda p: os.path.relpath(p, old))
    if rel.str.startswith("..").any():
        raise ValueError(f"des chemins ne sont pas sous le préfixe {old!r}")
    df[path_col] = rel.map(lambda r: str(Path(new_root) / r))

    rep = dict(old_prefix=old, new_root=str(new_root), n=len(df),
               splits=df[split_col].value_counts().to_dict(), n_classes=int(df[class_col].nunique()))
    if check_files:
        missing = [p for p in df[path_col] if not os.path.exists(p)]
        rep["n_missing_files"] = len(missing)
        rep["missing_examples"] = missing[:5]
        if missing and strict:
            raise FileNotFoundError(f"{len(missing)} fichiers introuvables (ex. {missing[:3]}) : "
                                    f"les images ont-elles été copiées dans {new_root} ?")
    if group_col in df.columns:
        nsplit = df.groupby(group_col)[split_col].nunique()
        rep["groups_spanning_several_splits"] = int((nsplit > 1).sum())
        if (nsplit > 1).any() and strict:
            raise ValueError(f"{int((nsplit > 1).sum())} groupes sont répartis sur plusieurs partitions : "
                             "ce manifeste n'est PAS un split par groupes valide.")
    else:
        rep["groups_spanning_several_splits"] = None
        print(f"ATTENTION : colonne {group_col!r} absente : fuite par quasi-doublons non vérifiable.")
    Path(manifest_out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_out, index=False)
    return df, rep
