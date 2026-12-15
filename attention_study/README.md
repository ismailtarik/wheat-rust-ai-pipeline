# attention_study — étude contrôlée du TAM sur le benchmark blé

À placer dans `benchmark/attention_study/` (à côté de `train_multi_arch.py`). Aucun fichier existant n'est modifié.
`run_experiments.py` importe `train_multi_arch` et ne remplace que `build_model` : prétraitement, Adam (lr 1e-4),
ReduceLROnPlateau, early stopping (patience 7) sur le macro-F1 de validation, AMP et format des sorties sont **ceux du protocole de référence**.

## Pré-requis avant tout entraînement (bloquants)
1. **Manifeste = split par groupes** (`classification_v4_group/classification_manifest_group.csv`, colonnes `new_split`, `v3_destination_path`, `canonical_class`, `group_id`). Le script d'attention historique lisait le split v3 aléatoire.
2. **Un seul jeu de graines** : 42 43 44 (défaut ici).
3. **E0 réentraîné avec ce même script** : on ne compare jamais à un E0 issu d'un autre protocole (50 vs 20 epochs, etc.).
4. Aucun réglage d'hyperparamètre ou de configuration Gabor (`STAGE_GABOR`) sur le jeu de test.

## Commandes
```bash
cd benchmark
python -m pytest attention_study/tests -q                     # 99 tests
python -m attention_study.run_experiments --list
# Étape 0-2 : référence, baselines, TAM historique, contrôles (layer4 = conv5_x)
python -m attention_study.run_experiments --manifest M.csv --out runs/attn \
       --variants E0 E1 E2 E3 E4 K1 K2 K3 K4 --stages 4
# Étapes 3-4 : H1 / H2
python -m attention_study.run_experiments --manifest M.csv --out runs/attn --variants E4b E5 E5u E6 E7 --stages 4
# Étape 5 : H3 (profondeur) -- conv2_x..conv5_x
python -m attention_study.run_experiments --manifest M.csv --out runs/attn --variants E1 E2 E3 E4b E5 E7 --stages 1 2 3 4
# Statistiques et coûts
python -m attention_study.compare_models --runs runs/attn --manifest M.csv --reference E0 --out runs/attn/stats
python -m attention_study.cost_profile --variants E0 E1 E2 E3 E4 E4b E5 E7 --stages 4 --out runs/attn/cost.csv
```
Le TAM historique (E4) n'a de sens qu'en `_L4` (comparaison avec l'existant). Les graines sont des arguments de `--seeds`.

## Matrice d'ablation (un facteur à la fois)
| ID | Rôle | Ce qui change par rapport à |
|---|---|---|
| E0 | référence | — |
| E1/E2/E3 | SE, CBAM, Triplet | génériques (copies verbatim) |
| E4 | TAM historique | copie verbatim, 2 paramètres |
| K1, K2 | gain scalaire appris / fixe ×1.5 | **E4 ≈ K1 ?** (test de l'hypothèse « E4 = gain global ») |
| K3 | TAM-X sans filtrage spatial | contribue-t-il le filtrage ? |
| K4 | TAM-X, filtres aléatoires fixes | le Gabor est-il spécifique ? |
| E4b | TAM-X, Gabor fixe, masque spatial | **refonte** (orientations conservées, identité à l'init, réflexion) vs E4 |
| E5u / E5 | Gabor apprenable non borné / borné | H1 : E4b → E5u → E5 |
| E6 | E4b + conditionnement par canal | H2 : E4b → E6 |
| E7 | E5 + canal | H1+H2 (interaction : E7−E5 vs E6−E4b) |

Lecture : E4b−E4 mesure la refonte ; E5−E4b isole la capacité d'apprendre Gabor ; E6−E4b isole le canal ; K3/K4 vs E4b isolent la contribution du filtrage et de la forme de Gabor. À budget de paramètres différent (E6/E7 ≫ E4b), comparer aussi à K-contrôles et rapporter les paramètres.

## Protocoles
* **P1 (principal)** : `--module-lr-mult 1.0`, protocole de référence strict.
* **P2 (sensibilité, à déclarer d'avance)** : `--module-lr-mult 10` pour **toutes** les variantes. Justification : avec Adam lr 1e-4, un scalaire d'init 0 (gain de TAM-X, w/b de TAM) bouge d'au plus ~1e-4 par pas ; le module peut être sous-entraîné en P1. Si les conclusions changent entre P1 et P2, le dire dans l'article.

## Statistiques
* McNemar exact **par graine** sur les prédictions appariées (même test set), Holm sur la famille des candidats.
* IC95 % bootstrap **par groupes** de Δaccuracy et Δmacro-F1.
* Variabilité entre graines : moyenne ± σ (ddof=1) et Δ par graine, **descriptifs** (n=3). Ne pas écrire « significatif » sur la base de 3 graines ; une conclusion forte = Δ de même signe sur les 3 graines **et** IC bootstrap excluant 0 **et** McNemar-Holm < 0,05 sur chacune.
* Limite : les 3 graines partagent le même test set ; l'IC reflète l'incertitude d'échantillonnage du test, pas la variabilité de la partition.

## Hypothèses et critères de réfutation (formulés avant les résultats)
| Hyp. | Prédiction | Réfutée si |
|---|---|---|
| H0-gain | E4 ≈ K1 ≈ K2 | E4 > K1 de façon consistante |
| H1 | E5 > E4b ; E5 ≥ E5u | Δ ≤ 0 ou non reproductible entre graines |
| H2 | E6 > E4b, à coût raisonnable | Δ ≤ 0, ou E6 ≤ E1/E2 à paramètres comparables |
| H3 | effet dépendant de la profondeur, différent pour TAM-X et SE/CBAM/Triplet | profil identique ou plat |
| Spécificité | E4b/E5 > K3, K4 | K3 ou K4 ≈ E4b |

## Choix de conception de TAM-X (hypothèses, non validées expérimentalement)
Réduction C→8 apprise ; 8 orientations conservées (pas de moyenne/max) ; padding réfléchi ; noyau ≤ taille de carte par profondeur (`STAGE_GABOR`) ; `X' = X·(1+γ·tanh(l))`, γ init 0 ⇒ identité exacte ; tête canal de rang faible (d=32). La borne inférieure `X(1+γ tanh)` peut descendre sous 1 (suppression possible), contrairement au TAM historique. Les bornes Gabor (σ∈[0,5 ; k/2], λ∈[2 ; k], γ∈[0,25 ; 1]) sont des choix à justifier dans l'article.

## Limites
* Gabor sur des cartes profondes (7×7, 14×14) analyse l'agencement d'activations sémantiques, pas la texture de l'image ; l'étude de profondeur (H3) est justement le test.
* Ce paquet a été testé unitairement et en fumée (jeu synthétique), **pas entraîné sur vos données** : aucun résultat de performance n'existe à ce stade.

## Google Colab + Drive
Utiliser `study_colab.ipynb` (fourni à part). Principes :
* **Images sur le disque local** (`/content/data`) : lire des milliers de fichiers depuis Drive pendant l'entraînement est lent et fragile. Un `.zip` des images sur Drive se décompresse bien plus vite qu'un dossier copié fichier par fichier.
* `colab_utils.prepare_manifest` réécrit les chemins vers le disque local, vérifie que tous les fichiers existent et **qu'aucun `group_id` n'est réparti sur plusieurs partitions** (échec explicite sinon). Le manifeste réécrit est conservé sur Drive : `compare_models` doit recevoir ce même manifeste.
* `--scratch /content/scratch` : entraînement local, puis copie vers Drive du run **complet** (`metrics.json` copié en dernier = marqueur de run terminé). Après déconnexion, relancer les mêmes cellules : les runs terminés sont sautés, le run interrompu est refait **depuis le début** (pas de reprise intra-run).
* `--keep-ckpt none` : supprime `best.pt` (~100 Mo/run). Une grille complète (≈ 45 configurations × 3 graines) peut dépasser un quota Drive de 15 Go ; conserver les checkpoints (`all`) seulement pour E0, E4, E5, E7 en layer4.
* Boucles **par graine** : en cas de manque de temps GPU, on dispose de comparaisons complètes sur la graine 42 avant 43 et 44. Trois graines restent nécessaires pour toute conclusion (voir « Statistiques »).
* Mesurer d'abord la durée d'un run (`train_time_s` dans `metrics.json`) avant de planifier la grille ; les sessions gratuites sont plus courtes et le GPU n'est pas garanti.
