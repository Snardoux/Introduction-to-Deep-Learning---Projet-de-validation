# LayerCAM — Exploring Hierarchical Class Activation Maps

> Projet de validation — Introduction au Deep Learning  
> Albert School · 2025–2026

Implémentation du papier :  
**P.-T. Jiang, C.-B. Zhang, Q. Hou, M.-M. Cheng, Y. Wei**, "LayerCAM: Exploring Hierarchical Class Activation Maps for Localization", *IEEE Transactions on Image Processing*, vol. 30, pp. 5875–5888, 2021. [doi:10.1109/TIP.2021.3089943](https://doi.org/10.1109/TIP.2021.3089943)

---

## Contenu du dépôt

```
.
├── LayerCAM_project.ipynb   # Notebook principal (à exécuter sur Google Colab)
├── requirements.txt         # Dépendances Python (exécution locale)
└── README.md
```

---

## Lancer le notebook

### Option 1 — Google Colab (recommandé)

1. Ouvrir [Google Colab](https://colab.research.google.com/)
2. `Fichier > Ouvrir un notebook > GitHub` → coller l'URL du dépôt
3. `Exécution > Modifier le type d'exécution > GPU (T4)`
4. `Exécution > Tout exécuter`

Toutes les données (STL-10) sont téléchargées automatiquement dans `/content/data`.  
Les figures sont sauvegardées dans `/content/figures`.

### Option 2 — Exécution locale

```bash
# Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt

# Lancer Jupyter
jupyter notebook LayerCAM_project.ipynb
```

---

## Structure du notebook

| Section | Contenu |
|---------|---------|
| 0 — Setup | Imports, seeds, device, constantes de configuration |
| 1 — Données & modèle | ResNet-50 pré-entraîné (ImageNet), dataset STL-10 test (8 000 images) |
| 2 — Baseline Grad-CAM | Repris du TP4 ; visualisation sur 6 images |
| 3 — LayerCAM | Implémentation from scratch ; comparaison directe avec Grad-CAM |
| 4 — Analyse hiérarchique | LayerCAM sur `layer1` → `layer4` ; grille 3 × 4 |
| 5 — Fusion multi-couches | `fuse_layercams` ; 4 variantes comparées |
| 6 — Évaluation quantitative | Average Drop ↓ et Average Increase ↑ sur 500 images (tqdm) |
| 7 — Discussion critique | ~550 mots : ce qui est reproduit, limites, pistes d'amélioration |

---

## Résultats attendus

Le notebook produit les fichiers suivants dans `figures/` :

| Fichier | Contenu |
|---------|---------|
| `02_gradcam_baseline.png` | Grad-CAM sur 6 images STL-10 |
| `03_layercam_layer4.png` | LayerCAM (layer4) sur les mêmes 6 images |
| `04_hierarchy_grid.png` | Grille hiérarchique layer1–layer4 |
| `05_fusion_variants.png` | Comparaison des stratégies de fusion |
| `06_metrics_bars.png` | Barres Average Drop / Average Increase |
| `06_metrics.csv` | Tableau numérique des métriques |

---

## Choix techniques

- **Backbone** : ResNet-50 (`torchvision.models.ResNet50_Weights.DEFAULT`), gelé, mode `eval()`.
- **Dataset** : STL-10 test split (96 × 96 px → 224 × 224 px après resize). Préféré à CIFAR-10 pour la résolution spatiale.
- **Aucune librairie CAM externe** : tout est implémenté from scratch dans le style du TP4.
- **Seed fixée** : `SEED = 42` (Python, NumPy, PyTorch).

---

## Dépendances principales

| Paquet | Version testée |
|--------|----------------|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0 |
| torchvision | ≥ 0.15 |
| matplotlib | ≥ 3.7 |
| pandas | ≥ 2.0 |
| tqdm | ≥ 4.65 |
| Pillow | ≥ 9.0 |
