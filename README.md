
# NightVision Gen

## Présentation

NightVision Gen est un projet académique d'intelligence artificielle générative visuelle visant à améliorer les images en faible luminosité à l'aide de modèles de diffusion conditionnelle guidés par Retinex.

Les modèles neuronaux de restauration ont été entraînés from scratch, sans poids préentraînés.

## Équipe

- BARMANE Imane
- TROMBATI Malak

EMSI — Année universitaire 2026-2027.

## Méthodes étudiées

- Modèle A : DDPM conditionné par l'image sombre.
- Modèle B : DDPM avec guidage Retinex.
- Direct U-Net : restauration supervisée directe.
- Gamma et CLAHE : méthodes classiques de référence.

La génération par diffusion utilise DDIM (50 étapes) et une fusion de patches chevauchants avec une fenêtre de Hann.

## Datasets

- [LOL-v1](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset)
- [LOL-v2 Real](https://huggingface.co/datasets/okhater/lolv2-real)

Après nettoyage, 1 149 paires ont été conservées :

| Train | Validation | Test |
|---:|---:|---:|
| 932 | 102 | 115 |

Le prétraitement comprend la détection des doublons, le contrôle des scènes similaires, les augmentations synchronisées et l'extraction de patches de 128 × 128 pixels.

## Résultats

### Comparaison en pleine résolution — Validation

| Méthode | PSNR (dB) | SSIM |
|---|---:|---:|
| Image sombre | 7.96 | 0.1699 |
| Gamma | 15.37 | 0.4877 |
| CLAHE | 9.42 | 0.2937 |
| **Direct U-Net** | **17.22** | **0.6883** |
| Modèle A | 12.52 | 0.6682 |

### Comparaison historique A/B — 4 graines

| Modèle | PSNR (dB) | SSIM |
|---|---:|---:|
| A | 11.69 ± 0.33 | 0.5942 |
| B | 11.79 ± 0.36 | 0.5945 |

Les performances de A et B restent proches. Le Direct U-Net obtient les meilleures métriques en pleine résolution.

Sur les 115 images de test, le modèle A atteint un PSNR moyen de 12.41 dB et un SSIM de 0.6521.

## Livrables

- Code source et notebooks expérimentaux.
- Résultats quantitatifs et visualisations.
- Dataset original.
- Dataset généré : 217 images restaurées par A.
- Article scientifique au format IEEE.

Les datasets et l'article sont fournis séparément du dépôt.

## Technologies

Python, PyTorch, Torchvision, NumPy, Pandas, Matplotlib, OpenCV, Google Colab et Kaggle.

## Limites et perspectives

- Présence d'artefacts chromatiques dans les images générées.
- Coût d'inférence élevé des modèles de diffusion.
- Partitions corrigées après l'entraînement initial de A et B, limitant la comparaison.
- Perte du checkpoint final de B et de ses résultats détaillés par image. Les métriques agrégées sont conservées dans le notebook exécuté.
- Modèle C, supervision dans l'espace des caractéristiques et évaluation ExDark non finalisés.

## Références et ressources externes

- U-Net — Ronneberger et al., 2015.
- DDPM — Ho et al., 2020.
- DDIM — Song et al., 2021.
- [RetinexNet](https://github.com/weichen582/RetinexNet)
- [Denoising Diffusion PyTorch](https://github.com/lucidrains/denoising-diffusion-pytorch)

## Déclaration d'utilisation de l'IA

ChatGPT a été utilisé pour l'assistance à la conception, le débogage et la rédaction scientifique.

Les étudiantes restent responsables des implémentations, des expériences et des résultats présentés.
