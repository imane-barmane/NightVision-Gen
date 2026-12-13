# NightVision Gen

## 1. Présentation du projet

NightVision Gen est un projet académique réalisé dans le cadre du module d'intelligence artificielle générative visuelle.

L'objectif est de restaurer la visibilité des images en faible luminosité à l'aide d'un modèle de diffusion conditionnel guidé par Retinex, tout en préservant les structures et les objets utiles à la détection.

Le générateur est entraîné entièrement from scratch, sans utiliser de poids préentraînés.

## 2. Objectifs

- Améliorer la visibilité des scènes nocturnes.
- Réduire le bruit des images en faible luminosité.
- Préserver les contours et les structures.
- Étudier l'apport du guidage Retinex.
- Évaluer l'utilité des images restaurées pour la détection d'objets.

## 3. Architecture proposée

Trois configurations seront étudiées :

| Modèle | Architecture |
|---|---|
| A | DDPM conditionné par l'image sombre |
| B | Modèle A + carte d'illumination Retinex |
| C | Modèle B + perte de conservation des contours |

Deux méthodes classiques seront également utilisées comme références : la correction gamma et CLAHE.

## 4. Datasets

- LOL-v1 : restauration d'images.
- LOL-v2 Real Captured : restauration d'images.
- ExDark : évaluation applicative de la détection d'objets.

### Partitions LOL après nettoyage

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| LOL-v1 | 339 | 41 | 15 |
| LOL-v2 Real | 593 | 61 | 100 |
| Total | 932 | 102 | 115 |

### Contrôle des fuites de données

Trois méthodes complémentaires ont été utilisées :

- SHA-256 : détection des doublons exacts.
- pHash : détection des quasi-doublons.
- ResNet18 gelé et similarité cosinus : comparaison dans un espace de caractéristiques.

Au total, 140 paires ont été exclues des données initialement destinées à l'entraînement.

Après nettoyage et regroupement des scènes similaires, aucune correspondance suspecte supplémentaire n'a été détectée entre les partitions selon le seuil cosinus retenu de 0,99.

## 5. Prétraitement

- Conversion RGB.
- Extraction de patches de 128 × 128 pixels.
- Random Crop synchronisé.
- Retournement horizontal synchronisé.
- Normalisation dans l'intervalle [-1, 1].
- Chargement des données avec PyTorch DataLoader.

Les augmentations sont réservées à l'entraînement.

## 6. Technologies utilisées

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Pillow
- Scikit-learn
- Matplotlib
- Google Colab
- Git et GitHub

## 7. Protocole d'évaluation

### Qualité de restauration

- PSNR
- SSIM
- LPIPS
- NIQE
- Saturation et artefacts
- Temps d'inférence DDIM

### Évaluation applicative

Un détecteur préentraîné sur COCO et gelé sera utilisé sur les mêmes images ExDark avant et après restauration.

Les performances seront évaluées avec la mAP et le rappel.

## 8. Reproductibilité

- Partitions fixes et versionnées.
- Graine initiale : 42.
- Configurations d'entraînement sauvegardées.
- Budgets d'entraînement comparables.
- Sauvegarde régulière des checkpoints.
- Intervalles de confiance à 95 % par bootstrap.

## 9. Répartition du travail

| Phase | Responsable |
|---|---|
| Préparation des données | BARMANE Imane |
| Architecture DDPM | TROMBATI Malak |
| Entraînement du modèle A | BARMANE Imane |
| Retinex et modèle B | TROMBATI Malak |
| Conservation des contours et modèle C | BARMANE Imane |
| Évaluation de la restauration | TROMBATI Malak |
| Détection ExDark | BARMANE Imane |
| Ablation et analyse finale | TROMBATI Malak |

Le rapport scientifique et la présentation seront réalisés conjointement.

## 10. Ressources et références

- LOL-v1 : https://www.kaggle.com/datasets/soumikrakshit/lol-dataset
- LOL-v2 : https://huggingface.co/datasets/okhater/lolv2-real
- RetinexNet : https://github.com/weichen582/RetinexNet
- Denoising Diffusion PyTorch : https://github.com/lucidrains/denoising-diffusion-pytorch
- ExDark : https://github.com/cs-chan/Exclusively-Dark-Image-Dataset

## 11. Déclaration d'utilisation de l'intelligence artificielle

ChatGPT a été utilisé comme assistant pédagogique et technique pour la compréhension des concepts, la planification du projet, la proposition de code, le débogage et la documentation.

Les contributions individuelles sont identifiables dans l'historique Git du projet.

Les éventuels codes externes repris ou adaptés seront déclarés au fur et à mesure du développement.

## 12. État d'avancement

- [x] Préparation des données
- [x] Contrôle des fuites
- [x] Création des partitions
- [x] Dataset et DataLoaders
- [ ] Architecture DDPM conditionnelle
- [ ] Entraînement du modèle A
- [ ] Entraînement du modèle B
- [ ] Entraînement du modèle C
- [ ] Évaluation de la restauration
- [ ] Évaluation sur ExDark
- [ ] Étude d'ablation
- [ ] Rapport scientifique


## AI Assistance and External Resources

### AI Assistance

ChatGPT was used as an assistance tool throughout
the development of NightVision Gen, including:

- Technical explanations and architecture design assistance.
- Code generation, debugging and implementation support.
- Experimental protocol design and result interpretation.
- Documentation and scientific writing assistance.

The project authors executed the experiments,
reviewed the implementations and remain responsible
for the submitted work and reported results.

### External Resources

The project relies on the following external resources:

- PyTorch and Torchvision.
- NumPy, Pandas, OpenCV and scikit-image.
- Matplotlib, Pillow and tqdm.
- KaggleHub and Hugging Face Hub.
- Google Colab and Kaggle Notebooks.

### Scientific Foundations

The implemented architectures and algorithms are
based on established research:

- U-Net (Ronneberger et al., 2015).
- DDPM (Ho et al., 2020).
- DDIM (Song et al., 2021).
- Retinex-based low-light image enhancement.

### Datasets

- LOL-v1:
  https://www.kaggle.com/datasets/soumikrakshit/lol-dataset
- LOL-v2 Real:
  https://huggingface.co/datasets/okhater/lolv2-real

### Training and Experimental Integrity

The neural networks were trained from scratch,
without pretrained model weights.

Historical diffusion experiments and corrected-split
experiments are reported separately because their
evaluation protocols differ.

Model C and the ExDark downstream detection
evaluation were not completed within the project scope.


## Model B — Reproducibility limitations

The trained Model B checkpoint at iteration 19,000
and its original per-image evaluation files were lost
following a cloud storage synchronization failure.

Aggregate metrics, training logs and illumination maps
were recovered from the executed Model B notebook.

No earlier checkpoint was substituted.
Full-resolution Model B test outputs are unavailable.

The generated dataset currently contains 217 images
restored by Model A: 102 validation and 115 test images.
