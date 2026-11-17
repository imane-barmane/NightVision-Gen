
# Data Card — NightVision Gen

## 1. Description
NightVision Gen est un projet de restauration
d'images en faible luminosité par diffusion
conditionnelle guidée par Retinex.

## 2. Sources des données
- LOL-v1
- LOL-v2 Real Captured

Les datasets contiennent des paires d'images :
- Low : image en faible luminosité.
- High : image de référence correctement éclairée.

## 3. Données initiales
- Entraînement : 1174 paires.
- Test : 115 paires.

## 4. Nettoyage des données
- Vérification de la correspondance Low/High.
- Vérification de l'intégrité des images.
- Détection des doublons exacts avec SHA-256.
- Détection des quasi-doublons avec pHash.
- Extraction des caractéristiques avec ResNet18 gelé.
- Comparaison par similarité cosinus.

Paires exclues :
- SHA-256 : 6.
- pHash : 134.
- Total : 140.

## 5. Partitions définitives

| Dataset | Train | Validation | Test |
|---------|-------|------------|------|
| LOL-v1  | 339   | 41         | 15   |
| LOL-v2  | 593   | 61         | 100  |
| Total   | 932   | 102        | 115  |

## 6. Prétraitement
- Conversion des images en RGB.
- Extraction de patches de 128 x 128 pixels.
- Random Crop synchronisé.
- Retournement horizontal synchronisé.
- Conversion en tenseurs PyTorch.
- Normalisation entre -1 et 1.

Les augmentations sont réservées à l'entraînement.

## 7. Reproductibilité
- Seed : 42.
- Batch size initial : 8.
- Seuil pHash : 5.
- Extracteur de caractéristiques : ResNet18.
- Seuil de similarité cosinus : 0.99.
- Partitions sauvegardées dans des fichiers CSV.

## 8. Limites
- Nombre limité de scènes indépendantes.
- Risque résiduel de quasi-doublons.
- Certaines images présentent un bruit important.
- Décalage de domaine entre LOL et ExDark.

## 9. Utilisation
Les données LOL servent à entraîner et évaluer
les modèles DDPM A, B et C.
ExDark sera réservé à l'évaluation applicative.

Le générateur sera entièrement entraîné from scratch.

## 10. Licences
Les licences des datasets doivent être vérifiées
avant toute redistribution des images sources.
