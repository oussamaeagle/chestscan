# ChestScan – radiographies thoraciques et explications Grad-CAM

Classification de radiographies thoraciques (4 constats fréquents + « anomalie ») par transfert d'apprentissage d'un **DenseNet121** pré-entraîné sur ImageNet (approche de type CheXNet), avec cartes **Grad-CAM** et contrôle de localisation sur les boîtes annotées par des radiologues. Données publiques **NIH ChestX-ray14**, sous-ensemble documenté de **14 999 radiographies de 3 923 patients**, découpé **par patient**.

**Stack :** Python, TensorFlow 2.16 / Keras 3 (`tf.data`, `tf.GradientTape`), scikit-learn, pandas, matplotlib, Streamlit, pytest.

![Grad-CAM et boîtes annotées NIH](reports/figures/gradcam_bbox.png)

## Résultats

Évaluation sur la **liste de test officielle NIH** restreinte au sous-ensemble : **2 459 images, 153 patients**, jamais vus à l'entraînement ni pour le réglage des seuils. ROC-AUC avec intervalle de confiance à 95 % par bootstrap **au niveau patient**.

| Sortie | Prévalence test | **DenseNet121 fine-tuné** | IC 95 % | Descripteurs ImageNet gelés + rég. logistique | Pixels 32×32 + rég. logistique |
|---|---:|---:|---:|---:|---:|
| Anomalie (≥ 1 des 14 constats) | 63,6 % | **0,598** | 0,555 – 0,640 | 0,571 | 0,529 |
| Infiltration | 25,1 % | **0,613** | 0,580 – 0,644 | 0,595 | 0,579 |
| Effusion (épanchement) | 16,6 % | **0,727** | 0,674 – 0,779 | 0,701 | 0,638 |
| Atelectasis | 12,0 % | **0,616** | 0,574 – 0,658 | 0,628 | 0,599 |
| Cardiomegaly | 6,5 % | **0,737** | 0,654 – 0,815 | 0,739 | 0,666 |
| **Macro (4 constats)** | | **0,673** | | 0,666 | 0,620 |

Sur la validation (568 patients, disjoints du train, utilisée pour l'arrêt précoce et les seuils), le même modèle obtient une AUC macro de **0,761** (Effusion 0,814, Cardiomegaly 0,792, Atelectasis 0,783, Infiltration 0,654). Détail complet : [`reports/metrics.md`](reports/metrics.md).

**Lecture honnête :**

- Le CNN fait nettement mieux que la baseline pixels (+0,053 d'AUC macro), mais le **fine-tuning n'apporte que +0,007** par rapport à une simple régression logistique sur les descripteurs ImageNet gelés : écart inférieur à l'incertitude. Avec 10 743 images d'entraînement et un CPU, l'essentiel du signal vient du pré-entraînement.
- **Écart validation → test (0,761 → 0,673).** Le test officiel NIH n'a pas la même population : sur notre sous-ensemble, 60 % d'images en incidence AP (clichés au lit, patients hospitalisés) contre 29 % à l'entraînement, et 16 images par patient en moyenne (jusqu'à 137) contre 3,4. Les AUC test sont plus basses en AP qu'en PA pour 4 des 5 sorties (Effusion : 0,769 en PA, 0,688 en AP). C'est un **décalage de distribution** réel, que l'on observerait aussi en passant d'une consultation externe à un service de réanimation.
- **Points de fonctionnement** (seuils choisis sur la validation, appliqués au test) : avec le critère de Youden, Effusion détecte 89 % des épanchements pour 39 % de spécificité, Cardiomegaly 64 % pour 71 %. Avec la règle « sensibilité ≥ 0,90 », la sensibilité test atteint 0,91 à 0,98 mais la spécificité tombe entre 0,05 et 0,23 : le modèle n'est pas utilisable comme outil de tri.
- **Calibration** : les probabilités sont surestimées (perte pondérée pour le déséquilibre des classes), voir [`calibration.png`](reports/figures/calibration.png). Ce sont des scores de classement, pas des probabilités cliniques.

<p float="left">
  <img src="reports/figures/roc_curves.png" width="100%" />
</p>

### Grad-CAM : où regarde le modèle ?

Contrôle quantitatif sur les **58 boîtes englobantes NIH** (tracées par des radiologues) qui tombent dans le sous-ensemble, toutes dans le test :

| Constat | Boîtes | « Pointing game » (maximum de la carte dans la boîte) |
|---|---:|---:|
| Cardiomegaly | 18 | **72 %** |
| Infiltration | 8 | 25 % |
| Effusion | 8 | 12 % |
| Atelectasis | 24 | 0 % |
| **Total** | 58 | **28 %** |

En moyenne, 15,4 % de l'énergie Grad-CAM tombe dans la boîte, qui couvre 9,0 % de l'image : c'est 1,7 fois mieux que le hasard, mais loin d'une vraie localisation. Le modèle « regarde » la silhouette cardiaque pour la cardiomégalie (constat étendu et central), mais pas les petites zones d'atélectasie. Les cartes de la dernière couche convolutive font 6×6 à cette résolution : elles sont grossières par construction.

<p float="left">
  <img src="reports/figures/gradcam_cardiomegaly.png" width="49%" />
  <img src="reports/figures/gradcam_effusion.png" width="49%" />
</p>

Les grilles montrent des vrais positifs, des faux positifs et des faux négatifs. Parmi les faux positifs de cardiomégalie figure un cliché AP au lit (mention *PORTABLE*) sans constat : en incidence AP, le cœur paraît plus large, un biais attendu que Grad-CAM aide à repérer. D'autres faux positifs portent en réalité des constats proches (consolidation, épanchement) : le bruit des labels compte aussi. Pour les faux négatifs d'épanchement (score ≤ 0,10), la carte se concentre sur les marqueurs de latéralité « L/R » dans les coins : le peu de signal positif vient d'un raccourci, pas du poumon. La carte étant normalisée image par image, elle paraît intense même quand le score est très bas.

## Démarche

1. **Données** ([`src/download.py`](src/download.py), [`src/data.py`](src/data.py)) : téléchargement des parties `images_001` et `images_002` de l'archive officielle NIH (Box), métadonnées (labels, listes train/test officielles, boîtes) depuis un miroir Hugging Face des fichiers NIH. Chaque image 1024×1024 est convertie en niveaux de gris, redimensionnée **une fois** en 192×192 et stockée dans un cache `.npy` uint8 (550 Mo).
2. **Découpage par patient** : tous les patients présents dans `test_list.txt` vont en test (la liste NIH est déjà disjointe par patient). Les autres sont répartis en train / validation (15 %) par hachage déterministe de l'identifiant patient. Les tests unitaires et `metrics.json` vérifient l'absence de chevauchement (0 patient commun).
3. **Choix de la tâche** : 14 constats sur un sous-ensemble et un CPU donneraient des classes à quelques dizaines de positifs. On garde les **4 constats les plus fréquents** du sous-ensemble ayant un sens radiologique net (Infiltration 15 %, Effusion 9 %, Atelectasis 9 %, Cardiomegaly 2,6 %) et une sortie binaire **« anomalie »** (au moins un des 14 constats, 42 %). Ces 4 constats ont tous des boîtes NIH, ce qui permet de contrôler Grad-CAM.
4. **Modèle** ([`src/model.py`](src/model.py), [`src/train.py`](src/train.py)) : DenseNet121 ImageNet, 5 sorties sigmoïdes, entropie croisée binaire **pondérée par classe** (poids à la CheXNet : w₊ = N₋/N, w₋ = N₊/N).
   - Contrainte CPU (machine partagée, ~10 images/s en inférence) : le réseau est coupé avant `conv5_block13`. Le tronc gelé est calculé **une seule fois** (25 min) et mis en cache. Les 4 derniers blocs denses et la tête sont ensuite entraînés en quelques minutes.
   - Phase 1 : tête seule (Adam 1e-3). Phase 2 : fine-tuning des convolutions de `conv5_block13` à `conv5_block16` (Adam 1e-4, weight decay, BatchNorm gelées). Arrêt précoce sur l'AUC de validation (patients disjoints). Durée totale de l'entraînement : 739 s.
   - **Pas de retournement horizontal** : il placerait le cœur à droite (dextrocardie artificielle) et inverserait les marqueurs « L/R ». L'augmentation prévue (rotation ±7°, zoom ±8 %, contraste) est implémentée dans `augmentation()` et testée. Elle n'est **pas utilisée** ici : le tronc étant mis en cache, chaque variante augmentée demanderait un nouveau passage complet du réseau. Elle servirait pour un entraînement de bout en bout sur GPU.
5. **Évaluation** ([`src/evaluate.py`](src/evaluate.py), [`src/metrics.py`](src/metrics.py)) : ROC-AUC et PR-AUC par sortie, IC par bootstrap patient, seuils choisis sur la validation (Youden et sensibilité ≥ 0,90), matrices de confusion, calibration, comparaison à deux baselines, analyse par incidence PA/AP.
6. **Explicabilité** ([`src/gradcam.py`](src/gradcam.py), [`src/explain.py`](src/explain.py)) : Grad-CAM avec `tf.GradientTape` sur la dernière activation convolutive (`relu`, 6×6×1024), gradient du **logit** (avant sigmoïde, pour éviter la saturation), grilles VP/FP/FN et contrôle sur les boîtes NIH (pointing game, énergie dans la boîte).
7. **Démo** ([`app/streamlit_app.py`](app/streamlit_app.py)) : téléversement d'une radio, scores des 5 sorties et Grad-CAM de la sortie choisie, avec avertissement « pas un dispositif médical ».

## Lancer le projet

```bash
pip install -r requirements.txt
python run_all.py                    # téléchargement (~6 Go) -> cache -> entraînement -> évaluation -> Grad-CAM
python run_all.py --skip download    # si les données sont déjà présentes
pytest -q                            # 14 tests : split patient, prétraitement, Grad-CAM, seuils
streamlit run app/streamlit_app.py   # démo (après entraînement)
```

TensorFlow est limité à 2 threads (`config.setup_tf`). Sur CPU, compter environ 25 min pour le cache du tronc et 12 min pour l'entraînement. Les images, le cache et les poids (`data/`, `models/`) ne sont pas versionnés.

## Structure

```
src/download.py        téléchargement des archives NIH (parties au choix) + métadonnées
src/config.py          chemins, labels, taille d'image, limitation des threads TF
src/data.py            métadonnées, labels, découpage par patient, cache 192×192
src/model.py           DenseNet121 coupé (tronc gelé / derniers blocs), perte pondérée, augmentation
src/features.py        calcul reprenable des activations du tronc
src/train.py           baselines + entraînement en deux phases
src/metrics.py         seuils, sensibilité/spécificité, bootstrap patient
src/evaluate.py        métriques et figures
src/gradcam.py         Grad-CAM (tf.GradientTape) et métriques de localisation
src/explain.py         grilles Grad-CAM et contrôle sur les boîtes NIH
app/streamlit_app.py   démo
reports/               metrics.json, metrics.md, figures
tests/                 tests pytest
```

## Limites

- **Sous-ensemble** : 2 des 12 archives (13 % de NIH ChestX-ray14), avec un test de seulement 153 patients, d'où des IC larges (± 0,04 à 0,08). Les AUC publiées sur le jeu complet (CheXNet : 0,73 à 0,92 sur ces 4 constats, 224 px, GPU, autre découpage) ne sont pas comparables directement.
- **CPU et résolution** : images en 192×192 au lieu de 1024×1024, ce qui défavorise les petites lésions. Seuls les 4 derniers blocs denses sont réentraînés, sans augmentation.
- **Bruit des labels** : les labels NIH sont extraits automatiquement des comptes rendus par traitement du langage (précision supérieure à 90 % selon les auteurs). Une partie des « faux positifs » est donc probablement mal étiquetée, et l'AUC mesurée a un plafond.
- **Décalage de distribution** : le test officiel contient surtout des clichés AP de patients suivis longtemps. Le modèle n'a été validé ni sur un autre hôpital ni sur un autre appareil.
- **Grad-CAM** montre les zones qui ont fait monter le score, pas une localisation de la lésion. Les cartes sont grossières (6×6) et peuvent mettre en avant des raccourcis (incidence, texte « PORTABLE », matériel). Le pointing game de 0 % sur l'atélectasie le rappelle.
- **Ce n'est pas un dispositif médical.** Aucun usage clinique, diagnostic ou de tri : projet pédagogique de démonstration.

## Source des données

X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, R. M. Summers, *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, IEEE CVPR 2017. Données : **NIH Clinical Center**, [https://nihcc.app.box.com/v/ChestXray-NIHCC](https://nihcc.app.box.com/v/ChestXray-NIHCC). Les illustrations de `reports/figures/` sont issues de ce jeu public. Le NIH demande de citer l'article et de mentionner le NIH Clinical Center comme fournisseur des données.

Références méthodologiques : P. Rajpurkar et al., *CheXNet*, 2017 ; R. R. Selvaraju et al., *Grad-CAM*, ICCV 2017.
