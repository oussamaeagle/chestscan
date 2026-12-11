# Métriques ChestScan

Sous-ensemble NIH ChestX-ray14 : **14999 images, 3923 patients**. Découpage par patient (chevauchements : {'train_val': 0, 'train_test': 0, 'val_test': 0}).

## Effectifs et prévalences

| Split | Images | Patients | Anomalie | Infiltration | Effusion | Atelectasis | Cardiomegaly |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 10743 | 3202 | 38,1 % (4095) | 13,5 % (1453) | 8,1 % (867) | 8,7 % (940) | 1,9 % (209) |
| val | 1797 | 568 | 32,7 % (588) | 10,6 % (191) | 5,9 % (106) | 6,3 % (114) | 1,5 % (27) |
| test | 2459 | 153 | 63,6 % (1563) | 25,1 % (616) | 16,6 % (409) | 12,0 % (296) | 6,5 % (160) |

Images en incidence AP (au lit, patients hospitalisés) : train 29 %, val 27 %, test 60 % ; images par patient : train 3,4, val 3,2, test 16,1.

## ROC-AUC sur le test

| Sortie | DenseNet121 | IC 95 % (bootstrap patients) | PR-AUC | Descr. gelés + LR | Pixels + LR |
|---|---:|---:|---:|---:|---:|
| Anomalie | **0,598** | 0,555 – 0,640 | 0,702 | 0,571 | 0,529 |
| Infiltration | **0,613** | 0,580 – 0,644 | 0,319 | 0,595 | 0,579 |
| Effusion | **0,727** | 0,674 – 0,779 | 0,365 | 0,701 | 0,638 |
| Atelectasis | **0,616** | 0,574 – 0,658 | 0,186 | 0,628 | 0,599 |
| Cardiomegaly | **0,737** | 0,654 – 0,815 | 0,190 | 0,739 | 0,666 |
| **Macro (4 constats)** | **0,673** | | 0,265 | 0,666 | 0,620 |

## Validation vs test, et test par incidence (DenseNet121)

| Sortie | AUC validation | AUC test | AUC test PA | AUC test AP |
|---|---:|---:|---:|---:|
| Anomalie | 0,696 | 0,598 | 0,639 | 0,594 |
| Infiltration | 0,654 | 0,613 | 0,559 | 0,571 |
| Effusion | 0,814 | 0,727 | 0,769 | 0,688 |
| Atelectasis | 0,783 | 0,616 | 0,652 | 0,601 |
| Cardiomegaly | 0,792 | 0,737 | 0,779 | 0,710 |
| **Macro (4 constats)** | 0,761 | 0,673 | | |

## Seuil de Youden (choisi sur la validation)

| Sortie | Seuil | Sensibilité | Spécificité | VPP | VPN | VP | FP | VN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anomalie | 0,511 | 0,82 | 0,30 | 0,67 | 0,50 | 1285 | 623 | 273 | 278 |
| Infiltration | 0,401 | 0,91 | 0,17 | 0,27 | 0,86 | 563 | 1522 | 321 | 53 |
| Effusion | 0,483 | 0,89 | 0,39 | 0,23 | 0,95 | 363 | 1249 | 801 | 46 |
| Atelectasis | 0,492 | 0,69 | 0,45 | 0,15 | 0,91 | 204 | 1196 | 967 | 92 |
| Cardiomegaly | 0,650 | 0,64 | 0,71 | 0,13 | 0,97 | 103 | 672 | 1627 | 57 |

## Seuil « sensibilité ≥ 0,90 » (choisi sur la validation)

| Sortie | Seuil | Sensibilité | Spécificité | VPP | VPN | VP | FP | VN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anomalie | 0,272 | 0,98 | 0,05 | 0,64 | 0,57 | 1528 | 849 | 47 | 35 |
| Infiltration | 0,253 | 0,97 | 0,05 | 0,25 | 0,84 | 598 | 1750 | 93 | 18 |
| Effusion | 0,192 | 0,96 | 0,14 | 0,18 | 0,95 | 393 | 1768 | 282 | 16 |
| Atelectasis | 0,265 | 0,91 | 0,17 | 0,13 | 0,93 | 269 | 1787 | 376 | 27 |
| Cardiomegaly | 0,321 | 0,96 | 0,23 | 0,08 | 0,99 | 153 | 1770 | 529 | 7 |
