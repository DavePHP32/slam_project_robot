# Visual SLAM monoculaire avec ORB (Python)

## 1. Présentation du projet

Ce projet propose une implémentation pédagogique et fonctionnelle d’un système de **Visual SLAM monoculaire (vSLAM)** en Python, basé sur une caméra RGB classique.
Le système permet à un robot virtuel de naviguer dans un environnement inconnu, d’estimer sa trajectoire et de construire une carte à partir d’informations visuelles uniquement.

L’objectif principal est de comprendre les mécanismes fondamentaux du SLAM visuel :

* perception robotique par caméra,
* extraction et suivi de landmarks visuels,
* estimation de mouvement par odométrie visuelle,
* détection de boucle (loop closure),
* gestion de la dérive de trajectoire.

Cette implémentation est volontairement modulaire, lisible et documentée afin de faciliter l’analyse, l’explication orale et l’évaluation académique.


## 2. Fonctionnalités principales

* Visual SLAM monoculaire (caméra unique)
* Extraction de landmarks visuels par ORB
* Matching de features avec filtrage par ratio test
* Estimation robuste du mouvement caméra (Essential Matrix + RANSAC)
* Triangulation de landmarks 3D
* Détection de loop closure par validation géométrique
* Visualisation de la trajectoire estimée
* Pipeline modulaire et refactorisé pour une lecture claire

---

## 3. Structure du projet

```
slamProject/
│
├── slam_orb_mono_refactored.py   # Point d’entrée du programme
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Fichiers ignorés par Git
│
├── slam/
│   ├── __init__.py
│   ├── calibration.py           # Modèle caméra et calibration
│   ├── geometry.py              # Géométrie 3D et poses
│   ├── features.py              # Extraction et matching ORB
│   ├── loop_closure.py          # Détection de boucle
│   ├── visualization.py         # Visualisation caméra et carte
│   └── mono_slam.py              # Pipeline principal SLAM
│
└── data/                         # Vidéos (non versionnées)
```

---

## 4. Prérequis

* Python 3.8 ou supérieur
* Environnement virtuel recommandé
* Caméra ou fichier vidéo

---

## 5. Installation

### 5.1 Création de l’environnement virtuel

```bash
python -m venv vslam_env
```

Activation (Git Bash sous Windows) :

```bash
source vslam_env/Scripts/activate
```

### 5.2 Installation des dépendances

```bash
pip install -r requirements.txt
```

---

## 6. Exécution du programme

Placez une vidéo (`video.mp4`) à la racine du projet ou dans le dossier `data/`.

Commande de base :


```bash
 python slam_orb_mono.py --video data/tum_freiburg3_long_office_rgb.avi --fov 70 --scale 0.8 --skip 2
 ```

---

## 7. Paramètres importants

| Paramètre        | Description                                         |
| ---------------- | --------------------------------------------------- |
| `--video`        | Chemin vers la vidéo                                |
| `--scale`        | Redimensionnement des frames (0.5 à 0.8 recommandé) |
| `--skip`         | Nombre de frames ignorées entre deux traitements    |
| `--speed`        | Ajuste automatiquement la vitesse de lecture        |
| `--max_features` | Nombre maximum de features ORB                      |
| `--fov`          | Champ de vision horizontal de la caméra             |
| `--fx fy cx cy`  | Paramètres intrinsèques caméra (optionnels)         |

---

## 8. Description du pipeline SLAM

### 8.1 Perception visuelle

Les images sont traitées en niveaux de gris et les landmarks sont extraits à l’aide de l’algorithme ORB, choisi pour sa rapidité et sa robustesse aux rotations.

### 8.2 Matching et filtrage

Les descripteurs sont appariés à l’aide d’un matching KNN avec test du ratio de Lowe afin de réduire les correspondances ambiguës.

### 8.3 Estimation du mouvement

La matrice essentielle est estimée à l’aide de RANSAC afin de rejeter les correspondances erronées.
La rotation et la translation relatives sont ensuite extraites avec `recoverPose`.

### 8.4 Triangulation des landmarks

Les landmarks observés depuis plusieurs poses sont triangulés afin de reconstruire une carte 3D partielle de l’environnement.

### 8.5 Loop closure

Le système compare la frame courante à des keyframes anciennes.
Un loop closure est validé uniquement si un grand nombre de correspondances respectent la géométrie épipolaire, garantissant un retour réel dans une zone déjà visitée.

---

## 9. Limites connues

* L’échelle métrique est inconnue (cas monoculaire)
* Pas d’optimisation globale de graphe de poses
* Sensible aux scènes pauvres en texture
* Pas d’intégration d’IMU ou de capteurs supplémentaires

---

## 10. Perspectives d’amélioration

* Intégration d’un pose graph avec optimisation globale
* Ajout d’une IMU (Visual-Inertial SLAM)
* Passage à une caméra stéréo ou RGB-D
* Détection sémantique des landmarks
* Export de la carte et de la trajectoire

---

## 11. Contexte académique

Ce projet a été développé dans un cadre pédagogique afin d’illustrer concrètement les concepts de perception robotique et de Visual SLAM.
L’accent a été mis sur la clarté du code, la compréhension des algorithmes et la reproductibilité des résultats.

---

## 12. Licence

Projet fourni à des fins pédagogiques et académiques.

---
