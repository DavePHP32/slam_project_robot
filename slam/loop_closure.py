# slam/loop_closure.py
import numpy as np
import cv2

def try_loop_closure(
    frame_idx,
    keyframes,
    kp, des,
    K,
    feature_extractor,
    loop_match_threshold=200,
    min_kf_gap=80
):
    """
    Détection simple de loop closure (retour dans une zone déjà visitée).

    Idée générale :
    1) Comparer la frame actuelle à d'anciennes keyframes (images mémorisées)
    2) Si on obtient BEAUCOUP de matches, on ne conclut pas tout de suite :
       on vérifie que ces matches respectent une contrainte géométrique réelle.
    3) On valide cette géométrie via Essential Matrix + RANSAC :
       - Essential Matrix (E) décrit la géométrie épipolaire entre 2 vues (caméra calibrée)
       - RANSAC filtre les faux matches (outliers) et garde les inliers (cohérents)
    4) Si le nombre d'inliers est suffisamment grand => loop closure détecté.

    Retour :
      - (good_count, keyframe_index, inliers) si loop closure détecté
      - None sinon
    """

    # Pas assez de keyframes pour comparer => impossible de détecter une boucle
    if len(keyframes) < 6:
        return None

    best = None  # stocke le meilleur candidat : (nb_matches_bons, index_keyframe, nb_inliers)

    # Parcours de toutes les keyframes enregistrées
    for i, kf in enumerate(keyframes):

        # 1) On ignore les keyframes trop récentes :
        #    sinon on "détecte" une boucle juste parce que deux frames consécutives se ressemblent.
        if (frame_idx - kf["idx"]) < min_kf_gap:
            continue

        # 2) Matching des descripteurs : frame actuelle vs keyframe i
        #    'good' contient les matches qui passent le ratio test (moins d'erreurs, mais pas zéro)
        good = feature_extractor.knn_match(des, kf["des"])

        # Si on n'a pas assez de matches, inutile de tester la géométrie
        if len(good) < loop_match_threshold:
            continue

        # 3) Convertir les matches en correspondances 2D (pixels) :
        #    pts1 = points de la frame actuelle
        #    pts2 = points de la keyframe candidate
        pts1 = np.float32([kp[m.queryIdx].pt for m in good])
        pts2 = np.float32([kf["kp"][m.trainIdx].pt for m in good])

        # 4) Validation géométrique avec RANSAC :
        #    - findEssentialMat estime la matrice essentielle E
        #    - RANSAC rejette les correspondances incohérentes (outliers)
        #    - mask indique quels points sont des inliers (1) vs outliers (0)
        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.RANSAC,
            prob=0.999,       # probabilité de succès (plus élevé = plus robuste mais peut être plus lent)
            threshold=1.0     # seuil d'erreur (en pixels) pour considérer un match comme inlier
        )

        # Si OpenCV n'arrive pas à estimer E, on abandonne ce candidat
        if E is None or mask is None:
            continue

        # 5) Nombre d'inliers : combien de matches respectent réellement la géométrie épipolaire
        inliers = int(mask.sum())

        # Filtre final : on exige un minimum d'inliers pour éviter les faux positifs
        if inliers < 90:
            continue

        # 6) Garder le "meilleur" candidat (celui avec le plus de bons matches)
        if best is None or len(good) > best[0]:
            best = (len(good), i, inliers)

    return best
