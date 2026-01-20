# slam/features.py
import cv2
import numpy as np

class FeatureExtractor:
    """
    Classe dédiée à la perception visuelle :
    - extraction des features (ORB)
    - matching des descripteurs (BFMatcher)

    Objectif :
    Séparer clairement la perception (features) du reste du SLAM
    pour améliorer la lisibilité et la maintenabilité du code.
    """

    def __init__(self, max_features=1200):
        """
        Initialisation de l'extracteur ORB et du matcher.

        Paramètre :
        - max_features : nombre maximum de points ORB à détecter par image

        ORB est choisi car :
        - rapide (temps réel CPU)
        - robuste aux rotations
        - descripteurs binaires (matching efficace avec Hamming)
        """
        self.orb = cv2.ORB_create(
            nfeatures=int(max_features),  # limite le nombre de landmarks détectés
            scaleFactor=1.2,              # pyramide d'échelles (robustesse multi-échelle)
            nlevels=8,                    # nombre de niveaux dans la pyramide
            edgeThreshold=15,             # évite les points trop proches du bord
            fastThreshold=10              # seuil FAST (plus bas = plus de points)
        )

        # Matcher binaire adapté aux descripteurs ORB
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def detect_and_describe(self, gray):
        """
        Détection des points d'intérêt (keypoints) et calcul des descripteurs ORB.

        Entrée :
        - gray : image en niveaux de gris

        Sortie :
        - kp  : liste de keypoints 2D
        - des : descripteurs binaires associés
        """
        kp, des = self.orb.detectAndCompute(gray, None)

        # Cas pathologique : aucune feature détectée
        if des is None or kp is None:
            return [], None

        return kp, des

    def knn_match(self, des1, des2, ratio=0.75):
        """
        Matching des descripteurs par KNN (k=2) + test du ratio de Lowe.

        Principe du ratio test :
        - pour chaque descripteur, on cherche les 2 plus proches voisins
        - si le meilleur match est beaucoup plus proche que le second,
          alors la correspondance est jugée fiable

        Cela élimine une grande partie des faux matches
        AVANT toute validation géométrique.
        """
        if des1 is None or des2 is None:
            return []

        # KNN matching (k=2)
        matches = self.bf.knnMatch(des1, des2, k=2)

        good = []
        for m, n in matches:
            # Lowe ratio test
            if m.distance < ratio * n.distance:
                good.append(m)

        return good


def estimate_motion_from_matches(kp1, des1, kp2, des2, K, feature_extractor: FeatureExtractor):
    """
    Estimation du mouvement relatif entre deux images successives.

    Pipeline :
    1) Matching des descripteurs ORB
    2) Estimation robuste de la matrice essentielle E avec RANSAC
    3) Extraction de la rotation R et de la translation t (recoverPose)

    Retour :
    - R_rel        : rotation relative entre les deux frames
    - t_rel        : translation relative (échelle inconnue, cas monoculaire)
    - pts1_inliers : points 2D inliers dans la frame précédente
    - pts2_inliers : points 2D inliers dans la frame courante
    - good_cnt     : nombre total de bons matches
    - inlier_cnt   : nombre de matches cohérents géométriquement
    """

    # 1) Matching ORB avec ratio test
    good = feature_extractor.knn_match(des1, des2)

    # Pas assez de correspondances → estimation non fiable
    if len(good) < 80:
        return None

    # 2) Conversion des matches en coordonnées 2D (pixels)
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    # 3) Estimation de la matrice essentielle E avec RANSAC
    #    RANSAC rejette automatiquement les faux matches (outliers)
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,     # probabilité élevée → solution robuste
        threshold=1.0   # tolérance d'erreur en pixels
    )

    # Si la géométrie ne peut pas être estimée, on abandonne
    if E is None or mask is None:
        return None

    # 4) Sélection des inliers (matches géométriquement cohérents)
    inliers = mask.ravel().astype(bool)
    pts1i, pts2i = pts1[inliers], pts2[inliers]

    # Trop peu d'inliers → mouvement non fiable
    if len(pts1i) < 70:
        return None

    # 5) Récupération de la rotation et translation relatives
    #    recoverPose utilise uniquement les inliers
    _, R_rel, t_rel, _ = cv2.recoverPose(E, pts1i, pts2i, K)

    return (
        R_rel,
        t_rel,
        pts1i,
        pts2i,
        len(good),
        int(inliers.sum())
    )
