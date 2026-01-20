# slam/geometry.py
import numpy as np
import cv2

def invert_pose(R, t):
    """
    Inverse d'une pose (world->cam) pour obtenir (cam->world).
    Si X_cam = R * X_world + t
    alors X_world = R^T * X_cam - R^T * t

    Retour : (R_inv, t_inv) = (R^T, -R^T t)
    """
    Ri = R.T
    ti = -Ri @ t
    return Ri, ti

def pose_compose(R_wc, t_wc, R_rel, t_rel):
    """
    Composition de poses sans changer la logique originale.

    Ici on fait :
      new_pose = [R_rel|t_rel] * old_pose
    où old_pose est (world->cam) et R_rel,t_rel viennent de recoverPose (entre frames).

    """
    R_new = R_rel @ R_wc
    t_new = R_rel @ t_wc + t_rel
    return R_new, t_new

def triangulate_points(K, R1, t1, R2, t2, pts1, pts2):
    """
    Triangulation de points 3D à partir de deux vues.

    - K : matrice intrinsèque
    - (R1,t1), (R2,t2) : poses world->cam
    - pts1, pts2 : points 2D correspondants Nx2

    Retour : points 3D (Nx3)
    """
    P1 = K @ np.hstack([R1, t1])
    P2 = K @ np.hstack([R2, t2])

    pts4 = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)  # 4xN
    pts3 = (pts4[:3] / (pts4[3] + 1e-12)).T               # Nx3
    return pts3
