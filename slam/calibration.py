# slam/calibration.py
import numpy as np
import math

def make_K_from_params(w, h, fx, fy, cx, cy):
    """
    Construit la matrice intrinsèque K à partir des paramètres caméra.

    K = [[fx,  0, cx],
         [ 0, fy, cy],
         [ 0,  0,  1]]
    """
    K = np.array([[fx, 0,  cx],
                  [0,  fy, cy],
                  [0,  0,  1]], dtype=np.float64)
    return K

def make_K_from_fov(w, h, fov_deg=60.0):
    """
    Calibration "approximative" à partir d'un FOV horizontal (en degrés).
    Utile quand on ne connaît pas fx, fy, cx, cy.

    fx = (w/2) / tan(FOV/2)
    fy = fx (hypothèse pixels carrés)
    cx = w/2, cy = h/2
    """
    fov = math.radians(float(fov_deg))
    fx = (w / 2.0) / math.tan(fov / 2.0)
    fy = fx
    cx, cy = w / 2.0, h / 2.0
    return make_K_from_params(w, h, fx, fy, cx, cy)
