# slam/visualization.py
import numpy as np
import cv2

def draw_map(trajectory, loop_markers, w=700, h=520):
    """
    Dessine une "carte" 2D de la trajectoire sur le plan X-Z.
    - Vert : position actuelle
    - Rouge : points où loop closure détecté
    """
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if len(trajectory) < 2:
        return canvas

    traj = np.array(trajectory)
    xs = traj[:, 0]
    zs = traj[:, 2]

    minx, maxx = xs.min(), xs.max()
    minz, maxz = zs.min(), zs.max()
    spanx = max(maxx - minx, 1e-6)
    spanz = max(maxz - minz, 1e-6)

    margin = 25
    sx = (w - 2 * margin) / spanx
    sz = (h - 2 * margin) / spanz
    s = min(sx, sz)

    def to_px(x, z):
        px = int(margin + (x - minx) * s)
        pz = int(margin + (z - minz) * s)
        return px, h - pz

    pts = [to_px(x, z) for x, z in zip(xs, zs)]
    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i - 1], pts[i], (255, 255, 255), 2)

    for idx in loop_markers:
        if 0 <= idx < len(pts):
            cv2.circle(canvas, pts[idx], 6, (0, 0, 255), -1)

    cv2.circle(canvas, pts[-1], 6, (0, 255, 0), -1)
    cv2.putText(canvas, "Carte/Trajectoire (X-Z) | rouge=loop closure",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return canvas

def draw_small_keypoints(frame, kp, max_draw=600, radius=1):
    """
    Dessine des features comme de petits points (au lieu de gros cercles ORB).
    """
    vis = frame.copy()
    for k in kp[:max_draw]:
        x, y = int(k.pt[0]), int(k.pt[1])
        cv2.circle(vis, (x, y), radius, (0, 255, 0), -1)
    return vis
