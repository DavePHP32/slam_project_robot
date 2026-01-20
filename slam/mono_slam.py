# slam/mono_slam.py
import cv2
import numpy as np
from collections import deque

from .calibration import make_K_from_params, make_K_from_fov
from .geometry import invert_pose, pose_compose, triangulate_points
from .features import FeatureExtractor, estimate_motion_from_matches
from .loop_closure import try_loop_closure
from .visualization import draw_map, draw_small_keypoints

class MonoOrbSlam:
    """
    ici c'est la pipeline 
    Pipeline :
    - lecture frame (option scale + skip)
    - ORB features + matching
    - Essential matrix + recoverPose => mouvement relatif
    - update pose world->cam
    - triangulation périodique => landmarks
    - loop closure : comparaison avec keyframes anciennes
    - affichage caméra + carte
    """
    def __init__(
        self,
        video_path,
        speed=2.5,
        skip=1,
        scale=0.6,
        max_features=1200,
        keyframe_every=25,
        triangulate_every=12,
        fov_deg=60.0,
        fx=None, fy=None, cx=None, cy=None,
        loop_match_threshold=200,
        min_kf_gap=80
    ):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la vidéo: {video_path}")

        self.speed = float(speed)
        self.skip = int(skip)
        self.scale = float(scale)

        self.max_features = int(max_features)
        self.keyframe_every = int(keyframe_every)
        self.triangulate_every = int(triangulate_every)

        self.loop_match_threshold = int(loop_match_threshold)
        self.min_kf_gap = int(min_kf_gap)

        self.fov_deg = float(fov_deg)
        self.user_fx = fx
        self.user_fy = fy
        self.user_cx = cx
        self.user_cy = cy

        # Modules spécialisés
        self.feat = FeatureExtractor(max_features=self.max_features)

        # State
        self.initialized = False
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None

        # Pose (world->cam)
        self.R_wc = np.eye(3, dtype=np.float64)
        self.t_wc = np.zeros((3, 1), dtype=np.float64)

        # Map / trajectory
        self.trajectory = []
        self.loop_markers = []
        self.map_points = deque(maxlen=40000)
        self.keyframes = []

        self.frame_idx = 0
        self.last_loop_text = ""
        self.K = None

    def _resize_if_needed(self, frame):
        if self.scale != 1.0:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return frame

    def _init_calibration(self, w, h):
        """
        Initialise K :
        - si fx/fy/cx/cy sont fournis : utilise ces valeurs
        - sinon : approx via FOV
        """
        if None not in (self.user_fx, self.user_fy, self.user_cx, self.user_cy):
            self.K = make_K_from_params(w, h, float(self.user_fx), float(self.user_fy),
                                        float(self.user_cx), float(self.user_cy))
        else:
            self.K = make_K_from_fov(w, h, self.fov_deg)

    def run(self):
        # 1) Lire une première frame pour configurer taille + calibration
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Vidéo vide ou illisible.")

        frame = self._resize_if_needed(frame)
        h, w = frame.shape[:2]
        self._init_calibration(w, h)

        # auto skip basé sur speed (même logique)
        auto_skip = max(0, int(self.speed) - 1)
        effective_skip = max(self.skip, auto_skip)

        # 2) init tracking sur la 1ère frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.feat.detect_and_describe(gray)

        self.prev_gray, self.prev_kp, self.prev_des = gray, kp, des
        self.initialized = True

        # premier keyframe
        self.keyframes.append({
            "idx": 0,
            "kp": kp,
            "des": des,
            "R_wc": self.R_wc.copy(),
            "t_wc": self.t_wc.copy(),
        })

        # stocker la position (cam->world)
        R_cw, t_cw = invert_pose(self.R_wc, self.t_wc)
        self.trajectory.append(t_cw.ravel())

        # 3) boucle principale
        while True:
            # Lire + skipper des frames
            ok = True
            for _ in range(effective_skip + 1):
                ok, frame = self.cap.read()
                if not ok:
                    break
            if not ok:
                break

            self.frame_idx += (effective_skip + 1)

            frame = self._resize_if_needed(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            kp, des = self.feat.detect_and_describe(gray)

            # Cas tracking faible
            if des is None or len(kp) < 80 or self.prev_des is None or len(self.prev_kp) < 80:
                self.last_loop_text = "Tracking faible: pas assez de features"
                self.prev_gray, self.prev_kp, self.prev_des = gray, kp, des

                vis = frame.copy()
                cv2.putText(vis, f"Frame: {self.frame_idx}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                cv2.putText(vis, f"Features ORB: {len(kp)}", (15, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(vis, self.last_loop_text, (15, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imshow("Camera", vis)
                cv2.imshow("Carte", draw_map(self.trajectory, self.loop_markers))
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
                continue

            # Estimation du mouvement (identique)
            motion = estimate_motion_from_matches(self.prev_kp, self.prev_des, kp, des, self.K, self.feat)
            if motion is None:
                self.last_loop_text = "Tracking faible: pas assez de correspondances (RANSAC)"
                self.prev_gray, self.prev_kp, self.prev_des = gray, kp, des

                vis = frame.copy()
                cv2.putText(vis, f"Frame: {self.frame_idx}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                cv2.putText(vis, f"Features ORB: {len(kp)}", (15, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(vis, self.last_loop_text, (15, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imshow("Camera", vis)
                cv2.imshow("Carte", draw_map(self.trajectory, self.loop_markers))
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
                continue

            R_rel, t_rel, pts1i, pts2i, good_cnt, inlier_cnt = motion

            # Update pose
            self.R_wc, self.t_wc = pose_compose(self.R_wc, self.t_wc, R_rel, t_rel)

            # Keyframes
            if (self.frame_idx % self.keyframe_every) == 0:
                self.keyframes.append({
                    "idx": self.frame_idx,
                    "kp": kp,
                    "des": des,
                    "R_wc": self.R_wc.copy(),
                    "t_wc": self.t_wc.copy(),
                })

            # Triangulation landmarks
            if (self.frame_idx % self.triangulate_every) == 0 and len(self.keyframes) >= 1 and len(pts1i) >= 80:
                kf = self.keyframes[-1]
                R1, t1 = kf["R_wc"], kf["t_wc"]
                R2, t2 = self.R_wc, self.t_wc

                p1 = pts1i.reshape(-1, 2)
                p2 = pts2i.reshape(-1, 2)
                pts3 = triangulate_points(self.K, R1, t1, R2, t2, p1, p2)

                finite = np.isfinite(pts3).all(axis=1)
                pts3 = pts3[finite]
                pts3 = pts3[np.abs(pts3[:, 2]) < 500]
                for p in pts3:
                    self.map_points.append(p)

            # Loop closure detection
            loop = try_loop_closure(
                frame_idx=self.frame_idx,
                keyframes=self.keyframes,
                kp=kp,
                des=des,
                K=self.K,
                feature_extractor=self.feat,
                loop_match_threshold=self.loop_match_threshold,
                min_kf_gap=self.min_kf_gap
            )

            if loop is not None:
                goodm, kf_i, inl = loop
                self.loop_markers.append(len(self.trajectory))
                self.last_loop_text = f"LOOP CLOSURE: keyframe #{kf_i} (good={goodm}, inliers={inl})"
            else:
                self.last_loop_text = ""

            # Trajectory (cam->world)
            R_cw, t_cw = invert_pose(self.R_wc, self.t_wc)
            self.trajectory.append(t_cw.ravel())

            # Visualisation caméra + features petites
            vis = draw_small_keypoints(frame, kp, max_draw=600, radius=1)

            # Métriques FR (identiques)
            cv2.putText(vis, f"Frame: {self.frame_idx}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            cv2.putText(vis, f"Features ORB: {len(kp)}", (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, f"Matches (bons): {good_cnt} | Inliers RANSAC: {inlier_cnt}", (15, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, f"Landmarks (stockes): {len(self.map_points)}", (15, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if self.last_loop_text:
                cv2.putText(vis, self.last_loop_text, (15, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            cv2.imshow("Camera", vis)
            cv2.imshow("Carte", draw_map(self.trajectory, self.loop_markers))

            # update prev
            self.prev_gray, self.prev_kp, self.prev_des = gray, kp, des

            if (cv2.waitKey(1) & 0xFF) == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()
