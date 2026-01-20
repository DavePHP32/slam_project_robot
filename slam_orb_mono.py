import argparse
from slam.mono_slam import MonoOrbSlam

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="video.mp4")

    # SPEED
    p.add_argument("--speed", type=float, default=2.5, help="vitesse logique (augmente le skip auto)")
    p.add_argument("--skip", type=int, default=1, help="saute N frames entre chaque traitement")
    p.add_argument("--scale", type=float, default=0.6, help="resize (0.5-0.8 conseillé)")

    # ORB / KEYFRAMES
    p.add_argument("--max_features", type=int, default=1200)
    p.add_argument("--keyframe_every", type=int, default=25)
    p.add_argument("--triangulate_every", type=int, default=12)

    # CALIBRATION
    p.add_argument("--fov", type=float, default=60.0)
    p.add_argument("--fx", type=float, default=None)
    p.add_argument("--fy", type=float, default=None)
    p.add_argument("--cx", type=float, default=None)
    p.add_argument("--cy", type=float, default=None)

    # LOOP CLOSURE
    p.add_argument("--loop_thresh", type=int, default=200)
    p.add_argument("--min_kf_gap", type=int, default=80)

    args = p.parse_args()

    slam = MonoOrbSlam(
        video_path=args.video,
        speed=args.speed,
        skip=args.skip,
        scale=args.scale,
        max_features=args.max_features,
        keyframe_every=args.keyframe_every,
        triangulate_every=args.triangulate_every,
        fov_deg=args.fov,
        fx=args.fx, fy=args.fy, cx=args.cx, cy=args.cy,
        loop_match_threshold=args.loop_thresh,
        min_kf_gap=args.min_kf_gap
    )
    slam.run()

if __name__ == "__main__":
    main()
