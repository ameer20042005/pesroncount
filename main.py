import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# INTERNAL CONFIG (edit here)
# =========================
MODEL_PATH = "yolov8s.pt"
REF_VIDEO_PATH = "input.mp4"
OUTPUT_PATH = "output.mp4"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CONF_THRESHOLD = 0.25
PERSON_CLASS_ID = 0
TRACKER_CFG = "bytetrack.yaml"
SHOW_WINDOW = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Person counting on reference video using YOLO tracking + ROI + line crossing."
    )
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Model weights path.")
    parser.add_argument("--ref-video", type=str, default=REF_VIDEO_PATH, help="Reference video path.")
    parser.add_argument("--output", type=str, default=OUTPUT_PATH, help="Output video path.")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH, help="Processing width.")
    parser.add_argument("--height", type=int, default=FRAME_HEIGHT, help="Processing height.")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="Confidence threshold.")
    parser.add_argument(
        "--person-class-id",
        type=int,
        default=PERSON_CLASS_ID,
        help="Person class ID in your model (default: 0 for COCO-based models).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=TRACKER_CFG,
        help="Tracker config for model.track (e.g. bytetrack.yaml, botsort.yaml).",
    )
    parser.set_defaults(show=SHOW_WINDOW)
    parser.add_argument("--show", dest="show", action="store_true", help="Display live window while processing.")
    parser.add_argument("--no-show", dest="show", action="store_false", help="Disable live display window.")
    return parser.parse_args()


def is_center_crossing_line(prev_center, curr_center, line_p1, line_p2) -> bool:
    x1, y1 = line_p1
    x2, y2 = line_p2
    px, py = prev_center
    cx, cy = curr_center
    prev_side = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    curr_side = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)
    return prev_side * curr_side < 0


def draw_roi(frame, points, color):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [np.array(points, np.int32)], color)
    return cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)


def draw_line(frame, line_points):
    cv2.line(frame, line_points[0], line_points[1], (0, 0, 255), 4)
    return frame


def run_tracking_compat(model: YOLO, frame, conf: float, person_class_id: int, tracker: str):
    """
    Compatibility wrapper for different ultralytics versions/models.
    Falls back progressively if an argument is unsupported by the installed version.
    """
    attempts = [
        {"persist": True, "verbose": False, "conf": conf, "classes": [person_class_id], "tracker": tracker},
        {"persist": True, "verbose": False, "conf": conf, "classes": [person_class_id]},
        {"persist": True, "verbose": False, "classes": [person_class_id], "tracker": tracker},
        {"persist": True, "verbose": False, "classes": [person_class_id]},
        {"persist": True, "verbose": False},
    ]

    last_error = None
    for kwargs in attempts:
        try:
            return model.track(frame, **kwargs)[0]
        except TypeError as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Failed to run model.track with this ultralytics version: {last_error}")


def main() -> None:
    args = parse_args()

    model = YOLO(args.model)
    # If you use a custom model where "person" is not class 0, set --person-class-id accordingly.
    cap = cv2.VideoCapture(args.ref_video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.ref_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (args.width, args.height),
    )

    # Same counting setup idea as a/main.py
    down_roi_points = [(1082, 0), (1280, 0), (1280, 133), (410, 720), (0, 720)]
    up_roi_points = [(1280, 133), (410, 720), (1280, 720)]
    down_line_points = [(523, 370), (650, 556)]
    up_line_points = [(1032, 300), (1173, 553)]

    center_history = defaultdict(lambda: deque(maxlen=10))
    previous_centers = {}
    counted_down_ids = set()
    counted_up_ids = set()
    down_count = 0
    up_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (args.width, args.height))
        frame = draw_roi(frame, down_roi_points, (255, 0, 0))
        frame = draw_roi(frame, up_roi_points, (0, 255, 0))
        frame = draw_line(frame, down_line_points)
        frame = draw_line(frame, up_line_points)

        results = run_tracking_compat(
            model=model,
            frame=frame,
            conf=args.conf,
            person_class_id=args.person_class_id,
            tracker=args.tracker,
        )

        for box in results.boxes:
            if box.id is None:
                continue

            track_id = int(box.id.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            raw_center = ((x1 + x2) // 2, (y1 + y2) // 2)

            center_history[track_id].append(raw_center)
            xs = [c[0] for c in center_history[track_id]]
            ys = [c[1] for c in center_history[track_id]]
            smooth_center = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))

            in_down_roi = cv2.pointPolygonTest(np.array(down_roi_points, np.int32), smooth_center, False) >= 0
            in_up_roi = cv2.pointPolygonTest(np.array(up_roi_points, np.int32), smooth_center, False) >= 0

            if in_down_roi and track_id not in counted_down_ids and track_id in previous_centers:
                if is_center_crossing_line(previous_centers[track_id], smooth_center, down_line_points[0], down_line_points[1]):
                    down_count += 1
                    counted_down_ids.add(track_id)

            if in_up_roi and track_id not in counted_up_ids and track_id in previous_centers:
                if is_center_crossing_line(previous_centers[track_id], smooth_center, up_line_points[0], up_line_points[1]):
                    up_count += 1
                    counted_up_ids.add(track_id)

            previous_centers[track_id] = smooth_center

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.circle(frame, smooth_center, 5, (0, 255, 0), -1)
            cv2.putText(
                frame,
                f"ID:{track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

        cv2.rectangle(frame, (5, 5), (240, 55), (0, 255, 255), -1)
        cv2.putText(frame, f"in : {down_count}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        cv2.rectangle(frame, (5, 60), (240, 110), (0, 255, 255), -1)
        cv2.putText(frame, f"out : {up_count}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)

        writer.write(frame)
        if args.show:
            cv2.imshow("Object Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Output saved to: {output_path}")
    print(f"[COUNT] OUT={down_count} | IN={up_count}")


if __name__ == "__main__":
    main()
