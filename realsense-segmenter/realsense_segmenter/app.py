from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

WINDOW_NAME = "RealSense Segmenter"


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray
    distance_m: float | None


@dataclass(frozen=True)
class CameraPipeline:
    pipeline: rs.pipeline
    align: rs.align | None
    depth_scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run object segmentation/classification on an Intel RealSense RGB-D stream."
    )
    parser.add_argument(
        "--model",
        default="yolov8n-seg.pt",
        help="Ultralytics segmentation model path/name. Defaults to yolov8n-seg.pt.",
    )
    parser.add_argument("--width", type=int, default=640, help="Color/depth stream width.")
    parser.add_argument("--height", type=int, default=480, help="Color/depth stream height.")
    parser.add_argument("--fps", type=int, default=30, help="Camera frames per second.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Detection confidence threshold.",
    )
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device for Ultralytics, for example cpu, 0, or cuda:0.",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help="Optional COCO class IDs to keep, for example --classes 0 39 56.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory for screenshots. Press s while running to save one.",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Disable depth distance annotation while keeping RGB segmentation.",
    )
    parser.add_argument(
        "--frame-timeout-ms",
        type=int,
        default=5000,
        help="Milliseconds to wait for each camera frame before treating it as a timeout.",
    )
    parser.add_argument(
        "--max-frame-timeouts",
        type=int,
        default=3,
        help="Consecutive frame timeouts before exiting with an error.",
    )
    return parser.parse_args()


def start_pipeline(width: int, height: int, fps: int, enable_depth: bool) -> CameraPipeline:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    if enable_depth:
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

    profile = pipeline.start(config)
    depth_scale = 0.001
    if enable_depth:
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

    return CameraPipeline(
        pipeline=pipeline,
        align=rs.align(rs.stream.color) if enable_depth else None,
        depth_scale=depth_scale,
    )


def wait_for_camera_frames(
    camera: CameraPipeline,
    timeout_ms: int,
) -> tuple[rs.video_frame | None, rs.depth_frame | None]:
    frames = camera.pipeline.wait_for_frames(timeout_ms)
    if camera.align is not None:
        frames = camera.align.process(frames)

    return frames.get_color_frame(), frames.get_depth_frame()


def collect_detections(
    color_image: np.ndarray,
    depth_image: np.ndarray | None,
    depth_scale: float,
    model: YOLO,
    confidence: float,
    iou: float,
    device: str | None,
    classes: list[int] | None,
) -> list[Detection]:
    result = model.predict(
        color_image,
        conf=confidence,
        iou=iou,
        device=device,
        classes=classes,
        verbose=False,
    )[0]

    if result.boxes is None or result.masks is None:
        return []

    masks = result.masks.data.cpu().numpy()
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    detections: list[Detection] = []
    frame_h, frame_w = color_image.shape[:2]
    for mask, box, score, class_id in zip(masks, boxes, confidences, class_ids, strict=True):
        binary_mask = cv2.resize(mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST) > 0.5
        distance_m = estimate_distance(depth_image, binary_mask, depth_scale)
        frame_bounds = [frame_w - 1, frame_h - 1, frame_w - 1, frame_h - 1]
        x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], frame_bounds)
        detections.append(
            Detection(
                class_name=model.names[int(class_id)],
                confidence=float(score),
                bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
                mask=binary_mask,
                distance_m=distance_m,
            )
        )

    return detections


def estimate_distance(
    depth_image: np.ndarray | None,
    mask: np.ndarray,
    depth_scale: float,
) -> float | None:
    if depth_image is None:
        return None

    depth_values = depth_image[mask]
    valid_depth = depth_values[depth_values > 0]
    if valid_depth.size == 0:
        return None

    # Median is more stable than center-point depth on partial masks and shiny objects.
    return float(np.median(valid_depth) * depth_scale)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    overlay = frame.copy()
    rng = np.random.default_rng(7)
    class_colors: dict[str, tuple[int, int, int]] = {}

    for detection in detections:
        color = class_colors.setdefault(
            detection.class_name,
            tuple(int(channel) for channel in rng.integers(40, 230, size=3)),
        )
        overlay[detection.mask] = (
            0.55 * overlay[detection.mask] + 0.45 * np.array(color, dtype=np.uint8)
        ).astype(np.uint8)
        x1, y1, x2, y2 = detection.bbox_xyxy
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.distance_m is not None:
            label += f" {detection.distance_m:.2f}m"
        draw_label(overlay, label, x1, y1, color)

    return overlay


def draw_label(
    frame: np.ndarray,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    top = max(0, y - text_h - baseline - 6)
    cv2.rectangle(frame, (x, top), (x + text_w + 8, top + text_h + baseline + 6), color, -1)
    cv2.putText(
        frame,
        label,
        (x + 4, top + text_h + 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def save_snapshot(save_dir: Path, frame: np.ndarray) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = time.strftime("segmenter-%Y%m%d-%H%M%S.jpg")
    path = save_dir / filename
    cv2.imwrite(str(path), frame)
    return path


def main() -> int:
    args = parse_args()
    model = YOLO(args.model)
    enable_depth = not args.no_depth
    camera = start_pipeline(args.width, args.height, args.fps, enable_depth=enable_depth)

    last_snapshot: Path | None = None
    consecutive_timeouts = 0
    print("Press q or Esc to quit. Press s to save a screenshot when --save-dir is set.")

    try:
        while True:
            try:
                color_frame, depth_frame = wait_for_camera_frames(camera, args.frame_timeout_ms)
            except RuntimeError:
                consecutive_timeouts += 1
                if consecutive_timeouts >= args.max_frame_timeouts:
                    print(
                        f"RealSense frame timeout after {consecutive_timeouts} consecutive "
                        f"attempts of {args.frame_timeout_ms} ms. Check the USB connection, "
                        "close other RealSense clients, or retry with --no-depth.",
                        file=sys.stderr,
                    )
                    return 1
                print(
                    f"Timed out waiting for RealSense frame "
                    f"({consecutive_timeouts}/{args.max_frame_timeouts}); retrying..."
                )
                continue

            consecutive_timeouts = 0
            if not color_frame or (enable_depth and not depth_frame):
                continue

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = None if depth_frame is None else np.asanyarray(depth_frame.get_data())
            detections = collect_detections(
                color_image=color_image,
                depth_image=depth_image,
                depth_scale=camera.depth_scale,
                model=model,
                confidence=args.confidence,
                iou=args.iou,
                device=args.device,
                classes=args.classes,
            )
            display = draw_detections(color_image, detections)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and args.save_dir is not None:
                last_snapshot = save_snapshot(args.save_dir, display)
                print(f"Saved {last_snapshot}")
    finally:
        camera.pipeline.stop()
        cv2.destroyAllWindows()
        if last_snapshot is not None:
            print(f"Last snapshot: {last_snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
