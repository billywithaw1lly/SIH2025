#!/usr/bin/env python3
import sys
import argparse
import time
import csv

def check_dependencies():
    missing_deps = []
    try:
        import cv2
    except ImportError:
        missing_deps.append("opencv-python")
    try:
        from ultralytics import YOLO
    except ImportError:
        missing_deps.append("ultralytics")
    if missing_deps:
        print("\nMissing dependencies:")
        for dep in missing_deps:
            print(f"   - {dep}")
        print("\nInstall them with:")
        print("pip install " + " ".join(missing_deps))
        return False
    return True

# Define categories mapping
CATEGORY_MAP = {
    "weapon": ["gun", "knife", "pistol", "rifle", "revolver", "shotgun"],
    "person": ["person"],
    "vehicle": ["car", "truck", "bicycle", "motorbike", "bus"],
}

def categorize_object(name):
    name = name.lower()
    for category, keywords in CATEGORY_MAP.items():
        if name in keywords:
            return category
    return "other"

def annotate_frame(frame, boxes, names, conf_thresh=0.3):
    import cv2
    detected_names = []
    detected_categories = []

    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        if conf < conf_thresh:
            continue
        label = names.get(cls_id, str(cls_id))
        category = categorize_object(label)
        detected_names.append(label)
        detected_categories.append(category)

        xyxy = box.xyxy.tolist() if hasattr(box, "xyxy") else None
        if xyxy:
            x1, y1, x2, y2 = map(int, xyxy[0] if isinstance(xyxy[0], (list, tuple)) else xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            text = f"{label} ({category}) {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), (0, 0, 255), -1)
            cv2.putText(frame, text, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Deduplicate while preserving order
    unique_categories = list(dict.fromkeys(detected_categories))
    # Count objects per category
    category_counts = {cat: detected_categories.count(cat) for cat in unique_categories}

    return frame, category_counts

def process_video(video_path, model_name="gun_detection.pt", conf_thresh=0.3,
                  save_output=None, log_file=None, max_frames=None):
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as e:
        print(f"Import error: {e}")
        return False

    print(f"Loading YOLOv8 model: {model_name}")
    try:
        model = YOLO(model_name)
        names = getattr(model, "names", {})
        print("Model loaded. Classes:", len(names))
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    print(f"✓ Video loaded: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")

    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
        if writer.isOpened():
            print(f"Saving annotated video to {save_output}")
        else:
            print("Warning: Could not open VideoWriter; annotated video will not be saved.")
            writer = None

    log = None
    if log_file:
        log = open(log_file, "w", newline="")
        writer_csv = csv.writer(log)
        writer_csv.writerow(["timestamp_sec", "frame_number", "category_counts"])
        print(f"Logging detections to {log_file}")

    frame_count = 0
    detections_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if max_frames and frame_count > max_frames:
                break

            results = model(frame, verbose=False)

            category_counts_frame = {}
            for r in results:
                boxes = getattr(r, "boxes", None)
                if boxes is not None:
                    frame, category_counts = annotate_frame(frame, boxes, names, conf_thresh)
                    # merge counts
                    for k, v in category_counts.items():
                        category_counts_frame[k] = category_counts_frame.get(k, 0) + v

            if category_counts_frame:
                detections_count += 1
                timestamp = (frame_count - 1) / fps
                cat_summary = ", ".join([f"{cat}:{cnt}" for cat, cnt in category_counts_frame.items()])
                print(f"[{timestamp:.2f}s] Frame {frame_count} -> {cat_summary}")
                if log:
                    writer_csv.writerow([f"{timestamp:.2f}", frame_count, cat_summary])

            if writer:
                writer.write(frame)

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    finally:
        cap.release()
        if writer:
            writer.release()
        if log:
            log.close()

    print("-" * 60)
    print("Processing completed")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Frames with detections: {detections_count}")
    if frame_count > 0:
        print(f"  Detection rate: {(detections_count/frame_count)*100:.1f}%")
    return True

def main():
    parser = argparse.ArgumentParser(
        description="Detect objects in a video using YOLOv8 and classify them into categories",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("video_path", help="Path to video file (.mp4, .avi, etc.)")
    parser.add_argument("--model", default="gun_detection.pt", help="YOLOv8 model file")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--save-output", default=None, help="Save annotated video here (e.g., out.mp4)")
    parser.add_argument("--log", default=None, help="Log detections to CSV (e.g., detections.csv)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (for testing)")

    args = parser.parse_args()

    print("Video Object Detection & Categorization with YOLOv8")
    print("="*60)

    if not check_dependencies():
        sys.exit(1)

    success = process_video(
        args.video_path,
        model_name=args.model,
        conf_thresh=args.conf,
        save_output=args.save_output,
        log_file=args.log,
        max_frames=args.max_frames
    )

    if success:
        print("\nVideo processing completed successfully!")
    else:
        print("\nVideo processing failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()
