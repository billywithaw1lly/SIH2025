#!/usr/bin/env python3
import sys
import argparse

def check_dependencies():
    missing_deps = []
    
    try:
        import cv2
        print("OpenCV is available")
    except ImportError:
        missing_deps.append("opencv-python")
    
    try:
        from ultralytics import YOLO
        print("Ultralytics YOLO is available")
    except ImportError:
        missing_deps.append("ultralytics")
    
    if missing_deps:
        print("\nMissing dependencies:")
        for dep in missing_deps:
            print(f"   - {dep}")
        print("\nPlease install missing dependencies:")
        print("pip install " + " ".join(missing_deps))
        return False
    
    return True

def process_video(video_path, model_name="yolov8n.pt"):
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as e:
        print(f"Import error: {e}")
        return False
    
    print(f"Loading YOLOv8 model: {model_name}")
    try:
        model = YOLO(model_name)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    print(f"Opening video file: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        print("Please check:")
        print("  - File exists and path is correct")
        print("  - File format is supported (.mp4, .avi, .mov, etc.)")
        cap.release()
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"✓ Video loaded successfully")
    print(f"  - FPS: {fps:.2f}")
    print(f"  - Total frames: {total_frames}")
    print(f"  - Duration: {duration:.2f} seconds")
    print()
    print("Processing frames (showing only frames with detections):")
    print("-" * 60)
    
    frame_count = 0
    detections_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_count / fps if fps > 0 else frame_count

            results = model(frame, verbose=False)

            detected_objects = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        class_id = int(box.cls.item())
                        confidence = float(box.conf.item())

                        if confidence >= 0.3 and class_id in model.names:
                            class_name = model.names[class_id]
                            detected_objects.append(class_name)

            if detected_objects:
                detections_count += 1
                unique_objects = []
                for obj in detected_objects:
                    if obj not in unique_objects:
                        unique_objects.append(obj)
                
                objects_str = ", ".join(unique_objects)
                print(f"[{timestamp:.2f}s] -> detected: {objects_str}")
            
            frame_count += 1
            if frame_count % 100 == 0:
                if total_frames > 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
                else:
                    print(f"  Progress: {frame_count} frames processed")
    
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    except Exception as e:
        print(f"\nError during processing: {e}")
        return False
    finally:
        cap.release()
    
    print("-" * 60)
    print(f" Processing completed")
    print(f"  - Total frames processed: {frame_count}")
    print(f"  - Frames with detections: {detections_count}")
    if frame_count > 0:
        print(f"  - Detection rate: {(detections_count/frame_count)*100:.1f}%")
    else:
        print(f"  - Detection rate: N/A (no frames processed)")
    
    return True

def main():
    
    parser = argparse.ArgumentParser(
        description="Process video files with YOLOv8 object detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python video_object_detection.py video.mp4
    python video_object_detection.py /path/to/video.mp4
        """
    )
    
    parser.add_argument( 
        help="Path to the video file (.mp4, .avi, .mov, etc.)"
    )
    
    parser.add_argument(
        "--model", 
        default="yolov8n.pt", 
        help="YOLOv8 model to use (default: yolov8n.pt)"
    )
    
    # Parse arguments
    if len(sys.argv) == 1:
        parser.print_help()
        return
    
    args = parser.parse_args()
    
    print("Video Object Detection with YOLOv8")
    print("=" * 50)
    
    # Check dependencies first
    if not check_dependencies():
        print("\nCannot proceed without required dependencies.")
        return
    
    # Process the video
    success = process_video(args.video_path, args.model)
    
    if success:
        print("\nVideo processing completed successfully!")
    else:
        print("\nVideo processing failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()