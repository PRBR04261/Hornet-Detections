from datetime import datetime
from pathlib import Path

from src.core.config_loader import load_config


def list_detection_images(config_path: str | None = None):
    """List all detection images in the system using configuration settings."""
    print("Detection Images Overview")
    print("=" * 50)

    # Load configuration
    config = load_config(config_path=config_path) if config_path else load_config()

    # 1. Check Main Images Folder
    main_images_dir = Path(config.get("images_folder", "/home/vcv/vespcv/data/images"))
    if main_images_dir.exists():
        print(f"\nMain Images Folder: {main_images_dir}")
        print("-" * 30)

        # Retrieve labels from labels.txt or fallback
        model_path = Path(config.get("model_path", "models/yolo11n"))
        labels_file = model_path / "labels.txt"
        classes = []

        if labels_file.exists():
            classes = [
                line.strip()
                for line in labels_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif "class_names" in config:
            classes = config["class_names"]

        # Collect matching detection files
        detection_files = []
        if classes:
            for class_name in classes:
                detection_files.extend(main_images_dir.glob(f"{class_name}-*.jpg"))
        else:
            # Fallback pattern if no classes found
            detection_files.extend(main_images_dir.glob("*.jpg"))

        if detection_files:
            # Sort by modification time (newest first)
            detection_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

            print(f"Found {len(detection_files)} detection images:")
            for i, file_path in enumerate(detection_files[:10], 1):  # Show last 10
                stat = file_path.stat()
                mtime = datetime.fromtimestamp(stat.st_mtime)
                size = stat.st_size
                print(f"  {i:2d}. {file_path.name}")
                print(f"      Modified: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"      Size: {size:,} bytes")

            if len(detection_files) > 10:
                print(f"  ... and {len(detection_files) - 10} more files")
        else:
            print("No detection images found")

    # 2. Check YOLO Directory
    yolo_dir = main_images_dir.parent / "yolo_jpg_txt"
    if yolo_dir.exists():
        print(f"\nYOLO Training Data Folder: {yolo_dir}")
        print("-" * 30)

        jpg_files = sorted(
            yolo_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        txt_files = list(yolo_dir.glob("*.txt"))

        if jpg_files:
            print(
                f"Found {len(jpg_files)} image files and {len(txt_files)} annotation files"
            )

            # Show top 5 recent examples
            for i, file_path in enumerate(jpg_files[:5], 1):
                mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
                print(
                    f"  {i}. {file_path.name} ({mtime.strftime('%Y-%m-%d %H:%M:%S')})"
                )

            if len(jpg_files) > 5:
                print(f"  ... and {len(jpg_files) - 5} more files")
        else:
            print("No YOLO training files found")

    # 3. Check Logs
    log_path = Path(config.get("log_file_path", "data/logs/detector.log"))
    # Check both specific configured log or fallback detections log in same folder
    detections_log = log_path.parent / "detections.log"

    target_log = detections_log if detections_log.exists() else log_path

    if target_log.exists():
        print(f"\nDetection Log: {target_log}")
        print("-" * 30)

        lines = target_log.read_text(encoding="utf-8").splitlines()
        valid_entries = [
            l for l in lines if l.strip() and not l.startswith("Timestamp")
        ]

        if valid_entries:
            print(f"Total log entries: {len(valid_entries)}")
            print("Last 5 detections:")
            for line in valid_entries[-5:]:
                parts = line.split(",")
                if len(parts) >= 3:
                    timestamp = parts[0].strip()
                    class_name = parts[1].strip()
                    confidence = parts[2].strip()
                    print(f"  {timestamp} - {class_name} ({confidence})")
                else:
                    print(f"  {line}")
        else:
            print("Log file is empty or only contains header")


def main():
    """Main execution function."""
    try:
        list_detection_images()
    except Exception as e:
        print(f"Error listing detection images: {e}")


if __name__ == "__main__":
    main()
