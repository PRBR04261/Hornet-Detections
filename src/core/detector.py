import subprocess
import sys
import threading
import time
from collections.abc import Generator
from typing import Any

import cv2
from modlib.devices import AiCamera

from src.core.logger import logger
from src.utils.detection_utils import (
    save_annotated_image,
    save_archived_image,
    save_main_detection_image,
    save_original_image,
)
from src.utils.gpio_controller import GPIOController

from .yolo_model import YOLO


class DetectionController:
    def __init__(
        self, result_callback, led_controller=None, target_class: str | None = None
    ):
        """Initialize the detection controller.

        Args:
            result_callback: Function to call with detection results
            led_controller: Optional LEDController instance. If None, creates a new one.
        """
        self._thread = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self.result_callback = result_callback

        # Load config and model
        self.config = self._load_config()
        self.model = self._create_model()
        self.device = self._init_ai_camera()
        self.device.deploy(self.model)

        # Initialize LED controller
        self.led_controller = (
            led_controller if led_controller is not None else GPIOController()
        )
        self.target_class = target_class
        self.target_detected = False

    def _load_config(self):
        """Load the configuration."""
        from src.core.config_loader import load_config

        return load_config()

    @staticmethod
    def _init_ai_camera():
        return AiCamera(frame_rate=16)

    def _create_model(self):
        """Create and return the YOLO model."""
        try:
            model = YOLO(self.config["model_path"])
            logger.info("YOLO model loaded successfully")
            return model
        except Exception as e:
            logger.error("Failed to load YOLO model: %s", e)
            raise

    def stream_predictions(self) -> Generator[dict[str, Any], None, None]:
        """Generator that continuously yields predictions from the camera stream."""
        with self.device as stream:
            for frame in stream:
                if self._stop_event.is_set():
                    break

                # Run inference on the current stream frame
                results = self.model(frame)[0]

                # Process detections and draw overlays onto frame/image copy
                img = frame.copy() if hasattr(frame, "copy") else frame
                detection_info = self._process_detections(results, img)

                yield {
                    "frame_img": img,
                    "results": results,
                    "detection": detection_info,
                }

    def start(self):
        """Start the detection process."""
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._pause_event.clear()
            self._thread = threading.Thread(target=self._detection_loop, daemon=True)
            self._thread.start()
            logger.info("Detection started")
        else:
            self._pause_event.clear()
            logger.info("Detection resumed")

    def stop(self):
        """Stop the detection process."""
        self._pause_event.set()
        logger.info("Detection paused")
        self.led_controller.cleanup()

    def is_running(self):
        """Check if detection is currently running."""
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._pause_event.is_set()
        )

    def _detection_loop(self):
        """Main detection loop consuming the streaming generator."""
        last_detection_time = 0
        consecutive_errors = 0
        max_consecutive_errors = 10

        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                if self._stop_event.wait(0.1):
                    break
                continue

            try:
                # Stream frames from generator
                for stream_item in self.stream_predictions():
                    if self._stop_event.is_set():
                        break

                    if self._pause_event.is_set():
                        break

                    current_time = time.time()
                    time_since_last = current_time - last_detection_time
                    adjusted_capture_interval = (
                        self.config.get("capture_interval", 5) - 3
                    )

                    if time_since_last >= adjusted_capture_interval:
                        result = self._process_stream_item(stream_item)
                        if result:
                            self.result_callback(result)
                            last_detection_time = current_time
                            consecutive_errors = 0  # Reset error counter on success
                        else:
                            consecutive_errors += 1
                            logger.warning(
                                f"Failed to process stream item (consecutive errors: {consecutive_errors})"
                            )

                        # Check LED status
                        self.led_controller.check_and_turn_off()

            except Exception as e:
                consecutive_errors += 1
                logger.error(
                    f"Error in detection loop (consecutive errors: {consecutive_errors}): {e}"
                )

                if consecutive_errors >= max_consecutive_errors:
                    logger.critical(
                        f"Too many consecutive errors ({consecutive_errors}), triggering system reboot..."
                    )
                    try:
                        subprocess.run(["sudo", "shutdown", "-r", "+1"], check=False)
                        logger.critical("System reboot scheduled in 1 minute")
                        sys.exit(1)
                    except Exception as err:
                        logger.critical(f"Failed to schedule reboot: {err}")
                        sys.exit(1)
                else:
                    time.sleep(2)

    def _process_stream_item(
        self, stream_item: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Processes a single streamed item and manages image saving and LEDs."""
        try:
            img = stream_item["frame_img"]
            results = stream_item["results"]
            detections = stream_item["detection"]

            if not detections:
                return None

            # Handle LED for target detections
            if detections.get("class") == self.target_class:
                self.led_controller.handle_detection()
                self.target_detected = True

            # Save images when valid detection is found
            if detections.get("should_archive"):
                original_path = save_original_image(self.config, detections, results)
                annotated_path = save_annotated_image(img, results, self.config)
                archive_path = save_archived_image(img, detections, self.config)
                main_image_path = save_main_detection_image(
                    img, detections, self.config
                )

                logger.info(
                    f"Detection saved: {detections['class']} (confidence: {detections['confidence']})"
                )

                return {
                    "annotated_path": annotated_path,
                    "original_path": original_path,
                    "archive_path": archive_path,
                    "main_image_path": main_image_path,
                    "detection": detections,
                }
            else:
                annotated_path = save_annotated_image(img, results, self.config)
                return {"annotated_path": annotated_path, "detection": detections}

        except Exception as e:
            logger.error(f"Error processing stream item: {e}")
            return None

    def _process_detections(self, results, img, priority_label: str = "vespa_velutina"):
        """Process detection results and return detection info.

        Args:
            results: YOLO inference results object.
            img: OpenCV image frame for drawing bounding boxes.
            priority_label: Class name to emphasize (defaults to self.target_label).
        """
        priority_label = priority_label or self.target_label

        detected_classes = {}
        priority_detected = False
        priority_conf = 0.0
        max_conf = 0.0
        max_conf_class = None
        all_detections = []

        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = result[:6]
            if conf > self.config["conf_threshold"]:
                class_id = int(cls)
                class_name = self.config["class_names"][class_id]

                detected_classes[class_id] = max(
                    detected_classes.get(class_id, 0), conf
                )

                all_detections.append(
                    {"class": class_name, "confidence": conf, "class_id": class_id}
                )

                # Track priority label specifically by NAME instead of index
                if class_name == priority_label and conf > priority_conf:
                    priority_detected = True
                    priority_conf = conf

                # Track global maximum confidence detection
                if conf > max_conf:
                    max_conf = conf
                    max_conf_class = class_id

                # Draw bounding box and label for high confidence detections
                if conf >= 0.6:
                    # Highlight priority label in Red, all others in Green
                    box_color = (
                        (0, 0, 255) if class_name == priority_label else (0, 255, 0)
                    )

                    cv2.rectangle(
                        img, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 10
                    )
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(
                        img,
                        label,
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        15.0,
                        box_color,
                        15,
                    )

        # Determine the primary detection class
        if priority_detected:
            final_class = priority_label
            confidence = f"{priority_conf:.2f}"
        elif max_conf_class is not None:
            final_class = self.config["class_names"][max_conf_class]
            confidence = f"{max_conf:.2f}"
        else:
            final_class = "no_detection"
            confidence = "0.00"

        if all_detections:
            detection_summary = ", ".join(
                [f"{d['class']}({d['confidence']:.2f})" for d in all_detections]
            )
            logger.info(f"Detections found: {detection_summary}")

        return {
            "class": final_class,
            "confidence": confidence,
            "timestamp": time.strftime("%Y%m%d-%H%M%S"),
            "should_archive": final_class != "no_detection",
            "all_detections": all_detections,
            "is_priority_target": final_class == priority_label,
        }

    def shutdown(self):
        """Shutdown the detection controller."""
        try:
            logger.info("Starting detector shutdown...")

            self._stop_event.set()
            self._pause_event.set()

            if self._thread and self._thread.is_alive():
                logger.info("Waiting for detection thread to finish...")
                self._thread.join(timeout=3.0)

                if self._thread.is_alive():
                    logger.warning(
                        "Detection thread did not stop gracefully, forcing termination..."
                    )
                    self._stop_event.set()
                    self._pause_event.set()
                    self._thread.join(timeout=2.0)

                    if self._thread.is_alive():
                        logger.error(
                            "Detection thread still alive after forced termination"
                        )
                    else:
                        logger.info("Detection thread terminated after forced cleanup")
                else:
                    logger.info("Detection thread stopped gracefully")

            time.sleep(1.0)
            logger.info("Detector shutdown complete")
        except Exception as e:
            logger.error(f"Error during detector shutdown: {e}")
            self._stop_event.set()
            self._pause_event.set()
