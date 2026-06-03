import os
import cv2
from ultralytics import YOLO
import time
from .stream_capture import StreamCapture, VideoWriter

class EventFilter:
    def __init__(self, output_dir="output_chunks", confidence_threshold=0.3, max_idle_seconds=5, model_name="yolov10n.pt"):
        """
        Filter video stream for specific events (people, vehicles, animals).
        :param output_dir: Directory to save the video chunks.
        :param confidence_threshold: Confidence for YOLO detections.
        :param max_idle_seconds: How many seconds of no detection before closing the chunk.
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.max_idle_frames = 0  # Will be calculated based on FPS
        
        # Load the YOLO model (nano version for speed)
        # Ultralytics will auto-download the model if not present.
        print(f"Loading YOLO model: {model_name}...")
        self.model = YOLO(model_name)
        
        # COCO class IDs we care about (0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck, 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow, etc.)
        # We will filter to common subjects
        self.target_classes = {0, 1, 2, 3, 5, 7, 15, 16, 17, 18, 19}
        self.max_idle_seconds = max_idle_seconds

    def has_target_objects(self, frame):
        """
        Run YOLO on the frame and check if any target objects are detected.
        """
        results = self.model(frame, verbose=False)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = box.conf[0].item()
                if cls_id in self.target_classes and conf >= self.confidence_threshold:
                    return True
        return False

    def process_stream(self, source, frame_skip=5):
        """
        Process the video stream and save chunks when events happen.
        :param source: RTSP URL or local video path.
        :param frame_skip: Only run YOLO every Nth frame to save compute.
        """
        capture = StreamCapture(source)
        fps = capture.fps
        if fps <= 0:
            fps = 30 # Default if cannot be determined
            
        self.max_idle_frames = int(self.max_idle_seconds * fps)
        
        is_recording = False
        current_writer = None
        current_chunk_path = ""
        idle_frames_count = 0
        frame_idx = 0
        
        chunk_metadata = [] # List to hold paths and timestamps of saved chunks

        print(f"Starting event filter on source: {source}")
        
        while True:
            ret, frame = capture.get_frame()
            if not ret:
                break
                
            frame_idx += 1
            
            # Run detection every frame_skip frames, or if we are idle and need to check
            detected_now = False
            if frame_idx % frame_skip == 0:
                detected_now = self.has_target_objects(frame)
                
            if detected_now:
                idle_frames_count = 0
                if not is_recording:
                    # Start a new chunk
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    current_chunk_path = os.path.join(self.output_dir, f"chunk_{timestamp}.mp4")
                    current_writer = VideoWriter(current_chunk_path, fps, capture.width, capture.height)
                    is_recording = True
                    print(f"Event started! Recording to {current_chunk_path}")
            else:
                if is_recording:
                    idle_frames_count += 1
                    
            if is_recording:
                current_writer.write(frame)
                
                # Check if we should stop recording
                if idle_frames_count >= self.max_idle_frames:
                    print(f"Event ended. Saved {current_chunk_path}")
                    current_writer.release()
                    chunk_metadata.append(current_chunk_path)
                    is_recording = False
                    current_writer = None
                    current_chunk_path = ""
                    idle_frames_count = 0
                    
        # Cleanup
        capture.release()
        if current_writer is not None:
            current_writer.release()
            chunk_metadata.append(current_chunk_path)
            
        return chunk_metadata
