import os
import cv2
import time
from ultralytics import YOLO
from .stream_capture import StreamCapture, VideoWriter
from .dynamic_fps import DynamicFPSEngine
from .candidate_layer import EventCandidateLayer

class EventFilter:
    def __init__(self, output_dir="output_chunks", confidence_threshold=0.3, max_idle_seconds=5, model_name="yolov10n.pt"):
        """
        Filter video stream for specific events using Dynamic FPS, Visual Novelty, and ByteTrack.
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.max_idle_seconds = max_idle_seconds
        
        from utils.logger import logger
        self.logger = logger
        
        self.logger.info(f"Loading YOLO model: {model_name}...")
        self.model = YOLO(model_name)
        
        self.target_classes = {0, 1, 2, 3, 5, 7, 15, 16, 17, 18, 19}
        
        # New Phase 1 Components
        self.fps_engine = DynamicFPSEngine()
        self.candidate_layer = EventCandidateLayer(novelty_threshold=0.2)

    def process_stream(self, source):
        """
        Process the video stream with dynamic FPS and candidate selection.
        """
        capture = StreamCapture(source)
        source_fps = capture.fps
        if source_fps <= 0:
            source_fps = 30
            
        self.max_idle_frames = int(self.max_idle_seconds * source_fps)
        
        is_recording = False
        current_writer = None
        current_chunk_path = ""
        idle_frames_count = 0
        
        chunk_metadata = []
        
        last_processed_time = 0
        
        self.logger.info(f"Starting intelligent event filter on source: {source}")
        
        while True:
            ret, frame = capture.get_frame()
            if not ret:
                break
                
            current_time = time.time()
            
            # 1. Dynamic FPS Control
            if not self.fps_engine.should_process_frame(current_time, last_processed_time):
                # We skip this frame if our dynamic FPS target hasn't elapsed
                if is_recording:
                    current_writer.write(frame) # Keep writing at full FPS for smooth video
                continue
                
            last_processed_time = current_time
            
            # 2. Run Object Detection & Tracking (ByteTrack built-in)
            # We use persist=True to keep tracks across frames
            results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
            
            detections_for_ads = []
            detected_target = False
            
            for result in results:
                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes
                    for box, track_id in zip(boxes, boxes.id):
                        cls_id = int(box.cls[0].item())
                        conf = box.conf[0].item()
                        
                        if cls_id in self.target_classes and conf >= self.confidence_threshold:
                            detected_target = True
                            # For ADS
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            detections_for_ads.append({
                                'bbox': [x1, y1, x2, y2],
                                'conf': conf,
                                'cls': cls_id,
                                'track_id': int(track_id.item())
                            })
            
            # 3. Update Dynamic FPS State
            ads = self.fps_engine.calculate_ads(detections_for_ads, capture.width, capture.height)
            new_state = self.fps_engine.update_state(ads)
            
            # 4. Event Candidate Filtering
            is_novel, novelty_score = self.candidate_layer.is_candidate(frame)
            
            # We only start recording if we detect a target AND the frame is visually novel
            # (In practice, we record the whole sequence if detected, but novelty is passed to VLM later. 
            # For chunking, we just rely on tracking targets)
            
            if detected_target:
                idle_frames_count = 0
                if not is_recording:
                    # Start a new chunk
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    current_chunk_path = os.path.join(self.output_dir, f"chunk_{timestamp}.mp4")
                    current_writer = VideoWriter(current_chunk_path, source_fps, capture.width, capture.height)
                    is_recording = True
                    self.logger.info(f"Event Started [State: {new_state.name}, ADS: {ads:.2f}]. Recording to {current_chunk_path}")
            else:
                if is_recording:
                    idle_frames_count += 1
                    
            if is_recording:
                current_writer.write(frame)
                
                if idle_frames_count >= self.max_idle_frames:
                    self.logger.info(f"Event ended. Saved {current_chunk_path}")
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
