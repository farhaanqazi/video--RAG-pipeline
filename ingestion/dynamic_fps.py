import time
from enum import Enum

class FPSState(Enum):
    IDLE = "IDLE"
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    BURST = "BURST"

class DynamicFPSEngine:
    def __init__(self):
        # Base FPS mapping as per SRS
        self.fps_mapping = {
            FPSState.IDLE: 0.1,
            FPSState.LOW: 0.5,
            FPSState.NORMAL: 1.0,
            FPSState.HIGH: 2.0,
            FPSState.BURST: 5.0
        }
        
        self.state = FPSState.IDLE
        self.last_transition_time = time.time()
        
    def calculate_ads(self, detections, width, height):
        """
        Calculate Activity Density Score (ADS) based on YOLO detections.
        ADS is defined as a normalized score (0.0 to 1.0) representing activity in the scene.
        We'll use bounding box area relative to frame size, weighted by confidence.
        """
        if not detections:
            return 0.0
            
        total_density = 0.0
        frame_area = width * height
        
        for box in detections:
            # box format depends on ultralytics result, assuming we pass parsed dicts
            # containing x1, y1, x2, y2, conf, cls
            x1, y1, x2, y2 = box['bbox']
            conf = box['conf']
            
            box_area = (x2 - x1) * (y2 - y1)
            density = (box_area / frame_area) * conf
            total_density += density
            
        # Normalize and cap at 1.0
        ads = min(total_density * 5.0, 1.0) # Multiplier to scale up typical small boxes
        return ads

    def update_state(self, ads):
        """
        Update the state machine based on ADS.
        """
        old_state = self.state
        
        if ads > 0.8:
            self.state = FPSState.BURST
        elif ads > 0.6:
            self.state = FPSState.HIGH
        elif ads > 0.3:
            self.state = FPSState.NORMAL
        elif ads > 0.1:
            self.state = FPSState.LOW
        else:
            self.state = FPSState.IDLE
            
        if self.state != old_state:
            self.last_transition_time = time.time()
            
        return self.state

    def get_current_fps(self):
        return self.fps_mapping[self.state]
    
    def should_process_frame(self, current_time, last_processed_time):
        """
        Determine if the current frame should be processed based on target FPS.
        """
        target_fps = self.get_current_fps()
        time_between_frames = 1.0 / target_fps
        
        if current_time - last_processed_time >= time_between_frames:
            return True
        return False
