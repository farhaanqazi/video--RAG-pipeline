import math
from utils.logger import logger

class BehaviorAnalytics:
    def __init__(self, loitering_time_thresh=10.0, loitering_dist_thresh=50.0):
        """
        Analyze object trajectories to detect behaviors like Loitering or Intrusion.
        :param loitering_time_thresh: Seconds an object must be present to be considered loitering.
        :param loitering_dist_thresh: Maximum pixel distance an object can move to still be 'loitering'.
        """
        self.loitering_time_thresh = loitering_time_thresh
        self.loitering_dist_thresh = loitering_dist_thresh
        
        # Track memory: {track_id: [{'centroid': (cx, cy), 'timestamp': t}]}
        self.track_memory = {}
        
    def _calculate_distance(self, p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def update_tracks(self, detections, current_timestamp):
        """
        Update memory with new detections and check for behaviors.
        detections format: [{'track_id': id, 'bbox': [x1, y1, x2, y2], 'cls': cls}]
        """
        detected_behaviors = []
        
        for det in detections:
            track_id = det.get('track_id')
            if track_id is None:
                continue
                
            x1, y1, x2, y2 = det['bbox']
            centroid = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            if track_id not in self.track_memory:
                self.track_memory[track_id] = []
                
            self.track_memory[track_id].append({
                'centroid': centroid,
                'timestamp': current_timestamp
            })
            
            # Keep history manageable (e.g., last 5 minutes at 5fps = 1500 points max)
            if len(self.track_memory[track_id]) > 1500:
                self.track_memory[track_id].pop(0)
                
            # Check Loitering
            behavior = self.check_loitering(track_id)
            if behavior:
                detected_behaviors.append(behavior)
                
        return detected_behaviors

    def check_loitering(self, track_id):
        """
        Determine if a specific track_id is loitering.
        """
        history = self.track_memory.get(track_id, [])
        if not history:
            return None
            
        first = history[0]
        last = history[-1]
        
        time_elapsed = last['timestamp'] - first['timestamp']
        
        if time_elapsed >= self.loitering_time_thresh:
            # Calculate max displacement from the initial point
            max_displacement = 0
            for point in history:
                dist = self._calculate_distance(first['centroid'], point['centroid'])
                if dist > max_displacement:
                    max_displacement = dist
                    
            if max_displacement <= self.loitering_dist_thresh:
                logger.info(f"Loitering detected for Track ID: {track_id} (Time: {time_elapsed:.1f}s)")
                return {
                    'type': 'Loitering',
                    'track_id': track_id,
                    'duration': time_elapsed,
                    'max_displacement': max_displacement
                }
                
        return None
        
    def check_intrusion(self, detections, forbidden_polygon):
        """
        Check if any detection centroid falls within a forbidden polygon.
        forbidden_polygon: list of (x,y) tuples.
        """
        # A simple implementation using OpenCV's pointPolygonTest could be done here.
        # For brevity, leaving as a stub to be implemented if needed.
        pass
