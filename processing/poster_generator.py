import cv2
import os
import numpy as np
from utils.logger import logger

class PosterGenerator:
    def __init__(self, output_dir="data/posters"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def calculate_sharpness(self, image):
        """
        Calculate image sharpness using the variance of the Laplacian.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def generate_poster(self, video_path, event_id):
        """
        Extract the sharpest frame from the video chunk to use as a poster.
        """
        if not os.path.exists(video_path):
            logger.error(f"Video path not found: {video_path}")
            return None
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video for poster generation: {video_path}")
            return None
            
        max_sharpness = 0
        best_frame = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            sharpness = self.calculate_sharpness(frame)
            if sharpness > max_sharpness:
                max_sharpness = sharpness
                best_frame = frame.copy()
                
        cap.release()
        
        if best_frame is not None:
            poster_path = os.path.join(self.output_dir, f"{event_id}_poster.jpg")
            cv2.imwrite(poster_path, best_frame)
            logger.info(f"Generated poster for event {event_id} at {poster_path} (Sharpness: {max_sharpness:.2f})")
            return poster_path
            
        return None
