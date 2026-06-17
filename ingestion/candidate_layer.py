import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

class EventCandidateLayer:
    def __init__(self, novelty_threshold=0.3):
        """
        Calculates a Visual Novelty Score to filter out redundant frames.
        """
        self.novelty_threshold = novelty_threshold
        self.prev_frame_gray = None
        self.prev_hist = None

    def calculate_novelty_score(self, frame):
        """
        Calculate the Visual Novelty Score using a weighted combination of:
        - SSIM (45%)
        - Motion (35%)
        - Histogram (20%)
        """
        if frame is None:
            return 1.0 # First frame is always novel
            
        # Convert to grayscale for structural and motion analysis
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate Histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist)
        
        if self.prev_frame_gray is None:
            self.prev_frame_gray = gray
            self.prev_hist = hist
            return 1.0
            
        # 1. SSIM (Structural Similarity)
        # Note: ssim returns 1 for identical images, so novelty is 1 - ssim
        # To speed it up, we might downscale, but for now use directly or resize
        small_curr = cv2.resize(gray, (160, 120))
        small_prev = cv2.resize(self.prev_frame_gray, (160, 120))
        score_ssim, _ = ssim(small_prev, small_curr, full=True)
        novelty_ssim = 1.0 - score_ssim
        
        # 2. Motion (Pixel Delta)
        frame_delta = cv2.absdiff(small_prev, small_curr)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        motion_ratio = cv2.countNonZero(thresh) / (small_curr.shape[0] * small_curr.shape[1])
        novelty_motion = min(motion_ratio * 5.0, 1.0) # Scale it up
        
        # 3. Histogram Comparison (Correlation)
        # Correlation returns 1 for perfect match, so 1 - correlation is novelty
        # Or Bhattacharyya distance which returns 0 for perfect match
        dist_hist = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        novelty_hist = dist_hist
        
        # Weighted Combination (from architecture doc: SSIM 45%, Motion 35%, Hist 20%)
        final_novelty_score = (novelty_ssim * 0.45) + (novelty_motion * 0.35) + (novelty_hist * 0.20)
        
        self.prev_frame_gray = gray
        self.prev_hist = hist
        
        return final_novelty_score
        
    def is_candidate(self, frame):
        """
        Determine if the frame passes the novelty threshold.
        """
        score = self.calculate_novelty_score(frame)
        return score > self.novelty_threshold, score
