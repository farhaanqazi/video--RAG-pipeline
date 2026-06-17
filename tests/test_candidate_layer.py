import pytest
import numpy as np
import cv2
from ingestion.candidate_layer import EventCandidateLayer

def test_initial_frame_is_candidate():
    layer = EventCandidateLayer(novelty_threshold=0.2)
    # Create a dummy frame (100x100 white image)
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    is_candidate, score = layer.is_candidate(frame)
    assert is_candidate == True
    assert score == 1.0

def test_identical_frame_is_not_candidate():
    layer = EventCandidateLayer(novelty_threshold=0.2)
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    # First frame
    layer.is_candidate(frame)
    
    # Second identical frame
    is_candidate, score = layer.is_candidate(frame)
    # Should have near 0 novelty (just minor floating point differences possible, but close to 0)
    assert score < 0.1
    assert is_candidate == False

def test_different_frame_is_candidate():
    layer = EventCandidateLayer(novelty_threshold=0.2)
    
    frame1 = np.ones((100, 100, 3), dtype=np.uint8) * 255 # White
    frame2 = np.zeros((100, 100, 3), dtype=np.uint8)      # Black
    
    layer.is_candidate(frame1)
    is_candidate, score = layer.is_candidate(frame2)
    
    assert score > 0.5
    assert is_candidate == True
