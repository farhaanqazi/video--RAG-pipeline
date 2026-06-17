import pytest
import numpy as np
import cv2
import os
from processing.poster_generator import PosterGenerator

def test_calculate_sharpness():
    gen = PosterGenerator(output_dir="tests/test_data")
    
    # Create a sharp image (high contrast edges)
    sharp = np.zeros((100, 100, 3), dtype=np.uint8)
    sharp[25:75, 25:75] = 255
    
    # Create a blurry image
    blurry = cv2.GaussianBlur(sharp, (15, 15), 0)
    
    score_sharp = gen.calculate_sharpness(sharp)
    score_blurry = gen.calculate_sharpness(blurry)
    
    assert score_sharp > score_blurry

def test_generate_poster_invalid_path():
    gen = PosterGenerator(output_dir="tests/test_data")
    result = gen.generate_poster("nonexistent_video.mp4", "event_123")
    assert result is None
