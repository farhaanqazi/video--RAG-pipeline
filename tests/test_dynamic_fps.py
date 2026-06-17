import pytest
from ingestion.dynamic_fps import DynamicFPSEngine, FPSState
import time

def test_initial_state():
    engine = DynamicFPSEngine()
    assert engine.state == FPSState.IDLE
    assert engine.get_current_fps() == 0.1

def test_calculate_ads_empty():
    engine = DynamicFPSEngine()
    ads = engine.calculate_ads([], 1920, 1080)
    assert ads == 0.0

def test_calculate_ads_with_detections():
    engine = DynamicFPSEngine()
    width, height = 1920, 1080
    
    # Mock a detection covering ~10% of screen with high confidence
    detections = [{
        'bbox': [0, 0, 1920, 108], # 10% height
        'conf': 0.9,
        'cls': 0,
        'track_id': 1
    }]
    
    ads = engine.calculate_ads(detections, width, height)
    # Density = 0.1 * 0.9 = 0.09. Multiplier is 5.0 -> 0.45
    assert 0.4 < ads < 0.5

def test_state_transitions():
    engine = DynamicFPSEngine()
    
    # IDLE -> NORMAL
    state = engine.update_state(0.4)
    assert state == FPSState.NORMAL
    
    # NORMAL -> BURST
    state = engine.update_state(0.9)
    assert state == FPSState.BURST
    
    # BURST -> LOW
    state = engine.update_state(0.2)
    assert state == FPSState.LOW

def test_should_process_frame():
    engine = DynamicFPSEngine()
    engine.state = FPSState.NORMAL # 1.0 FPS
    
    # Current time = 10.0, last = 9.0 -> Difference is 1.0 -> Should process
    assert engine.should_process_frame(10.0, 9.0) == True
    
    # Difference 0.5 -> Should NOT process
    assert engine.should_process_frame(10.0, 9.5) == False
