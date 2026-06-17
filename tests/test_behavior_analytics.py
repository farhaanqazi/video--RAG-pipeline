import pytest
from processing.behavior_analytics import BehaviorAnalytics

def test_no_behavior_initially():
    ba = BehaviorAnalytics()
    # Mock some detections that just started
    detections = [{'track_id': 1, 'bbox': [0, 0, 10, 10], 'cls': 0}]
    behaviors = ba.update_tracks(detections, 100.0)
    assert len(behaviors) == 0

def test_loitering_detected():
    ba = BehaviorAnalytics(loitering_time_thresh=5.0, loitering_dist_thresh=20.0)
    
    # Time 0
    ba.update_tracks([{'track_id': 1, 'bbox': [100, 100, 120, 120], 'cls': 0}], 0.0)
    
    # Time 2.0 - moved slightly
    ba.update_tracks([{'track_id': 1, 'bbox': [105, 105, 125, 125], 'cls': 0}], 2.0)
    
    # Time 6.0 - still there, within distance threshold (dist is ~7.07 pixels)
    # Time threshold is 5.0, so this should trigger loitering
    behaviors = ba.update_tracks([{'track_id': 1, 'bbox': [105, 105, 125, 125], 'cls': 0}], 6.0)
    
    assert len(behaviors) == 1
    assert behaviors[0]['type'] == 'Loitering'
    assert behaviors[0]['track_id'] == 1
    assert behaviors[0]['duration'] == 6.0
    assert behaviors[0]['max_displacement'] < 20.0

def test_no_loitering_if_moving():
    ba = BehaviorAnalytics(loitering_time_thresh=5.0, loitering_dist_thresh=20.0)
    
    # Time 0
    ba.update_tracks([{'track_id': 2, 'bbox': [100, 100, 120, 120], 'cls': 0}], 0.0)
    
    # Time 6.0 - moved far away (dist is ~141 pixels)
    behaviors = ba.update_tracks([{'track_id': 2, 'bbox': [200, 200, 220, 220], 'cls': 0}], 6.0)
    
    # Time threshold met, but displacement threshold exceeded, so no loitering
    assert len(behaviors) == 0
