import pytest
import datetime
from processing.incident_engine import IncidentEngine

def test_correlate_events():
    engine = IncidentEngine()
    
    # Create mock events
    now = datetime.datetime.now()
    
    events = [
        {'id': 1, 'timestamp': now},
        {'id': 2, 'timestamp': now + datetime.timedelta(seconds=10)}, # Close to 1
        {'id': 3, 'timestamp': now + datetime.timedelta(seconds=400)}, # Far from 2 (thresh is 300)
        {'id': 4, 'timestamp': now + datetime.timedelta(seconds=410)}  # Close to 3
    ]
    
    incidents = engine.correlate_events(events, time_window_seconds=300)
    
    # Should result in 2 incidents: [1, 2] and [3, 4]
    assert len(incidents) == 2
    assert len(incidents[0]) == 2
    assert incidents[0][0]['id'] == 1
    assert incidents[0][1]['id'] == 2
    
    assert len(incidents[1]) == 2
    assert incidents[1][0]['id'] == 3
    assert incidents[1][1]['id'] == 4

def test_generate_narrative_no_events():
    engine = IncidentEngine()
    narrative = engine.generate_narrative([])
    assert "No events" in narrative
