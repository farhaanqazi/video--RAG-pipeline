from sqlalchemy import Column, Integer, String, DateTime, Float, ForeignKey, Text
from sqlalchemy.orm import relationship
from .database import Base
from datetime import datetime

class Video(Base):
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(String, unique=True, index=True)
    camera_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    path = Column(String)
    
    frames = relationship("Frame", back_populates="video")
    events = relationship("Event", back_populates="video")

class Frame(Base):
    __tablename__ = "frames"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(String, unique=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"))
    frame_number = Column(Integer)
    timestamp = Column(DateTime)
    novelty_score = Column(Float)
    ocr_text = Column(Text, nullable=True) # From OCR Engine
    
    video = relationship("Video", back_populates="frames")
    events = relationship("Event", back_populates="frame")

class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, index=True)
    event_id = Column(String, unique=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"))
    frame_id = Column(Integer, ForeignKey("frames.id"))
    event_type = Column(String, index=True)
    description = Column(Text) # VLM description
    timestamp = Column(DateTime)
    
    video = relationship("Video", back_populates="events")
    frame = relationship("Frame", back_populates="events")
    incidents = relationship("IncidentEvent", back_populates="event")

class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)
    incident_id = Column(String, unique=True, index=True)
    narrative = Column(Text) # Gemini Narrative
    start_time = Column(DateTime)
    end_time = Column(DateTime)
    severity = Column(String)
    
    events = relationship("IncidentEvent", back_populates="incident")
    alerts = relationship("Alert", back_populates="incident")

class IncidentEvent(Base):
    __tablename__ = "incident_events"
    
    id = Column(Integer, primary_key=True, index=True)
    incident_id = Column(Integer, ForeignKey("incidents.id"))
    event_id = Column(Integer, ForeignKey("events.id"))
    
    incident = relationship("Incident", back_populates="events")
    event = relationship("Event", back_populates="incidents")

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, index=True)
    username = Column(String, unique=True, index=True)
    role = Column(String)
    contact_info = Column(String)

class Alert(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(String, unique=True, index=True)
    incident_id = Column(Integer, ForeignKey("incidents.id"))
    recipient_id = Column(Integer, ForeignKey("users.id"))
    timestamp = Column(DateTime, default=datetime.utcnow)
    method = Column(String)
    status = Column(String)
    
    incident = relationship("Incident", back_populates="alerts")
