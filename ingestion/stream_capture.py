import cv2
import os

class StreamCapture:
    def __init__(self, source):
        """
        Initialize the stream capture.
        :param source: Can be an RTSP URL or a path to a local video file (e.g. 0 for webcam)
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {source}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
    def get_frame(self):
        """
        Read the next frame from the stream.
        :return: (ret, frame) where ret is a boolean indicating success.
        """
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        """
        Release the video capture resource.
        """
        self.cap.release()

class VideoWriter:
    def __init__(self, output_path, fps, width, height):
        """
        Initialize a video writer to save chunks.
        """
        self.output_path = output_path
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
    def write(self, frame):
        self.writer.write(frame)
        
    def release(self):
        self.writer.release()
