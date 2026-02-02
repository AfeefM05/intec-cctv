import cv2
import time

class VideoSource:
    def __init__(self, source=0):
        self.source = source
        self.cap = None
        self._open_camera()

    def _open_camera(self):
        """Internal method to open/reset the camera safely."""
        if self.cap is not None:
            self.cap.release()
        
        # Force V4L2 and MJPG for Linux Stability
        self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            print(f"[Camera] Failed to open source {self.source}")

    def read(self):
        """Reads a frame. Auto-reconnects if camera crashes."""
        if self.cap is None or not self.cap.isOpened():
            print("[Camera] Camera not found. Retrying...")
            time.sleep(2) # Wait before retry
            self._open_camera()
            return None

        ret, frame = self.cap.read()
        
        if not ret:
            print("[Camera] Frame read failed. Resetting connection...")
            self._open_camera()
            return None
            
        return frame

    def release(self):
        if self.cap:
            self.cap.release()