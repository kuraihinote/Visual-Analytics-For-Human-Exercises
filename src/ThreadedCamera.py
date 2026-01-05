from threading import Thread
import cv2
import time

class ThreadedCamera(object):
    def __init__(self, src=0):
        self.capture = cv2.VideoCapture(src)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)  # Set desired width
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)  # Set desired height
        self.FPS = 1 / 60
        self.FPS_MS = int(self.FPS * 1000)
        self.thread = Thread(target=self.update, args=())
        self.frame = None
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while True:
            if self.capture.isOpened():
                (self.status, self.frame) = self.capture.read()
            time.sleep(self.FPS)

    def show_frame(self):
        return self.FPS_MS, self.frame

    def release(self):
        self.capture.release()
