#!/usr/bin/env python3
"""Camera-driven eyes: detects a face and moves two eyes toward it.

Usage: python watching_eyes.py

Requires: opencv-python, numpy
"""
import threading
import time
import sys
import os
import urllib.request
import random

try:
    import cv2
    import numpy as np
    import tkinter as tk
except Exception as e:
    print("Missing dependency:", e)
    print("Install with: pip install -r requirements.txt")
    sys.exit(1)


class EyeApp:
    def __init__(self, cam_index=0, width=800, height=360):
        self.width = width
        self.height = height
        self.root = tk.Tk()
        self.root.title("Watching Eyes")
        self.canvas = tk.Canvas(self.root, width=self.width, height=self.height, bg="#333")
        self.canvas.pack()

        # Eye geometry
        self.eye_radius = 80
        self.pupil_radius = 28
        self.eye_y = self.height // 2
        gap = 160
        self.left_eye_x = self.width // 2 - gap
        self.right_eye_x = self.width // 2 + gap
        self.max_offset_x = 30
        self.max_offset_y = 18

        # Pupil state
        self.left_offset = np.array([0.0, 0.0])
        self.right_offset = np.array([0.0, 0.0])
        self.target_offset = np.array([0.0, 0.0])

        # Canvas items
        self.left_eye_ball = None
        self.left_pupil = None
        self.right_eye_ball = None
        self.right_pupil = None

        # Camera and detection
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            print("Unable to open camera. Exiting.")
            sys.exit(1)

        # Try to use OpenCV DNN face detector (more robust to tilt). If the
        # Caffe model files are missing, download them automatically.
        self.use_dnn = False
        base_dir = os.path.dirname(__file__)
        proto_path = os.path.join(base_dir, "deploy.prototxt")
        model_path = os.path.join(base_dir, "res10_300x300_ssd_iter_140000.caffemodel")

        def _maybe_download(url, target):
            try:
                print(f"Downloading {os.path.basename(target)}...")
                urllib.request.urlretrieve(url, target)
                return True
            except Exception as _:
                return False

        if not (os.path.exists(proto_path) and os.path.exists(model_path)):
            protourl = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
            modelurl = "https://huggingface.co/spaces/liangtian/birthdayCrown/resolve/3db8f1c391e44bd9075b1c2854634f76c2ff46d0/res10_300x300_ssd_iter_140000.caffemodel"
            # Attempt download; if either fails we'll fall back to Haar
            _maybe_download(protourl, proto_path)
            _maybe_download(modelurl, model_path)

        try:
            if os.path.exists(proto_path) and os.path.exists(model_path):
                self.net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
                self.use_dnn = True
                print("Using DNN face detector")
        except Exception:
            self.use_dnn = False

        # Haar cascade fallback
        if not self.use_dnn:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        
            # Person detection: prefer COCO DNN model if user placed it in project
            # directory; otherwise fall back to HOG person detector (no extra files).
            self.person_detector = None
            self.person_dnn = None
            coco_pb = os.path.join(base_dir, "frozen_inference_graph.pb")
            coco_pbtxt = os.path.join(base_dir, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
            if os.path.exists(coco_pb) and os.path.exists(coco_pbtxt):
                try:
                    self.person_dnn = cv2.dnn_DetectionModel(coco_pb, coco_pbtxt)
                    self.person_dnn.setInputSize(320, 320)
                    self.person_dnn.setInputScale(1.0 / 127.5)
                    self.person_dnn.setInputMean((127.5, 127.5, 127.5))
                    self.person_dnn.setInputSwapRB(True)
                    self.person_detector = "dnn"
                    print("Using COCO DNN person detector")
                except Exception:
                    self.person_dnn = None
                    self.person_detector = None

            if self.person_detector is None:
                # HOG person detector (no external model files)
                self.hog = cv2.HOGDescriptor()
                self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                self.person_detector = "hog"
                print("Using HOG person detector (fallback)")

        self.running = True
        self._lock = threading.Lock()
        # Debug window toggle
        self.show_debug = True

        # Blinking initial state
        self.blinking = False
        self.blink_progress = 0.0
        self.blink_direction = 1
        self.blink_close_time = 0.12
        self.blink_open_time = 0.12
        self.next_blink = time.time() + random.uniform(3.0, 12.0)
        self._last_update = time.time()

        # Start camera thread
        self.cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.cam_thread.start()

        # Draw initial
        self._draw_static()

        # Start UI update loop
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_loop()

    def _draw_static(self):
        # Eyes (white balls)
        lx1 = self.left_eye_x - self.eye_radius
        ly1 = self.eye_y - self.eye_radius
        lx2 = self.left_eye_x + self.eye_radius
        ly2 = self.eye_y + self.eye_radius
        rx1 = self.right_eye_x - self.eye_radius
        ry1 = self.eye_y - self.eye_radius
        rx2 = self.right_eye_x + self.eye_radius
        ry2 = self.eye_y + self.eye_radius

        self.left_eye_ball = self.canvas.create_oval(lx1, ly1, lx2, ly2, fill="#fff", outline="#ccc")
        self.right_eye_ball = self.canvas.create_oval(rx1, ry1, rx2, ry2, fill="#fff", outline="#ccc")

        # Pupils (start centered)
        self.left_pupil = self.canvas.create_oval(0, 0, 0, 0, fill="#111")
        self.right_pupil = self.canvas.create_oval(0, 0, 0, 0, fill="#111")

        # Eyelids for blinking (top and bottom per eye)
        self.left_eyelid_top = self.canvas.create_rectangle(0, 0, 0, 0, fill="#333", outline="")
        self.left_eyelid_bottom = self.canvas.create_rectangle(0, 0, 0, 0, fill="#333", outline="")
        self.right_eyelid_top = self.canvas.create_rectangle(0, 0, 0, 0, fill="#333", outline="")
        self.right_eyelid_bottom = self.canvas.create_rectangle(0, 0, 0, 0, fill="#333", outline="")

        # Mouth state
        self.mouth_curvature = 0.0  # 0 = relaxed(flat), 1 = full smile
        self.target_mouth_curvature = 0.0
        self.mouth_item = self.canvas.create_line(0, 0, 0, 0, fill="#e44", width=6, smooth=True, capstyle=tk.ROUND)
        self.face_detected = False

    def _camera_loop(self):
        # Continuously capture frames and detect face position
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            fh, fw = frame.shape[:2]
            faces = []
            persons = []

            if self.use_dnn:
                # DNN detector expects 300x300 input
                blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                             (300, 300), (104.0, 177.0, 123.0))
                self.net.setInput(blob)
                detections = self.net.forward()
                for i in range(detections.shape[2]):
                    conf = float(detections[0, 0, i, 2])
                    if conf > 0.5:
                        box = detections[0, 0, i, 3:7] * np.array([fw, fh, fw, fh])
                        (x1, y1, x2, y2) = box.astype("int")
                        x = max(0, x1)
                        y = max(0, y1)
                        w = min(fw - x, x2 - x1)
                        h = min(fh - y, y2 - y1)
                        faces.append((x, y, w, h))
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Run detection on multiple rotated versions to handle head tilt
                faces = []
                angles = [0, -15, 15, -30, 30]
                h, w = gray.shape[:2]
                center = (w // 2, h // 2)
                for ang in angles:
                    if ang == 0:
                        img = gray
                        M = None
                    else:
                        M = cv2.getRotationMatrix2D(center, ang, 1.0)
                        img = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                    dets = self.face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                    for (x, y, fw_box, fh_box) in dets:
                        if M is not None:
                            # map box corners back to original coordinates using inverse affine
                            pts = np.array([[x, y, 1], [x + fw_box, y, 1], [x, y + fh_box, 1], [x + fw_box, y + fh_box, 1]])
                            invM = cv2.invertAffineTransform(M)
                            pts2 = (invM @ pts.T).T
                            xs = pts2[:, 0]
                            ys = pts2[:, 1]
                            rx = int(max(0, xs.min()))
                            ry = int(max(0, ys.min()))
                            rw = int(min(w - 1, xs.max()) - rx)
                            rh = int(min(h - 1, ys.max()) - ry)
                        else:
                            rx, ry, rw, rh = x, y, fw_box, fh_box
                        faces.append((rx, ry, rw, rh))

            # Person detection (COCO DNN if available, otherwise HOG)
            try:
                if self.person_detector == "dnn" and self.person_dnn is not None:
                    classIds, confs, boxes = self.person_dnn.detect(frame, confThreshold=0.5)
                    if len(classIds) > 0:
                        for cid, conf, box in zip(classIds.flatten(), confs.flatten(), boxes):
                            if int(cid) == 1:  # COCO person class
                                x, y, w, h = box
                                persons.append((int(x), int(y), int(w), int(h)))
                elif self.person_detector == "hog":
                    rects, weights = self.hog.detectMultiScale(frame, winStride=(8, 8))
                    for (x, y, w, h) in rects:
                        persons.append((int(x), int(y), int(w), int(h)))
            except Exception:
                # Non-fatal: leave persons empty
                persons = []

            # Decide target: face has priority for smiling; otherwise follow person
            with self._lock:
                if len(faces) > 0:
                    # Pick largest face
                    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                    x, y, w, h = faces[0]
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    norm_x = (cx - fw / 2.0) / (fw / 2.0)
                    norm_y = (cy - fh / 2.0) / (fh / 2.0)
                    norm_x = float(max(-1.0, min(1.0, norm_x)))
                    norm_y = float(max(-1.0, min(1.0, norm_y)))
                    # Invert horizontal axis so eyes follow the face direction
                    self.target_offset = np.array([-norm_x, norm_y])
                    self.face_detected = True
                    self.target_mouth_curvature = 1.0
                elif len(persons) > 0:
                    # Follow largest person box
                    persons = sorted(persons, key=lambda f: f[2] * f[3], reverse=True)
                    px, py, pw, ph = persons[0]
                    pcx = px + pw / 2.0
                    pcy = py + ph / 2.0
                    norm_x = (pcx - fw / 2.0) / (fw / 2.0)
                    norm_y = (pcy - fh / 2.0) / (fh / 2.0)
                    norm_x = float(max(-1.0, min(1.0, norm_x)))
                    norm_y = float(max(-1.0, min(1.0, norm_y)))
                    self.target_offset = np.array([-norm_x, norm_y])
                    self.face_detected = False
                    self.target_mouth_curvature = 0.0
                else:
                    # No target
                    self.target_offset = np.array([0.0, 0.0])
                    self.face_detected = False
                    self.target_mouth_curvature = 0.0

            # Show debug window with detections if enabled
            if self.show_debug:
                debug = frame.copy()
                # draw person boxes (blue)
                for (px, py, pw, ph) in persons:
                    cv2.rectangle(debug, (px, py), (px + pw, py + ph), (255, 0, 0), 2)
                    cv2.putText(debug, 'person', (px, max(15, py - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                # draw face boxes (green)
                for (fx, fy, fw_box, fh_box) in faces:
                    cv2.rectangle(debug, (fx, fy), (fx + fw_box, fy + fh_box), (0, 255, 0), 2)
                    cv2.putText(debug, 'face', (fx, max(15, fy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # draw center and target line
                tgt = getattr(self, 'target_offset', np.array([0.0, 0.0]))
                tgt_px = (int(self.width // 2 + tgt[0] * self.max_offset_x * 3), int(self.height // 2 + tgt[1] * self.max_offset_y * 3))
                cv2.circle(debug, (self.width // 2, self.height // 2), 4, (0, 255, 255), -1)
                cv2.circle(debug, tgt_px, 4, (0, 0, 255), -1)
                cv2.line(debug, (self.width // 2, self.height // 2), tgt_px, (0, 255, 255), 1)
                try:
                    cv2.imshow('Camera Debug', debug)
                    cv2.waitKey(1)
                except Exception:
                    pass

            # limit update rate for detection
            time.sleep(0.02)

    def _update_loop(self):
        # Smoothly move pupils toward target
        with self._lock:
            tgt = self.target_offset.copy()
            tgt_mouth = self.target_mouth_curvature

        # Map normalized target to pixel offsets
        target_px = np.array([tgt[0] * self.max_offset_x, tgt[1] * self.max_offset_y])

        # Smooth interpolation
        lerp = 0.2
        self.left_offset = (1 - lerp) * self.left_offset + lerp * target_px
        self.right_offset = (1 - lerp) * self.right_offset + lerp * target_px

        # Smooth mouth curvature interpolation
        mouth_lerp = 0.12
        self.mouth_curvature = (1 - mouth_lerp) * self.mouth_curvature + mouth_lerp * tgt_mouth

        # Update blinking state based on schedule and elapsed time
        now = time.time()
        dt = now - getattr(self, "_last_update", now)
        self._last_update = now

        if not self.blinking and now >= getattr(self, "next_blink", 0):
            self.blinking = True
            self.blink_direction = 1
            self.blink_progress = 0.0

        if self.blinking:
            if self.blink_direction == 1:
                # closing
                if self.blink_close_time > 0:
                    self.blink_progress += dt / self.blink_close_time
                else:
                    self.blink_progress = 1.0
                if self.blink_progress >= 1.0:
                    self.blink_progress = 1.0
                    self.blink_direction = -1
            else:
                # opening
                if self.blink_open_time > 0:
                    self.blink_progress -= dt / self.blink_open_time
                else:
                    self.blink_progress = 0.0
                if self.blink_progress <= 0.0:
                    self.blink_progress = 0.0
                    self.blinking = False
                    self.next_blink = now + random.uniform(2.0, 6.0)

        # Update pupil positions
        self._draw_pupils()
        # Update mouth
        self._draw_mouth()
        # Update eyelids
        self._draw_eyelids()

        if self.running:
            self.root.after(30, self._update_loop)

    def _draw_pupils(self):
        lx = int(self.left_eye_x + self.left_offset[0])
        ly = int(self.eye_y + self.left_offset[1])
        rx = int(self.right_eye_x + self.right_offset[0])
        ry = int(self.eye_y + self.right_offset[1])

        l1 = lx - self.pupil_radius
        t1 = ly - self.pupil_radius
        l2 = lx + self.pupil_radius
        t2 = ly + self.pupil_radius
        r1 = rx - self.pupil_radius
        b1 = ry - self.pupil_radius
        r2 = rx + self.pupil_radius
        b2 = ry + self.pupil_radius

        self.canvas.coords(self.left_pupil, l1, t1, l2, t2)
        self.canvas.coords(self.right_pupil, r1, b1, r2, b2)

    def _draw_mouth(self):
        # Mouth positioned below the eyes
        mx = self.width // 2
        # Lower the mouth further for a more natural face layout
        my = int(self.height * 0.90)
        mw = 260
        # curvature controls how deep the smile is (pixels)
        max_depth = 40
        depth = int(self.mouth_curvature * max_depth)

        # Create smooth curve using 4 points; smooth=True will interpolate
        x0 = mx - mw // 2
        x1 = mx - mw // 6
        x2 = mx + mw // 6
        x3 = mx + mw // 2

        # For relaxed (curvature=0) all y coordinates are at my (flat)
        # For smile we lift the two end points upward by 'depth'
        y0 = my - depth
        y1 = my
        y2 = my
        y3 = my - depth

        points = [x0, y0, x1, y1, x2, y2, x3, y3]
        self.canvas.coords(self.mouth_item, *points)

    def _draw_eyelids(self):
        # compute coverage (0..1) from blink_progress
        cov = max(0.0, min(1.0, self.blink_progress))
        # full eye height
        eye_h = self.eye_radius * 2

        # left eye bbox
        lx1 = self.left_eye_x - self.eye_radius
        ly1 = self.eye_y - self.eye_radius
        lx2 = self.left_eye_x + self.eye_radius
        ly2 = self.eye_y + self.eye_radius

        # right eye bbox
        rx1 = self.right_eye_x - self.eye_radius
        ry1 = self.eye_y - self.eye_radius
        rx2 = self.right_eye_x + self.eye_radius
        ry2 = self.eye_y + self.eye_radius

        # coverage in pixels (how much from top and bottom)
        cover_px = int(eye_h * cov / 2)

        # top eyelid covers from top down
        self.canvas.coords(self.left_eyelid_top, lx1, ly1, lx2, ly1 + cover_px)
        self.canvas.coords(self.right_eyelid_top, rx1, ry1, rx2, ry1 + cover_px)

        # bottom eyelid covers from bottom up
        self.canvas.coords(self.left_eyelid_bottom, lx1, ly2 - cover_px, lx2, ly2)
        self.canvas.coords(self.right_eyelid_bottom, rx1, ry2 - cover_px, rx2, ry2)

    def _on_close(self):
        self.running = False
        try:
            time.sleep(0.05)
            self.cap.release()
        except Exception:
            pass
        self.root.destroy()


def main():
    app = EyeApp()
    app.root.mainloop()


if __name__ == "__main__":
    main()
