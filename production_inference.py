import cv2
import numpy as np
import onnxruntime as ort
import math
import os

VIDEO_PATH = "/Users/adityasingh/Downloads/WhatsApp Video 2026-02-23 at 15.16.46.mp4"

ONNX_MODEL_PATH = os.path.abspath("agri_brain_optimized.onnx") 
MODEL_INPUT_SIZE = 160  

if not os.path.exists(ONNX_MODEL_PATH):
    print(f"❌ ERROR: ONNX model {ONNX_MODEL_PATH} not found!")
    exit()

print("Loading Edge Model (CPU Mode)...")
session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"❌ ERROR: Cannot open video file {VIDEO_PATH}")
    exit()

ret, first_frame = cap.read()
if not ret:
    print("❌ ERROR: Video is empty!")
    exit()

first_frame = cv2.resize(first_frame, (640, 480))
old_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

map_size = 400
robot_pos = np.array([map_size // 2, map_size - 50], dtype=float) 
robot_angle = 0.0  
frame_counter = 0
print("🚀 Running Production Pipeline...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("🏁 Video finished.")
        break 
    
    frame_counter += 1
    if frame_counter % 2 == 0: 
        continue
    frame = cv2.resize(frame, (640, 480)) 
    
    frame_display = frame.copy()
    orig_h, orig_w = frame.shape[:2]

    img_resized = cv2.resize(frame, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))
    img_normalized = img_resized.astype(np.float32) / 255.0  
    img_tensor = np.expand_dims(np.transpose(img_normalized, (2, 0, 1)), axis=0)

    raw_mask = session.run([output_name], {input_name: img_tensor})[0]
    mask_resized = cv2.resize(np.squeeze(raw_mask), (orig_w, orig_h))
    
    binary_mask = (mask_resized > 0.5).astype(np.uint8) * 255
    green_overlay = np.zeros_like(frame, dtype=np.uint8)
    green_overlay[:, :, 1] = binary_mask 
    frame_display = cv2.addWeighted(frame_display, 0.7, green_overlay, 0.3, 0)

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if p0 is not None and len(p0) > 10:
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
        good_new, good_old = p1[st == 1], p0[st == 1]
        
        flow_vectors = good_new - good_old
        if len(flow_vectors) > 0:
            forward_speed = np.mean(flow_vectors[:, 1]) * 0.5 
            turn_speed = -np.mean(flow_vectors[:, 0]) * 0.05   
            
            robot_angle += turn_speed
            robot_pos += np.array([forward_speed * math.sin(robot_angle), -forward_speed * math.cos(robot_angle)])
            
        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2)
    else:
        p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)

    mini_map = np.zeros((map_size, map_size, 3), dtype=np.uint8)
    cx, cy = int(robot_pos[0]), int(robot_pos[1])
    cv2.circle(mini_map, (cx, cy), 5, (0, 0, 255), -1)
    cv2.line(mini_map, (cx, cy), (int(cx + 20 * math.sin(robot_angle)), int(cy - 20 * math.cos(robot_angle))), (255, 255, 0), 2)

    cv2.imshow("TerraSentia Dashcam (AI)", frame_display)
    cv2.imshow("Visual Odometry Map", mini_map)

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()