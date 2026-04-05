import torch
import segmentation_models_pytorch as smp
import numpy as np
import cv2
import os

# =====================================
# DEVICE
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

PATCH_SIZE = 512

# =====================================
# MODEL
# =====================================

model = smp.DeepLabV3Plus(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=3,
    classes=1
)

weights_path = "safe_landing_model_epoch20.pth"

print("Loading trained model...")

state_dict = torch.load(weights_path, map_location=device)
model.load_state_dict(state_dict)

model.to(device)
model.eval()

print("Model loaded successfully")

# =====================================
# VIDEO PATH
# =====================================

VIDEO_PATH = "videoplayback.mp4"

# =====================================
# OUTPUT FOLDER
# =====================================

OUTPUT_FOLDER = "output_frames"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# PATCH PREDICTION
# =====================================

def predict_patch(patch):

    patch = patch.astype(np.float32) / 255.0
    patch = np.transpose(patch, (2,0,1))

    patch = torch.tensor(patch).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(patch)

    pred = torch.sigmoid(pred)
    pred = pred.squeeze().cpu().numpy()

    return (pred > 0.5).astype(np.uint8)

# =====================================
# FULL FRAME PATCH INFERENCE
# =====================================

def predict_full_frame(frame):

    h, w, _ = frame.shape
    mask = np.zeros((h,w), dtype=np.uint8)

    for y in range(0, h, PATCH_SIZE):
        for x in range(0, w, PATCH_SIZE):

            patch = frame[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

            ph, pw, _ = patch.shape

            if ph != PATCH_SIZE or pw != PATCH_SIZE:

                padded = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
                padded[:ph, :pw] = patch
                patch = padded

            pred_patch = predict_patch(patch)

            mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE] = pred_patch[:ph, :pw]

    return mask

# =====================================
# OPEN VIDEO
# =====================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video file")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

# -------- 1 FRAME PER SECOND ----------
frame_interval = int(round(fps))

print("Video FPS:", fps)
print("Processing 1 frame per second")
print("Frame interval:", frame_interval)

frame_count = 0
frame_id = 0

print("Processing video frames...")

# =====================================
# FRAME LOOP
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_count % frame_interval != 0:
        frame_count += 1
        continue

    print("Processing frame:", frame_id)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # =====================================
    # PATCH-WISE SEGMENTATION
    # =====================================

    pred_mask = predict_full_frame(rgb)

    # =====================================
    # FIND LARGEST SAFE REGION
    # =====================================

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_mask)

    largest_area = 0
    largest_label = 0

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > largest_area:
            largest_area = area
            largest_label = i

    safe_region = (labels == largest_label).astype(np.uint8)

    # =====================================
    # DRAW SAFE REGION BORDER
    # =====================================

    contours, _ = cv2.findContours(
        safe_region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    result = frame.copy()

    # THICK BLUE BORDER
    cv2.drawContours(result, contours, -1, (255,0,0), 8)

    # =====================================
    # LANDING POINT
    # =====================================

    M = cv2.moments(safe_region)

    if M["m00"] != 0:

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        cv2.circle(result, (cx,cy), 12, (0,255,0), -1)

    # =====================================
    # SAVE FRAME
    # =====================================

    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"frame_{frame_id:05d}.png"
    )

    cv2.imwrite(output_path, result)

    print("Saved:", output_path)

    frame_id += 1
    frame_count += 1

cap.release()

print("All frames processed successfully")