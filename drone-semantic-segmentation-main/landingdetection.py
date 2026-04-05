import torch
import segmentation_models_pytorch as smp
from PIL import Image
import torchvision.transforms.functional as TF
import numpy as np
import cv2
import os

# =====================================
# DEVICE
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================================
# MODEL
# =====================================

model = smp.DeepLabV3Plus(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=3,
    classes=24
)

weights_path = "DeepLabV3Plus_best_model.pth"

print("Loading trained model...")

state_dict = torch.load(weights_path, map_location=device)

clean_state = {}
for k, v in state_dict.items():
    clean_state[k.replace("module.", "")] = v

model.load_state_dict(clean_state)

model.to(device)
model.eval()

print("Model loaded successfully")

# =====================================
# NORMALIZATION
# =====================================

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

# =====================================
# SAFE TERRAIN CLASSES
# =====================================

SAFE_CLASSES = [1,2,3,4]

# =====================================
# VIDEO PATH
# =====================================

VIDEO_PATH = "droneshot.mp4"

# =====================================
# OUTPUT FOLDER
# =====================================

OUTPUT_FOLDER = "output_frames"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# PREPROCESS FUNCTION
# =====================================

def preprocess(image):

    image = TF.resize(
        image,
        (512,512),
        interpolation=TF.InterpolationMode.BILINEAR
    )

    image = TF.to_tensor(image).float()

    image = TF.normalize(image, mean=mean, std=std)

    return image.unsqueeze(0)

# =====================================
# OPEN VIDEO
# =====================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video file")
    exit()

# =====================================
# GET VIDEO FPS
# =====================================

fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(fps / 3)

print("Video FPS:", fps)
print("Processing 3 frames per second")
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

    # Skip frames to achieve 3 FPS
    if frame_count % frame_interval != 0:
        frame_count += 1
        continue

    print("Processing frame:", frame_id)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    img_tensor = preprocess(image).to(device)

    # ===============================
    # MODEL INFERENCE
    # ===============================

    with torch.no_grad():
        output = model(img_tensor)

    _, predicted = torch.max(output,1)
    predicted_mask = predicted.squeeze(0).cpu().numpy()

    # ===============================
    # SAFE / UNSAFE MASK
    # ===============================

    binary_mask = np.isin(predicted_mask, SAFE_CLASSES).astype(np.uint8)

    binary_mask = cv2.resize(
        binary_mask,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # ===============================
    # FIND LARGEST SAFE REGION
    # ===============================

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)

    largest_area = 0
    largest_label = 0

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > largest_area:
            largest_area = area
            largest_label = i

    safe_region = (labels == largest_label).astype(np.uint8)

    # ===============================
    # DRAW PIXEL BORDER
    # ===============================

    contours, _ = cv2.findContours(
        safe_region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    result = frame.copy()

    cv2.drawContours(
        result,
        contours,
        -1,
        (0,255,0),
        2
    )

    # ===============================
    # LANDING POINT (CENTROID)
    # ===============================

    M = cv2.moments(safe_region)

    if M["m00"] != 0:

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        cv2.circle(result,(cx,cy),8,(255,0,0),-1)

    # ===============================
    # SAVE FRAME IMAGE
    # ===============================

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