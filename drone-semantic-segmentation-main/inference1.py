import torch
import segmentation_models_pytorch as smp
from PIL import Image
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
# PATHS
# =====================================

TEST_FOLDER = "test_images"
OUTPUT_FOLDER = "output_inference"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# PATCH PREDICTION
# =====================================

def predict_patch(patch):

    patch = patch.astype(np.float32) / 255.0
    patch = np.transpose(patch,(2,0,1))
    patch = torch.tensor(patch).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(patch)

    pred = torch.sigmoid(pred)
    pred = pred.squeeze().cpu().numpy()

    return (pred > 0.5).astype(np.uint8)


# =====================================
# FULL IMAGE PATCH INFERENCE
# =====================================

def predict_full_image(image):

    h,w,_ = image.shape

    mask = np.zeros((h,w),dtype=np.uint8)

    for y in range(0,h,PATCH_SIZE):
        for x in range(0,w,PATCH_SIZE):

            patch = image[y:y+PATCH_SIZE,x:x+PATCH_SIZE]

            ph,pw,_ = patch.shape

            if ph!=PATCH_SIZE or pw!=PATCH_SIZE:

                padded = np.zeros((PATCH_SIZE,PATCH_SIZE,3),dtype=np.uint8)
                padded[:ph,:pw] = patch
                patch = padded

            pred_patch = predict_patch(patch)

            mask[y:y+PATCH_SIZE,x:x+PATCH_SIZE] = pred_patch[:ph,:pw]

    return mask


# =====================================
# GET TEST IMAGES
# =====================================

image_list = [
    f for f in os.listdir(TEST_FOLDER)
    if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.tiff'))
]

print("Total test images:", len(image_list))

# =====================================
# INFERENCE LOOP
# =====================================

for img_name in image_list:

    img_path = os.path.join(TEST_FOLDER,img_name)

    print("Processing:", img_name)

    image = Image.open(img_path).convert("RGB")
    original = np.array(image)

    pred_mask = predict_full_image(original)

    # ---------------------------------
    # FIND LARGEST SAFE REGION
    # ---------------------------------

    num_labels,labels,stats,_ = cv2.connectedComponentsWithStats(pred_mask)

    largest_area = 0
    largest_label = 0

    for i in range(1,num_labels):

        area = stats[i,cv2.CC_STAT_AREA]

        if area > largest_area:
            largest_area = area
            largest_label = i

    safe_region = (labels==largest_label).astype(np.uint8)

    # ---------------------------------
    # PIXEL-WISE BORDER
    # ---------------------------------

    contours,_ = cv2.findContours(
        safe_region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    result = original.copy()

    # THICK BLUE BOUNDARY
    cv2.drawContours(result,contours,-1,(255,0,0),10)

    # ---------------------------------
    # LANDING POINT
    # ---------------------------------

    M = cv2.moments(safe_region)

    if M["m00"] != 0:

        cx = int(M["m10"]/M["m00"])
        cy = int(M["m01"]/M["m00"])

        cv2.circle(result,(cx,cy),15,(0,255,0),-1)

    # ---------------------------------
    # SAVE RESULT
    # ---------------------------------

    name = os.path.splitext(img_name)[0]

    save_path = os.path.join(OUTPUT_FOLDER,f"{name}_landing.png")

    cv2.imwrite(save_path,cv2.cvtColor(result,cv2.COLOR_RGB2BGR))

    print("Saved:", save_path)

print("Inference completed successfully")