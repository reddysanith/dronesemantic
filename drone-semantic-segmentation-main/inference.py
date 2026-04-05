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

# remove DataParallel prefix if present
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
# Modify if necessary
# =====================================

SAFE_CLASSES = [1,2,3,4]

# =====================================
# PATHS
# =====================================

TEST_FOLDER = "test_images"
OUTPUT_FOLDER = "output_inference"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# PREPROCESS
# =====================================

def preprocess(image):

    image = TF.resize(image, (512,512),
                      interpolation=TF.InterpolationMode.BILINEAR)

    image = TF.to_tensor(image).float()

    image = TF.normalize(image, mean=mean, std=std)

    return image.unsqueeze(0)

# =====================================
# COLOR MAP FOR SEGMENTATION
# =====================================

np.random.seed(42)
colors = np.random.randint(0,255,(24,3))
colors[0] = [0,0,0]

def create_color_mask(mask):

    h,w = mask.shape
    color_mask = np.zeros((h,w,3), dtype=np.uint8)

    for c in range(24):
        color_mask[mask==c] = colors[c]

    return color_mask

# =====================================
# GET ALL TEST IMAGES
# =====================================

image_list = [
    f for f in os.listdir(TEST_FOLDER)
    if f.lower().endswith(('.jpg','.jpeg','.png'))
]

print("Total test images:", len(image_list))

# =====================================
# INFERENCE FUNCTION
# =====================================

def predict_image(image: Image.Image):
    """
    Takes a PIL Image, processes it, and returns the semantic mask and landing mask as NumPy arrays.
    Returns:
        semantic_mask (np.ndarray): The RGB color mask of semantic classes.
        landing_result (np.ndarray): The original image with landing zones highlighted.
    """
    original = np.array(image)
    img_tensor = preprocess(image).to(device)

    # ---------------------------------
    # MODEL PREDICTION
    # ---------------------------------
    with torch.no_grad():
        output = model(img_tensor)

    _, predicted = torch.max(output, 1)
    predicted_mask = predicted.squeeze(0).cpu().numpy()

    # ---------------------------------
    # COLOR MASK
    # ---------------------------------
    color_mask = create_color_mask(predicted_mask)

    # ---------------------------------
    # SAFE / UNSAFE CONVERSION
    # ---------------------------------
    binary_mask = np.isin(predicted_mask, SAFE_CLASSES).astype(np.uint8)
    binary_mask = cv2.resize(
        binary_mask,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # ---------------------------------
    # FIND LARGEST SAFE REGION
    # ---------------------------------
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)

    largest_area = 0
    largest_label = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = i

    safe_region = (labels == largest_label).astype(np.uint8)

    # ---------------------------------
    # PIXEL-WISE BORDER
    # ---------------------------------
    contours, _ = cv2.findContours(
        safe_region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    result = original.copy()
    cv2.drawContours(
        result,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    # ---------------------------------
    # LANDING POINT (CENTROID)
    # ---------------------------------
    M = cv2.moments(safe_region)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.circle(result, (cx, cy), 8, (255, 0, 0), -1)

    return color_mask, result
if __name__ == "__main__":
    # =====================================
    # INFERENCE LOOP
    # =====================================

    for img_name in image_list:

        img_path = os.path.join(TEST_FOLDER, img_name)

        print("Processing:", img_path)

        image = Image.open(img_path).convert("RGB")

        color_mask, result = predict_image(image)

        # ---------------------------------
        # SAVE RESULTS
        # ---------------------------------

        name = os.path.splitext(img_name)[0]

        semantic_path = os.path.join(OUTPUT_FOLDER, f"{name}_semantic.png")
        landing_path  = os.path.join(OUTPUT_FOLDER, f"{name}_landing.png")

        Image.fromarray(color_mask).save(semantic_path)

        cv2.imwrite(
            landing_path,
            cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        )

        print("Saved:", landing_path)

    print("Inference completed successfully")