import gradio as gr
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import os

# =====================================
# INITIALIZATION & MODEL SETUP
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model structure
model = smp.DeepLabV3Plus(
    encoder_name="efficientnet-b3",
    encoder_weights=None,
    in_channels=3,
    classes=24
)

# Load weights
weights_path = "DeepLabV3Plus_best_model.pth"
if os.path.exists(weights_path):
    state_dict = torch.load(weights_path, map_location=device)
    clean_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state)
    model.to(device)
    model.eval()
else:
    print(f"Warning: Model weights not found at {weights_path}. Inference will fail.")

# =====================================
# CONSTANTS & HELPER FUNCTIONS
# =====================================

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
SAFE_CLASSES = [1, 2, 3, 4]

# Fixed random colors for 24 classes
np.random.seed(42)
colors = np.random.randint(0, 255, (24, 3))
colors[0] = [0, 0, 0]

def preprocess(image):
    image = TF.resize(image, (512, 512), interpolation=TF.InterpolationMode.BILINEAR)
    image = TF.to_tensor(image).float()
    image = TF.normalize(image, mean=mean, std=std)
    return image.unsqueeze(0)

def create_color_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(24):
        color_mask[mask == c] = colors[c]
    return color_mask

# =====================================
# INFERENCE PIPELINE
# =====================================

def predict_landing_zone(image):
    if image is None:
        return None, None
        
    try:
        # Convert to PIL
        image_pil = Image.fromarray(image).convert("RGB")
        original = np.array(image_pil)
        
        img_tensor = preprocess(image_pil).to(device)

        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            
        _, predicted = torch.max(output, 1)
        predicted_mask = predicted.squeeze(0).cpu().numpy()

        # Semantic mask
        color_mask = create_color_mask(predicted_mask)

        # Safe region detection
        binary_mask = np.isin(predicted_mask, SAFE_CLASSES).astype(np.uint8)
        binary_mask = cv2.resize(
            binary_mask,
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)
        largest_area = 0
        largest_label = 0

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > largest_area:
                largest_area = area
                largest_label = i

        safe_region = (labels == largest_label).astype(np.uint8)

        # Border drawing
        contours, _ = cv2.findContours(safe_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        result = original.copy()
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

        # Centroid
        M = cv2.moments(safe_region)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(result, (cx, cy), 8, (255, 0, 0), -1)

        return color_mask, result
        
    except Exception as e:
        print(f"Error during inference: {e}")
        return None, None

# =====================================
# GRADIO UI SETUP
# =====================================

custom_css = """
.container { max-width: 1000px !important; margin: auto; }
.output-image { border-radius: 12px; border: 2px solid #e5e7eb; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
h1 { text-align: center; color: #2563eb; }
p.subtitle { text-align: center; color: #6b7280; font-size: 1.1rem; }
"""

with gr.Blocks(css=custom_css, title="Drone Vision AI") as demo:
    gr.Markdown("# 🚁 DroneVision AI")
    gr.Markdown("<p class='subtitle'>Advanced Semantic Segmentation & Optimal Landing Zone Detection via DeepLabV3+</p>")
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload Drone Image", type="numpy")
            submit_btn = gr.Button("Analyze Terrain", variant="primary")
            
            gr.Markdown("""
            ### Legend
            * **Green Outline**: Largest contiguous safe landing area
            * **Blue Dot**: Safest landing centroid
            """)
            
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.TabItem("Semantic Segmentation"):
                    output_semantic = gr.Image(label="Class Mask", elem_classes="output-image")
                with gr.TabItem("Landing Zone"):
                    output_landing = gr.Image(label="Optimal Landing Zone", elem_classes="output-image")
    
    submit_btn.click(
        fn=predict_landing_zone,
        inputs=input_image,
        outputs=[output_semantic, output_landing]
    )

if __name__ == "__main__":
    demo.launch(share=False)
