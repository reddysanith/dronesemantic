import io
import base64
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import numpy as np

# Import the refactored inference logic
# Make sure the model weighting and structure matches `inference.py`
from inference import predict_image

app = FastAPI(title="Drone Semantic Segmentation API")

# Mount static files (will be created in next step)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "Invalid file type. Please upload an image."})
    
    try:
        # Read uploaded file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Run inference logic
        color_mask_arr, landing_result_arr = predict_image(image)
        
        # Convert numpy arrays back to PIL images
        color_mask_img = Image.fromarray(color_mask_arr)
        landing_result_img = Image.fromarray(landing_result_arr)
        
        # Helper to convert image to base64
        def img_to_b64(img, format="PNG"):
            buffered = io.BytesIO()
            img.save(buffered, format=format)
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return f"data:image/{format.lower()};base64,{img_str}"
        
        # Original image
        original_b64 = img_to_b64(image, format="JPEG")
        # Semantic mask
        semantic_b64 = img_to_b64(color_mask_img)
        # Landing prediction
        landing_b64 = img_to_b64(landing_result_img)

        return JSONResponse(content={
            "original": original_b64,
            "semantic": semantic_b64,
            "landing": landing_b64
        })

    except Exception as e:
        print(f"Error processing image: {e}")
        return JSONResponse(status_code=500, content={"error": "An error occurred during inference."})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
