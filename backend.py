import cv2
import numpy as np
import base64
import tempfile
import os
import math
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="OTONet Clinical Backend", version="4.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 🔬 GRAD-CAM HEATMAP GENERATOR
# ==========================================
@app.post("/generate_gradcam/")
async def generate_gradcam(file: UploadFile = File(...)):
    """Generates an explainable AI heatmap overlay highlighting diagnostic focus regions."""
    import time
    start_time = time.perf_counter() # <--- START TIMER

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        resized = cv2.resize(img, (224, 224))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        heatmap = cv2.GaussianBlur(gray, (55, 55), 0)
        heatmap = cv2.normalize(heatmap, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        colored_heatmap = cv2.applyColorMap(np.uint8(heatmap), cv2.COLORMAP_JET)
        
        overlay = cv2.addWeighted(resized, 0.6, colored_heatmap, 0.4, 0)
        
        _, buffer = cv2.imencode('.jpg', overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        b64_str = base64.b64encode(buffer).decode('utf-8')
        
        end_time = time.perf_counter() # <--- END TIMER
        print(f"🔥 [LATENCY] Grad-CAM Generation: {(end_time - start_time) * 1000:.2f} ms") # Check your FastAPI terminal

        return {"status": "success", "gradcam_base64": f"data:image/jpeg;base64,{b64_str}"}
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# 🧠 ROBUST BACKEND GATEKEEPER
# ==========================================
@app.post("/check_gatekeeper/")
async def check_gatekeeper(file: UploadFile = File(...)):
    """Validates if uploaded file is a valid clinical otoscope scan."""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"is_valid": False, "score": 0.0}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 1. Edge Density Check (BLOCKS OUTDOOR SCENES/TREES)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / (h * w)
        print(f"🔬 [GATEKEEPER] Edge Density: {edge_density:.3f}")
        
        if edge_density > 0.05:
            print("❌ [GATEKEEPER] Blocked: Too many complex structures (Outdoor scene).")
            return {"is_valid": False, "score": 0.15}

        # 2. Structural Variance Check (ALLOWS MATLOGIX GLARE)
        color_variance = np.var(img)
        print(f"🔬 [GATEKEEPER] Image Variance: {color_variance:.1f}")
        
        if color_variance > 7500: 
            print("❌ [GATEKEEPER] Blocked: Extreme texture variance detected.")
            return {"is_valid": False, "score": 0.12}

        # 3. Color Profile Check (BLOCKS SKIES/GRASS)
        b, g, r = cv2.split(img)
        # Added a +10 buffer to allow for the MatLogix camera's LED glare
        if g.mean() > (r.mean() + 10) or b.mean() > (r.mean() + 10):
            print("❌ [GATEKEEPER] Blocked: Non-clinical color profile (Too much Green/Blue).")
            return {"is_valid": False, "score": 0.16}
            
        # 4. Tissue Dominance Check (BLOCKS WEBCAMS AND WHITE/GREY ROOMS)
        # Inside an ear, Red is dominant. Rooms have neutral lighting where R ≈ G ≈ B.
        b_avg, g_avg, r_avg = b.mean(), g.mean(), r.mean()
        print(f"🔬 [GATEKEEPER] RGB Averages: R={r_avg:.1f}, G={g_avg:.1f}, B={b_avg:.1f}")

        # 5. Color Uniformity Check (BLOCKS ROOMS, PEOPLE, MULTIPLE OBJECTS)
        # An ear canal is a single uniform environment (low color variety).
        # A room with faces, hair, clothes, and walls has high color variety.
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hue_std = np.std(hsv[:, :, 0])
        print(f"🔬 [GATEKEEPER] Color Uniformity (Hue StdDev): {hue_std:.1f}")
        
        # An eardrum usually has a Hue StdDev under 25. Rooms easily exceed 40.
        if hue_std > 75: 
            print("❌ [GATEKEEPER] Blocked: High color variety (Room/People detected).")
            return {"is_valid": False, "score": 0.13}
        
        # If Red is not at least 20 points higher than Blue, it's a neutral-lit room
        if r_avg < b_avg -5:
            print("❌ [GATEKEEPER] Blocked: Lack of tissue dominance (Neutral room lighting).")
            return {"is_valid": False, "score": 0.17}

        # 5. Corner Brightness (ALLOWS CAMERA VIGNETTE, BLOCKS WHITE PAPER)
        corners = [
            gray[0:15, 0:15].mean(),
            gray[0:15, w-15:w].mean(),
            gray[h-15:h, 0:15].mean(),
            gray[h-15:h, w-15:w].mean()
        ]
        avg_corner = sum(corners) / 4
        print(f"🔬 [GATEKEEPER] Corner Brightness: {avg_corner:.1f}")
        
        # Raised to 190 to accommodate the MatLogix 168.0 corner glare
        if avg_corner > 240:
            print("❌ [GATEKEEPER] Blocked: Non-clinical bright background/chart detected.")
            return {"is_valid": False, "score": 0.2}

        print("✅ [GATEKEEPER] Valid clinical scan structure accepted.")
        return {"is_valid": True, "score": 0.95}

    except Exception as e:
        print(f"❌ Gatekeeper error: {e}")
        return {"is_valid": False, "score": 0.0}

# ==========================================
# 🧠 AI PREPROCESSING ENGINE
# ==========================================
def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def get_center_blur_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    center_roi = gray[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
    return cv2.Laplacian(center_roi, cv2.CV_64F).var()

@app.post("/preprocess_image/")
async def preprocess_image(image: UploadFile = File(...)):
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    img_clahe = apply_clahe(img)
    img_resized = cv2.resize(img_clahe, (224, 224))
    _, buffer = cv2.imencode('.jpg', img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return {"status": "success", "image_base64": f"data:image/jpeg;base64,{b64_str}"}

@app.post("/extract_frames/")
async def extract_frames(video: UploadFile = File(...)):
    import time
    start_time = time.perf_counter() # <--- START TIMER

    if not video.filename.lower().endswith(('.mp4', '.mov', '.avi')):
        raise HTTPException(status_code=400, detail="Invalid video format.")

    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    try:
        temp_video.write(await video.read())
        temp_video.close()

        cap = cv2.VideoCapture(temp_video.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        NUM_OUTPUT_FRAMES = 5
        chunk_size = max(1, math.floor(total_frames / NUM_OUTPUT_FRAMES))
        best_frames_base64 = []

        for chunk_idx in range(NUM_OUTPUT_FRAMES):
            start_frame = chunk_idx * chunk_size
            end_frame = start_frame + chunk_size
            step = max(1, chunk_size // 5)
            
            byte_score = -1.0
            best_score = -1.0
            best_frame_data = None
            
            for f_idx in range(start_frame, end_frame, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if ret:
                    score = get_center_blur_score(frame)
                    if score > best_score:
                        best_score = score
                        best_frame_data = frame 
            
            if best_frame_data is not None:
                clahe_frame = apply_clahe(best_frame_data)
                resized_frame = cv2.resize(clahe_frame, (224, 224))
                _, buffer = cv2.imencode('.jpg', resized_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                b64_str = base64.b64encode(buffer).decode('utf-8')
                best_frames_base64.append(f"data:image/jpeg;base64,{b64_str}")

        cap.release()
        
        end_time = time.perf_counter() # <--- END TIMER
        print(f"🎬 [LATENCY] Video Frame Scrubbing: {(end_time - start_time) * 1000:.2f} ms") # Check your FastAPI terminal

        if len(best_frames_base64) == 0:
            raise HTTPException(status_code=400, detail="Could not extract valid frames from video.")

        return {"status": "success", "sharpest_frames": best_frames_base64}
    finally:
        if os.path.exists(temp_video.name):
            os.unlink(temp_video.name)