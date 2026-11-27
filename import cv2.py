import cv2
import numpy as np
import base64
import tempfile
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

# Initialize the Assistant Server
app = FastAPI()

# Allow your React website to talk to this Python script
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_center_blur_score(image):
    """
    Calculates sharpness ONLY on the center of the image.
    This ignores the black plastic ring of the otoscope.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Crop to the center 50%
    center_roi = gray[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
    
    # Laplacian Variance: Higher number = Sharper Image
    return cv2.Laplacian(center_roi, cv2.CV_64F).var()

@app.post("/extract_frames/")
async def extract_frames(video: UploadFile = File(...)):
    """
    Takes the video from React, splits it into 5 time chunks, 
    finds the sharpest frame in each chunk, and returns them.
    """
    # 1. Save the video from React temporarily
    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.write(await video.read())
    temp_video.close()

    cap = cv2.VideoCapture(temp_video.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    NUM_OUTPUT_FRAMES = 5
    chunk_size = max(1, total_frames // NUM_OUTPUT_FRAMES)
    
    best_frames_base64 = []

    # 2. Go through the 5 sections of the video
    for chunk_idx in range(NUM_OUTPUT_FRAMES):
        start_frame = chunk_idx * chunk_size
        end_frame = start_frame + chunk_size
        
        # Check a few frames within this section
        step = max(1, chunk_size // 5) 
        
        best_score = -1.0
        best_frame_data = None
        
        # 3. Find the sharpest frame using Laplacian math
        for f_idx in range(start_frame, end_frame, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            
            if ret:
                score = get_center_blur_score(frame)
                if score > best_score:
                    best_score = score
                    # Resize to 224x224 for the AI
                    best_frame_data = cv2.resize(frame, (224, 224))
        
        # 4. Convert the sharpest frame to Base64 to send to React
        if best_frame_data is not None:
            _, buffer = cv2.imencode('.jpg', best_frame_data, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            b64_str = base64.b64encode(buffer).decode('utf-8')
            best_frames_base64.append(f"data:image/jpeg;base64,{b64_str}")

    # Clean up
    cap.release()
    os.unlink(temp_video.name) 
    
    # 5. Send the 5 pictures back to the React app!
    return {"status": "success", "sharpest_frames": best_frames_base64}