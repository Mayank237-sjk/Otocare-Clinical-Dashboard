# OTOCARE: Web-Based AI Otoscope — Accessible Ear Screening

OTOCARE is a privacy-focused, web-based, AI-assisted ear screening and triage support system built as an offline-capable Progressive Web App (PWA) with local backend microservices. It accepts image uploads, video uploads, and live USB otoscope feeds, running neural network inference directly on the user's device via TensorFlow.js so patient images stay local and screening works offline.

## Key Features

- **On-Device Edge AI Inference:** Runs a Triple-Ensemble of **MobileNetV2**, **DenseNet121**, and a **Custom 4-Block OTONet CNN** directly in the browser via TensorFlow.js (WebGPU / WebGL acceleration with WASM fallback), keeping patient media off external cloud servers.
- **Multi-Input & Sharp-Frame Selection:** Supports static images, recorded videos, and live USB otoscope feeds. For videos, a local Python FastAPI service uses Laplacian variance filtering to extract the sharpest diagnostic frames.
- **Two-Tiered Security Gatekeeper:** Combines OpenCV checks with a 2-class CNN (`Backend_Gatekeeper.keras`) to filter out non-ear images and poor captures before diagnosis.
- **Image Preprocessing Pipeline:** Applies **Telea inpainting** for glare removal, bilateral denoising, **CLAHE** contrast enhancement, gamma correction, and dynamic padding.
- **5-Class Classification & Explainability:** Separates five conditions (**Normal**, **AOM**, **CSOM**, **Earwax**, and **Myringosclerosis**), refines predictions using Bayesian symptom weighting (pain, fever, discharge, blockage) and temperature scaling, and generates **Grad-CAM** heatmaps with triage guidance.
- **Offline-Capable PWA:** Uses React and Service Worker v3 (`public/sw.js`, cache namespace `otonet-workstation-v3`) with parallel pre-caching and Stale-While-Revalidate weight caching, while dynamically bypassing cache for local FastAPI port 8000 endpoints (`/check_gatekeeper`, `/generate_gradcam`, `/extract_frames`, `/preprocess_image`).

## System Architecture

- **Frontend & PWA Client:** React web application (`src/`) with Service Worker v3 (`public/sw.js`) for offline caching, media capture, clinical symptom input, and Grad-CAM / triage visualization.
- **Browser Edge AI Engine:** TensorFlow.js models (`public/models/`) executed on-device with equal-weight probability soft voting across MobileNetV2, DenseNet121, and Custom OTONet.
- **Local Backend Microservice:** Python FastAPI server (`backend.py`) handling video frame extraction, gatekeeper validation, OpenCV preprocessing, and Grad-CAM generation.

## Project Structure

    Otocare-Clinical-Dashboard/
    ├── public/
    │   ├── models/                 # Browser-ready TensorFlow.js models and weight shards
    │   └── sw.js                   # Service Worker v3 offline caching and FastAPI bypass
    ├── src/
    │   ├── App.js                  # Main React application and clinical workstation UI
    │   ├── App.css                 # Application styling
    │   └── index.js                # React entry point and Service Worker registration
    ├── Training/
    │   └── Model_training.ipynb    # Model training and evaluation notebook
    ├── backend.py                  # Python FastAPI microservice
    ├── Backend_Gatekeeper.keras    # 2-class ear / not-ear gatekeeper model
    ├── fix_models.js               # Model configuration helper script
    ├── package.json                # React dependencies and scripts
    └── README.md

## Setup & Installation

### 1. Clone the Repository

    git clone https://github.com/Mayank237-sjk/Otocare-Clinical-Dashboard.git
    cd Otocare-Clinical-Dashboard

### 2. Backend Setup (Python / FastAPI)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install fastapi uvicorn opencv-python numpy tensorflow
    uvicorn backend:app --reload --host 0.0.0.0 --port 8000

### 3. Frontend Setup (React)

    npm install
    npm start

## Model & Performance Summary

- **Dataset:** 4,518 consolidated otoscopy images across 5 classes (80/10/10 train/validation/test split).
- **Custom OTONet Architecture:** Four Conv2D blocks (32, 64, 128, 256 filters, 3x3) with batch normalization and 2x2 pooling, followed by Dense 128, 0.5 dropout, and a 5-way softmax layer.
- **Test Performance:** **97.15% test accuracy** (443 of 456 test images classified correctly) and **0.97 macro F1 score**.

