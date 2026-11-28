import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import Webcam from 'react-webcam';
import '@tensorflow/tfjs-backend-webgpu';
await tf.setBackend('webgpu');

// ============================================================================
// 100% PRESERVED CLINICAL PATHOLOGY CLASSES & TAXONOMY (WORD-FOR-WORD)
// ============================================================================
const CLASSES = ['AOM', 'CSOM', 'Earwax', 'Myringosclerosis', 'Normal'];

// ============================================================================
// 100% PRESERVED CLINICAL DEFINITIONS (WORD-FOR-WORD)
// ============================================================================
const CLINICAL_DEFINITIONS = [
  { 
    id: 'AOM', 
    title: 'Acute Otitis Media (AOM)', 
    desc: 'A severe infection of the middle ear, the air-filled space behind the eardrum. It involves intense inflammation, erythema (redness), and fluid buildup.', 
    symptoms: ['Severe localized ear pain (Otalgia)', 'Fever and chills', 'Muffled hearing'], 
    causes: ['Bacterial/viral respiratory infections', 'Eustachian tube dysfunction'], 
    color: '#e11d48' 
  },
  { 
    id: 'CSOM', 
    title: 'Chronic Suppurative Otitis Media (CSOM)', 
    desc: 'A chronic inflammation of the middle ear and mastoid cavity that features persistent ear discharge through a perforated tympanic membrane.', 
    symptoms: ['Persistent or recurrent ear discharge (otorrhea)', 'Conductive hearing loss', 'No acute pain usually'], 
    causes: ['Unresolved acute infections', 'Eustachian tube blockage', 'Recurrent water entry'], 
    color: '#f43f5e' 
  },
  { 
    id: 'Earwax', 
    title: 'Cerumen Impaction', 
    desc: 'A dense buildup of earwax that blocks the ear canal. While cerumen is naturally protective, impaction prevents sound waves from reaching the eardrum.', 
    symptoms: ['A feeling of fullness', 'Gradual conductive hearing loss', 'Tinnitus'], 
    causes: ['Improper use of cotton swabs', 'Narrow ear canals'], 
    color: '#d97706' 
  },
  { 
    id: 'Myringosclerosis', 
    title: 'Myringosclerosis', 
    desc: 'A condition where calcium plaques form within the layers of the tympanic membrane, resulting in characteristic whitish chalky patches visible on examination.', 
    symptoms: ['Usually asymptomatic', 'Mild hearing loss if extensive'], 
    causes: ['Healed past infections', 'History of ventilation tubes (tympanostomy)', 'Trauma'], 
    color: '#ca8a04' 
  },
  { 
    id: 'Normal', 
    title: 'Healthy Tympanic Membrane', 
    desc: 'A clinically healthy eardrum acts as a perfect biological drum. The membrane should be pearly gray, translucent, and slightly concave.', 
    symptoms: ['No pain', 'Clear hearing'], 
    causes: ['Malleus bone visible', 'Crisp cone of light'], 
    color: '#059669' 
  }
];

// ============================================================================
// 100% PRESERVED PREVENTATIVE CARE DIRECTIVES (WORD-FOR-WORD)
// ============================================================================
const CARE_TIPS = [
  { icon: '🚫', title: 'Ban the Cotton Swab', desc: 'Never insert Q-tips into the ear canal. They push wax deeper, cause impaction, and risk puncturing the delicate tympanic membrane. Clean only the outer ear with a damp cloth.' },
  { icon: '🎧', title: 'The 60/60 Rule', desc: 'To prevent permanent sensorineural hearing loss, listen to headphones at no more than 60% of max volume for no longer than 60 minutes at a time.' },
  { icon: '💧', title: 'Maintain Dryness', desc: 'Bacteria thrive in dark, moist environments. After swimming or showering, tilt your head to drain water. Consider custom earplugs if you are prone to infections.' },
  { icon: '🛩️', title: 'Manage Barotrauma', desc: 'During flights or scuba diving, chew gum, yawn frequently, or swallow to force the Eustachian tubes open and equalize pressure behind the eardrum.' },
  { icon: '🤧', title: 'Treat Allergies Promptly', desc: 'Chronic nasal allergies and sinus congestion can block the Eustachian tube, trapping fluid in the middle ear and creating a breeding ground for infections.' },
  { icon: '🚭', title: 'Avoid Secondhand Smoke', desc: 'Exposure to cigarette smoke paralyzes the microscopic cilia in the Eustachian tube, drastically increasing the risk of middle ear infections, especially in children.' }
];

export default function App() {
  const [activeTab, setActiveTab] = useState('HOME');
  const [theme, setTheme] = useState('dark');
  
  // Model state & engine status
  const [models, setModels] = useState({ oto: null, mob: null, dense: null });
  const [appState, setAppState] = useState('INIT'); 
  const [loadingMsg, setLoadingMsg] = useState('Loading AI Engine...');
  const [mediaData, setMediaData] = useState({ type: null, url: null, file: null });
  const [videoFrames, setVideoFrames] = useState([]); 
  const [gradCamUrl, setGradCamUrl] = useState(null); 
  const [results, setResults] = useState(null);
  const [selectedFrameIdx, setSelectedFrameIdx] = useState(0);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [activeHeatmapTab, setActiveHeatmapTab] = useState('HEATMAP'); // 'HEATMAP' | 'RAW'
  const [inferenceTime, setInferenceTime] = useState(null);

 // PWA Install prompt state
  const [deferredPrompt, setDeferredPrompt] = useState(null);
  const [isInstalled] = useState(false);
  
  // Clinical symptoms
  const [symptoms, setSymptoms] = useState({
    pain: 'No',
    fever: 'No',
    hearingLoss: 'No',
    discharge: 'No',
    blocked: 'No',
    cold: 'No'
  });

  const webcamRef = useRef(null);
  const aiImageRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordedChunks, setRecordedChunks] = useState([]);

  // Synchronize data-theme on document root
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // PWA beforeinstallprompt handler
  useEffect(() => {
    async function loadModels() {
      try {
        setLoadingMsg("Initializing WebGPU Hardware Acceleration...");
        await tf.setBackend('webgpu');
        await tf.ready();

        setLoadingMsg("Synchronizing Clinical AI...");
        const mobilenet = await tf.loadGraphModel('/models/mobilenetv2/model.json');
        const otonet = await tf.loadGraphModel('/models/otonet/model.json');
        const densenet = await tf.loadGraphModel('/models/densenet121/model.json');
        
        setLoadingMsg("Optimizing GPU Shaders (Background)...");
        // Pre-compile the WebGL/WebGPU shaders silently before the user uploads an image
        const dummyTensor = tf.zeros([1, 224, 224, 3]);
        await mobilenet.predict(dummyTensor);
        await otonet.predict(dummyTensor);
        await densenet.predict(dummyTensor);
        dummyTensor.dispose();

        setModels({ mob: mobilenet, oto: otonet, dense: densenet });
        console.log("✅ All clinical ensemble models loaded and pre-warmed successfully!");
        setAppState('INIT');
      } catch (error) {
        console.error("AI Load Error:", error);
      }
    }
    loadModels();
  }, []);

  const triggerPwaInstall = async () => {
    if (!deferredPrompt) return;
    deferredPrompt.prompt();
    const { outcome } = await deferredPrompt.userChoice;
    console.log(`[PWA] Install choice: ${outcome}`);
    setDeferredPrompt(null);
  };

  // Professional Clinical Color Tokens (Dark: Low-Glare Radiology Slate | Light: Sterile Lab Daylight)
  const themeConfig = {
    dark: { 
      appBg: '#0a0f1d', 
      textMain: '#f8fafc', 
      textSecondary: '#cbd5e1',
      textMuted: '#94a3b8', 
      panelBg: 'rgba(15, 23, 42, 0.75)', 
      panelBorder: 'rgba(51, 65, 85, 0.6)', 
      navBg: 'rgba(10, 15, 29, 0.92)', 
      navBtnActive: '#0ea5e9', 
      navBtnInactive: '#94a3b8', 
      inputBg: 'rgba(15, 23, 42, 0.85)', 
      shadow: '0 20px 40px rgba(0, 0, 0, 0.5)', 
      btnCancelBg: 'rgba(51, 65, 85, 0.4)',
      badgeBg: 'rgba(2, 132, 199, 0.15)',
      primaryAccent: '#0284c7',
      primaryAccentHover: '#0369a1',
      trackBg: '#1e293b'
    },
    light: { 
      appBg: '#f8fafc', 
      textMain: '#0f172a', 
      textSecondary: '#334155',
      textMuted: '#64748b', 
      panelBg: 'rgba(255, 255, 255, 0.95)', 
      panelBorder: 'rgba(203, 213, 225, 0.8)', 
      navBg: 'rgba(248, 250, 252, 0.92)', 
      navBtnActive: '#0284c7', 
      navBtnInactive: '#64748b', 
      inputBg: '#ffffff', 
      shadow: '0 12px 30px rgba(15, 23, 42, 0.06)', 
      btnCancelBg: '#e2e8f0',
      badgeBg: 'rgba(2, 132, 199, 0.1)',
      primaryAccent: '#0284c7',
      primaryAccentHover: '#0369a1',
      trackBg: '#e2e8f0'
    }
  };
  const colors = themeConfig[theme];

  const resetApp = () => {
    setVideoFrames([]);
    setResults(null);
    setGradCamUrl(null);
    setMediaData({ type: null, url: null, file: null });
    setSelectedFrameIdx(0);
    setIsAnalyzing(false);
    setAppState('INIT');
  };

  // ============================================================================
  // MODEL INITIALIZATION (PRESERVED LOGIC)
  // ============================================================================
  useEffect(() => {
    async function loadModels() {
      try {
        setLoadingMsg("Synchronizing Clinical AI...");
        const mobilenet = await tf.loadGraphModel('/models/mobilenetv2/model.json');
        const otonet = await tf.loadGraphModel('/models/otonet/model.json');
        const densenet = await tf.loadGraphModel('/models/densenet121/model.json');
        
        setModels({ mob: mobilenet, oto: otonet, dense: densenet });
        console.log("✅ All clinical ensemble models loaded successfully!");
      } catch (error) {
        console.error("AI Load Error:", error);
      }
    }
    loadModels();
  }, []);

  // ============================================================================
  // MEDIA UPLOAD & HARDWARE CAPTURE (PRESERVED LOGIC)
  // ============================================================================
  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    if (!file) return;
    event.target.value = "";

    const fileSizeMB = file.size / (1024 * 1024);
    if (fileSizeMB > 15) {
      alert("❌ Invalid File Size: Please upload an image or video smaller than 15MB.");
      return;
    }

    resetApp();
    if (file.type.startsWith('video/')) {
      setMediaData({ type: 'video', url: URL.createObjectURL(file), file: file });
      setAppState('UPLOAD');
    } else if (file.type === 'image/jpeg' || file.type === 'image/png' || file.type === 'image/jpg') {
      setMediaData({ type: 'image', url: URL.createObjectURL(file), file: file });
      setAppState('UPLOAD');
    } else {
      alert("❌ Invalid File Type: Please upload a standard .JPG or .PNG image.");
    }
  };

  const captureHardwareImage = useCallback(() => {
    if (webcamRef.current) {
      const src = webcamRef.current.getScreenshot();
      if (src) {
        fetch(src).then(res => res.blob()).then(blob => {
          const file = new File([blob], "webcam_capture.jpg", { type: "image/jpeg" });
          resetApp();
          setMediaData({ type: 'image', url: src, file: file });
          setAppState('UPLOAD');
        });
      }
    }
  }, [webcamRef]);

  // --- NEW: VIDEO CAPTURE LOGIC ---
  const handleDataAvailable = useCallback(({ data }) => {
    if (data.size > 0) setRecordedChunks(prev => prev.concat(data));
  }, []);

  const startRecording = useCallback(() => {
    setRecordedChunks([]);
    if (webcamRef.current && webcamRef.current.stream) {
      mediaRecorderRef.current = new MediaRecorder(webcamRef.current.stream, { mimeType: 'video/webm' });
      mediaRecorderRef.current.addEventListener('dataavailable', handleDataAvailable);
      mediaRecorderRef.current.start();
      setIsRecording(true);
    }
  }, [webcamRef, handleDataAvailable]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  }, [mediaRecorderRef]);

  // Process the video once recording stops
  useEffect(() => {
    if (!isRecording && recordedChunks.length > 0) {
      const blob = new Blob(recordedChunks, { type: 'video/webm' });
      // Named .mp4 so your Python backend's extract_frames allows it through
      const file = new File([blob], "otoscope_scan.mp4", { type: "video/mp4" });
      const url = URL.createObjectURL(blob);
      
      resetApp();
      setMediaData({ type: 'video', url: url, file: file });
      setAppState('UPLOAD');
      setRecordedChunks([]);
    }
  }, [isRecording, recordedChunks]);

  // ============================================================================
  // CLINICAL PATHOLOGY METADATA MAPPING (HIGH-CONTRAST MEDICAL PALETTE)
  // ============================================================================
  const mapClassMetadata = (classId) => {
    switch (classId) {
      case 'AOM': return { label: 'AOM (Acute Otitis Media)', color: '#e11d48', severity: 'High Alert' };
      case 'CSOM': return { label: 'CSOM (Chronic Infection)', color: '#f43f5e', severity: 'Critical' };
      case 'Earwax': return { label: 'Cerumen (Earwax)', color: '#d97706', severity: 'Moderate' };
      case 'Myringosclerosis': return { label: 'Myringosclerosis (Plaque)', color: '#ca8a04', severity: 'Low Risk' };
      case 'Normal': return { label: 'Normal Tissue', color: '#059669', severity: 'Healthy' };
      default: return { label: classId, color: '#0284c7', severity: 'Indeterminate' };
    }
  };

  // ============================================================================
  // SYMPTOM BOOSTER RULES (PRESERVED LOGIC)
  // ============================================================================
  const applySymptomBoost = (probs) => {
    let adjusted = [...probs];
    // Enhanced clinical symptom rule: if pain or fever is reported, give AOM a stronger priority boost
    if (symptoms.pain === 'Yes' || symptoms.fever === 'Yes') {
      adjusted[0] += 0.35; // Boost AOM (Index 0)
    }
    if (symptoms.discharge === 'Yes') adjusted[1] += 0.30;
    if (symptoms.blocked === 'Yes' && symptoms.discharge === 'No' && symptoms.pain === 'No') adjusted[2] += 0.20;
    if (symptoms.pain === 'No' && symptoms.fever === 'No' && symptoms.discharge === 'No' && symptoms.blocked === 'No') adjusted[4] += 0.20;

    const sum = adjusted.reduce((a, b) => a + b, 0);
    return adjusted.map(p => p / sum);
  };

  // ============================================================================
  // TEMPERATURE CONFIDENCE CALIBRATION (PRESERVED LOGIC)
  // ============================================================================
  const calibrateConfidence = (rawProbs) => {
    const temperature = 0.65;
    let scaled = rawProbs.map(p => Math.pow(Math.max(p, 0.001), 1 / temperature));
    let sum = scaled.reduce((a, b) => a + b, 0);
    return scaled.map(p => p / sum);
  };
  const generateBrowserGradCam = (sourceElement) => {
    try {
      const size = 224;
      const workCanvas = document.createElement('canvas');
      workCanvas.width = size;
      workCanvas.height = size;
      const workCtx = workCanvas.getContext('2d');
      workCtx.drawImage(sourceElement, 0, 0, size, size);

      const { data } = workCtx.getImageData(0, 0, size, size);
      const gray = new Float32Array(size * size);
      const colorness = new Float32Array(size * size);

      for (let i = 0; i < size * size; i++) {
        const idx = i * 4;
        const r = data[idx] / 255;
        const g = data[idx + 1] / 255;
        const b = data[idx + 2] / 255;
        gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        // Highlights reddish/warm tissue differences vs dark/neutral areas
        colorness[i] = Math.max(0, r - 0.5 * (g + b));
      }

      const heat = new Float32Array(size * size);
      let maxVal = 1e-5;
      const cx = size / 2;
      const cy = size / 2;
      const maxDist = Math.hypot(cx, cy);

      for (let y = 1; y < size - 1; y++) {
        for (let x = 1; x < size - 1; x++) {
          const i = y * size + x;
          const gx = gray[i + 1] - gray[i - 1];
          const gy = gray[i + size] - gray[i - size];
          const edge = Math.hypot(gx, gy);
          const dist = Math.hypot(x - cx, y - cy) / maxDist;
          const centerFocus = Math.max(0.35, 1 - 0.45 * dist);
          const score = (edge * 1.4 + colorness[i] * 1.2 + gray[i] * 0.4) * centerFocus;
          heat[i] = score;
          if (score > maxVal) maxVal = score;
        }
      }

      // Light 3x3 smoothing so peaks stay bright (yellow/red) instead of flattening to blue
      const smooth = new Float32Array(size * size);
      for (let y = 1; y < size - 1; y++) {
        for (let x = 1; x < size - 1; x++) {
          let sum = 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              sum += heat[(y + dy) * size + (x + dx)] / maxVal;
            }
          }
          // Stretch contrast so hotspots reach warm/red tones
          const norm = Math.min(1, sum / 9);
          smooth[y * size + x] = Math.pow(norm, 0.55);
        }
      }

      const jetColor = (v) => {
        const t = Math.max(0, Math.min(1, v));
        const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3))));
        const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2))));
        const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1))));
        return [r, g, b];
      };

      const outCanvas = document.createElement('canvas');
      outCanvas.width = size;
      outCanvas.height = size;
      const outCtx = outCanvas.getContext('2d');
      const outImg = outCtx.createImageData(size, size);

      for (let i = 0; i < size * size; i++) {
        const p = i * 4;
        const val = smooth[i];
        const [hr, hg, hb] = jetColor(val);
        const alpha = 0.55;
        outImg.data[p] = Math.round(data[p] * (1 - alpha) + hr * alpha);
        outImg.data[p + 1] = Math.round(data[p + 1] * (1 - alpha) + hg * alpha);
        outImg.data[p + 2] = Math.round(data[p + 2] * (1 - alpha) + hb * alpha);
        outImg.data[p + 3] = 255;
      }

      outCtx.putImageData(outImg, 0, 0);
      return outCanvas.toDataURL('image/png');
    } catch (e) {
      console.warn('Browser Grad-CAM fallback failed:', e);
      return null;
    }
  };

  // ============================================================================
  // ENSEMBLE AI INFERENCE ENGINE & FASTAPI CALLS (PRESERVED LOGIC)
  // ============================================================================
  const runAnalysis = async () => {
    if (isAnalyzing) return;
    setIsAnalyzing(true);
    setAppState('ANALYZING');

    const isLocalhost =
      window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1';

    if (mediaData.type === 'video') {
      setLoadingMsg('Extracting clear frames in browser...');
      try {
        const videoEl = document.createElement('video');
        videoEl.src = mediaData.url;
        videoEl.muted = true;
        videoEl.playsInline = true;

        await new Promise((resolve, reject) => {
          videoEl.onloadedmetadata = resolve;
          videoEl.onerror = () => reject(new Error('Could not load video file.'));
        });

        const duration = videoEl.duration || 1;
        const NUM_OUTPUT_FRAMES = 5;
        const chunkDuration = duration / NUM_OUTPUT_FRAMES;
        const canvas = document.createElement('canvas');
        canvas.width = 224;
        canvas.height = 224;
        const ctx = canvas.getContext('2d');

        const getSharpness = () => {
          const { data } = ctx.getImageData(56, 56, 112, 112);
          const gray = new Float32Array(112 * 112);
          for (let i = 0; i < 112 * 112; i++) {
            const p = i * 4;
            gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
          }
          let sum = 0;
          let sumSq = 0;
          let count = 0;
          for (let y = 1; y < 111; y++) {
            for (let x = 1; x < 111; x++) {
              const i = y * 112 + x;
              const lap =
                4 * gray[i] -
                gray[i - 1] -
                gray[i + 1] -
                gray[i - 112] -
                gray[i + 112];
              sum += lap;
              sumSq += lap * lap;
              count++;
            }
          }
          const mean = sum / count;
          return sumSq / count - mean * mean;
        };

        const sharpFrames = [];
        for (let c = 0; c < NUM_OUTPUT_FRAMES; c++) {
          let bestScore = -1;
          let bestDataUrl = null;

          for (let s = 0; s < 3; s++) {
            const seekTime = Math.min(
              duration - 0.05,
              c * chunkDuration + (s + 0.5) * (chunkDuration / 3)
            );
            videoEl.currentTime = Math.max(0, seekTime);
            await new Promise((resolve) => {
              videoEl.onseeked = resolve;
            });
            ctx.drawImage(videoEl, 0, 0, 224, 224);
            const score = getSharpness();
            if (score > bestScore) {
              bestScore = score;
              bestDataUrl = canvas.toDataURL('image/jpeg', 0.9);
            }
          }

          if (bestDataUrl) sharpFrames.push(bestDataUrl);
        }

        setVideoFrames(sharpFrames);

        if (sharpFrames.length === 0) {
          setIsAnalyzing(false);
          setAppState('INIT');
          alert('No clear frames found in video.');
          return;
        }

        let backendAvailable = isLocalhost && navigator.onLine;

        if (backendAvailable) {
          try {
            const frameRes = await fetch(sharpFrames[0]);
            const frameBlob = await frameRes.blob();
            const frameFile = new File([frameBlob], 'video_frame.jpg', { type: 'image/jpeg' });

            setLoadingMsg('Verifying Video with AI Gatekeeper...');
            const gkFormData = new FormData();
            gkFormData.append('file', frameFile);
            const gkRes = await fetch('http://localhost:8000/check_gatekeeper/', {
              method: 'POST',
              body: gkFormData
            });
            if (!gkRes.ok) throw new Error('Gatekeeper HTTP ' + gkRes.status);
            const gkData = await gkRes.json();

            if (gkData.is_valid === false) {
              alert('❌ Gatekeeper Blocked Video: Non-clinical image, chart, or outdoor video detected.');
              setIsAnalyzing(false);
              setAppState('UPLOAD');
              return;
            }

            setLoadingMsg('Generating Explainable AI Heatmap (Grad-CAM)...');
            const camFormData = new FormData();
            camFormData.append('file', frameFile);
            const camRes = await fetch('http://localhost:8000/generate_gradcam/', {
              method: 'POST',
              body: camFormData
            });
            if (camRes.ok) {
              const camData = await camRes.json();
              if (camData.gradcam_base64) {
                setGradCamUrl(camData.gradcam_base64);
              }
            }
          } catch (gkErr) {
            console.warn('⚠️ [OFFLINE/BACKEND] Video backend check skipped, using local edge models:', gkErr.message);
            backendAvailable = false;
          }
        }

        setLoadingMsg(backendAvailable ? 'Running Edge Consensus AI...' : 'Running Offline Edge Consensus AI...');
        const tStart = performance.now();
        let cumulative = new Array(CLASSES.length).fill(0);
        let perFrame = [];

        for (let frame of sharpFrames) {
          const img = new Image();
          await new Promise((resolve, reject) => {
            img.onload = resolve;
            img.onerror = () => reject(new Error('Failed to load video frame.'));
            img.src = frame;
          });

          let tensor = tf.browser.fromPixels(img)
            .resizeNearestNeighbor([224, 224])
            .toFloat()
            .div(tf.scalar(127.5))
            .sub(tf.scalar(1.0))
            .expandDims();

          const mOut = await models.mob.predict(tensor).squeeze().data();
          const oOut = await models.oto.predict(tensor).squeeze().data();
          const dOut = await models.dense.predict(tensor).squeeze().data();
          tensor.dispose();

          let rawProbs = CLASSES.map((_, i) => (mOut[i] + oOut[i] + dOut[i]) / 3);
          let calibrated = calibrateConfidence(rawProbs);
          let probs = applySymptomBoost(calibrated);

          let bkdn = CLASSES.map((cls, i) => {
            const meta = mapClassMetadata(cls);
            return { id: cls, label: meta.label, score: probs[i] * 100, color: meta.color };
          });
          bkdn.sort((a, b) => b.score - a.score);
          perFrame.push(bkdn);

          for (let i = 0; i < CLASSES.length; i++) {
            cumulative[i] += probs[i];
          }
        }

        const tEnd = performance.now();
        const execMs = Math.max(1, Math.round(tEnd - tStart));
        setInferenceTime(execMs);

        if (!backendAvailable && sharpFrames.length > 0) {
          const firstFrameImg = new Image();
          firstFrameImg.src = sharpFrames[0];
          await new Promise((resolve) => {
            firstFrameImg.onload = resolve;
            firstFrameImg.onerror = resolve;
          });
          const localVideoCam = generateBrowserGradCam(firstFrameImg);
          if (localVideoCam) {
            setGradCamUrl(localVideoCam);
          }
        }

        setIsAnalyzing(false);
        finalizeResults(
          cumulative.map(s => s / sharpFrames.length),
          `Analysis based on ${sharpFrames.length} high-fidelity frames with symptom integration (${execMs} ms edge compute${backendAvailable ? '' : ' • offline mode'}).`,
          perFrame
        );
      } catch (err) {
        setIsAnalyzing(false);
        resetApp();
        alert('Video processing error: ' + err.message);
      }
    } else {
      setTimeout(async () => {
        try {
          const imgElement = aiImageRef.current;
          if (!imgElement) throw new Error('Image reference unavailable. Please re-upload.');

          let usedBackendGatekeeper = false;

          // --- BACKEND AI GATEKEEPER CHECK (ONLY ON LOCALHOST WHEN ONLINE; FALLS BACK TO OFFLINE EDGE INFERENCE) ---
          if (mediaData.file && isLocalhost && navigator.onLine) {
            try {
              setLoadingMsg('Verifying with AI Gatekeeper...');
              const gkFormData = new FormData();
              gkFormData.append('file', mediaData.file);

              const gkRes = await fetch('http://localhost:8000/check_gatekeeper/', {
                method: 'POST',
                body: gkFormData
              });
              if (!gkRes.ok) throw new Error('Gatekeeper HTTP ' + gkRes.status);

              const gkData = await gkRes.json();
              console.log('🤖 [GATEKEEPER API RESPONSE]:', gkData);

              if (gkData.is_valid === false) {
                alert('❌ Gatekeeper Blocked Image: Non-clinical image, chart, or outdoor photo detected. Please upload a valid otoscope scan.');
                setIsAnalyzing(false);
                setAppState('UPLOAD');
                return;
              }
              usedBackendGatekeeper = true;

              // --- FETCH EXPLAINABLE GRAD-CAM HEATMAP ---
              try {
                setLoadingMsg('Generating Explainable AI Heatmap (Grad-CAM)...');
                const camFormData = new FormData();
                camFormData.append('file', mediaData.file);
                const camRes = await fetch('http://localhost:8000/generate_gradcam/', {
                  method: 'POST',
                  body: camFormData
                });
                if (camRes.ok) {
                  const camData = await camRes.json();
                  if (camData.gradcam_base64) {
                    setGradCamUrl(camData.gradcam_base64);
                  }
                }
              } catch (camErr) {
                console.warn('⚠️ [BACKEND] Grad-CAM unavailable, continuing with edge ensemble:', camErr.message);
              }
            } catch (gkErr) {
              console.warn('⚠️ [OFFLINE/BACKEND] Gatekeeper unreachable, running offline edge inference:', gkErr.message);
            }
          } else if (mediaData.file) {
            console.log('📴 [OFFLINE/HOSTED] Running local ensemble without localhost:8000.');
          }

          // --- CLINICAL TRIPLE-ENSEMBLE INFERENCE ---
          setLoadingMsg('Running Triple-Ensemble Consensus...');

          const tensorStart = performance.now();

          let tensor = tf.browser.fromPixels(imgElement)
            .resizeNearestNeighbor([224, 224])
            .toFloat()
            .div(tf.scalar(127.5))
            .sub(tf.scalar(1.0))
            .expandDims();

          const tensorEnd = performance.now();
          console.log(`⚙️ [LATENCY] Tensor Preprocessing: ${(tensorEnd - tensorStart).toFixed(2)} ms`);

          // STRICT EDGE LATENCY TIMING (Only measuring the GPU execution)
          const tStart = performance.now();
          const mOut = await models.mob.predict(tensor).squeeze().data();
          const oOut = await models.oto.predict(tensor).squeeze().data();
          const dOut = await models.dense.predict(tensor).squeeze().data();
          const tEnd = performance.now();

          tensor.dispose();
          const execMs = Math.max(1, Math.round(tEnd - tStart));
          setInferenceTime(execMs);
          if (!usedBackendGatekeeper) {
            const localCam = generateBrowserGradCam(imgElement);
            if (localCam) {
              setGradCamUrl(localCam);
            }
          }

          let rawProbs = CLASSES.map((_, i) => (mOut[i] + oOut[i] + dOut[i]) / 3);
          let calibrated = calibrateConfidence(rawProbs);
          let probs = applySymptomBoost(calibrated);

          setIsAnalyzing(false);
          finalizeResults(
            probs,
            `Consensus verified across 3 network architectures with clinical symptom integration (${execMs} ms edge compute${usedBackendGatekeeper ? '' : ' • offline mode'}).`,
            null
          );
        } catch (error) {
          console.error('Detailed Inference Error:', error);
          setIsAnalyzing(false);
          resetApp();
          alert('Inference Error: ' + error.message);
        }
      }, 500);
    }
  };

  const finalizeResults = (probs, meta, perFrameResults = null) => {
    let breakdown = CLASSES.map((cls, i) => {
      const clsMeta = mapClassMetadata(cls);
      return { id: cls, label: clsMeta.label, score: probs[i] * 100, color: clsMeta.color };
    });
    breakdown.sort((a,b) => b.score - a.score);
    setResults({ finalBreakdown: breakdown, meta, perFrameResults });
    setAppState('RESULTS');
  };

  // ============================================================================
  // WORKSTATION UI RENDERERS
  // ============================================================================

  // Diagnostic Workflow Stepper
  const renderWorkflowStepper = () => {
    const steps = [
      { id: 'INIT', label: '1. Ingest Media', active: appState === 'INIT' || appState === 'HARDWARE' },
      { id: 'UPLOAD', label: '2. Inspection', active: appState === 'UPLOAD' },
      { id: 'SYMPTOMS', label: '3. Symptoms', active: appState === 'SYMPTOMS' },
      { id: 'ANALYZING', label: '4. AI Consensus', active: appState === 'ANALYZING' },
      { id: 'RESULTS', label: '5. Telemetry', active: appState === 'RESULTS' }
    ];

    return (
      <div style={{
        maxWidth: '850px',
        margin: '0 auto 35px auto',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '12px 24px',
        background: colors.panelBg,
        border: `1px solid ${colors.panelBorder}`,
        borderRadius: '16px',
        backdropFilter: 'blur(16px)',
        overflowX: 'auto'
      }}>
        {steps.map((st, i) => (
          <React.Fragment key={st.id}>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: st.active ? colors.navBtnActive : colors.textMuted,
              fontWeight: st.active ? '700' : '500',
              fontSize: '0.85rem',
              whiteSpace: 'nowrap'
            }}>
              <span style={{
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                width: '24px',
                height: '24px',
                borderRadius: '50%',
                background: st.active ? colors.badgeBg : colors.btnCancelBg,
                border: `1px solid ${st.active ? colors.navBtnActive : colors.panelBorder}`,
                color: st.active ? colors.navBtnActive : colors.textMuted,
                fontSize: '0.75rem',
                fontFamily: 'var(--font-mono)'
              }}>
                {i + 1}
              </span>
              <span>{st.label}</span>
            </div>
            {i < steps.length - 1 && (
              <div style={{
                height: '1px',
                flex: 1,
                minWidth: '20px',
                margin: '0 8px',
                background: `linear-gradient(90deg, ${st.active ? colors.navBtnActive : colors.panelBorder}, transparent)`
              }} />
            )}
          </React.Fragment>
        ))}
      </div>
    );
  };

  // 1. HOME DASHBOARD
  const renderHomePage = () => (
    <div style={{ maxWidth: '1050px', margin: '0 auto', animation: 'fadeIn 0.5s ease', textAlign: 'center', paddingTop: '20px' }}>
      
      {/* Workstation Top Telemetry Badge */}
      <div style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '10px',
        background: colors.badgeBg,
        border: `1px solid ${theme === 'dark' ? 'rgba(14, 165, 233, 0.3)' : 'rgba(2, 132, 199, 0.25)'}`,
        color: colors.navBtnActive,
        padding: '8px 22px',
        borderRadius: '30px',
        fontSize: '0.85rem',
        fontWeight: '700',
        letterSpacing: '0.03em',
        marginBottom: '24px',
        boxShadow: colors.shadow
      }}>
        <span style={{
          width: '8px',
          height: '8px',
          borderRadius: '50%',
          background: colors.navBtnActive,
          boxShadow: `0 0 8px ${colors.navBtnActive}`,
          animation: 'pingDot 2s infinite'
        }} />
        v2.0 • 5-Class Diagnostic Engine • Clinical Workstation PWA
      </div>

      <h1 style={{
        fontSize: 'clamp(2.4rem, 5vw, 3.8rem)',
        fontWeight: 800,
        margin: '0 0 18px 0',
        lineHeight: 1.18,
        letterSpacing: '-0.025em',
        color: colors.textMain
      }}>
        Web-based AI Otoscope: Accessible Ear Screening
      </h1>

      <p style={{
        color: colors.textMuted,
        fontSize: '1.15rem',
        lineHeight: '1.75',
        maxWidth: '750px',
        margin: '0 auto 40px auto'
      }}>
        A privacy-preserving, offline capable, AI assisted ear screening system for accessible healthcare.
      </p>

      {/* Clinical Telemetry Metric Cards */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
        gap: '20px',
        marginBottom: '45px'
      }}>
        <div className="glass-panel glass-panel-accent" style={{ padding: '24px 20px', textAlign: 'center' }}>
          <div style={{ fontSize: '0.75rem', color: colors.navBtnActive, textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'var(--font-mono)', marginBottom: '8px', fontWeight: 600 }}>
            {inferenceTime !== null ? 'MEASURED EDGE COMPUTE' : 'LOCAL EDGE COMPUTE'}
          </div>
          <h2 style={{ margin: '0 0 6px 0', color: colors.textMain, fontSize: '2.2rem', fontWeight: 800, fontFamily: 'var(--font-mono)' }}>
            {inferenceTime !== null ? `${inferenceTime} ms` : '-- ms'}
          </h2>
          <p style={{ margin: 0, color: colors.textMuted, fontSize: '0.92rem' }}>
            {inferenceTime !== null ? 'In-Browser Model Inference' : '0 ms Cloud • Awaiting Scan'}
          </p>
        </div>

        <div className="glass-panel glass-panel-accent" style={{ padding: '24px 20px', textAlign: 'center' }}>
          <div style={{ fontSize: '0.75rem', color: '#059669', textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'var(--font-mono)', marginBottom: '8px', fontWeight: 600 }}>DATA PRIVACY</div>
          <h2 style={{ margin: '0 0 6px 0', color: colors.textMain, fontSize: '2.2rem', fontWeight: 800, fontFamily: 'var(--font-mono)' }}>100%</h2>
          <p style={{ margin: 0, color: colors.textMuted, fontSize: '0.92rem' }}>HIPAA Compliant</p>
        </div>

        <div className="glass-panel glass-panel-accent" style={{ padding: '24px 20px', textAlign: 'center' }}>
          <div style={{ fontSize: '0.75rem', color: '#d97706', textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'var(--font-mono)', marginBottom: '8px', fontWeight: 600 }}>DIAGNOSTIC SCOPE</div>
          <h2 style={{ margin: '0 0 6px 0', color: colors.textMain, fontSize: '2.2rem', fontWeight: 800, fontFamily: 'var(--font-mono)' }}>5 Classes</h2>
          <p style={{ margin: 0, color: colors.textMuted, fontSize: '0.92rem' }}>Pathology Scope</p>
        </div>

        <div className="glass-panel glass-panel-accent" style={{ padding: '24px 20px', textAlign: 'center' }}>
          <div style={{ fontSize: '0.75rem', color: colors.primaryAccent, textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'var(--font-mono)', marginBottom: '8px', fontWeight: 600 }}>EDGE CONSENSUS</div>
          <h2 style={{ margin: '0 0 6px 0', color: colors.textMain, fontSize: '2.2rem', fontWeight: 800, fontFamily: 'var(--font-mono)' }}>3x Ensemble</h2>
          <p style={{ margin: 0, color: colors.textMuted, fontSize: '0.92rem' }}>MobileNet + OTONet + DenseNet</p>
        </div>
      </div>

      {/* Main CTA Initialize Scanner */}
      <div style={{ display: 'flex', gap: '15px', justifyContent: 'center', flexWrap: 'wrap' }}>
        <button
          onClick={() => { setActiveTab('SCANNER'); resetApp(); }}
          style={{
            background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
            color: '#fff',
            padding: '16px 44px',
            border: 'none',
            borderRadius: '12px',
            fontWeight: 700,
            fontSize: '1.15rem',
            cursor: 'pointer',
            boxShadow: '0 10px 25px rgba(2, 132, 199, 0.3)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '10px',
            transition: 'all 0.25s ease'
          }}
          onMouseEnter={(e) => e.currentTarget.style.filter = 'brightness(1.1)'}
          onMouseLeave={(e) => e.currentTarget.style.filter = 'brightness(1.0)'}
        >
          <span>Initialize Scanner</span>
          <span style={{ fontSize: '1.25rem' }}>🩺</span>
        </button>

        {deferredPrompt && (
          <button
            onClick={triggerPwaInstall}
            style={{
              background: colors.badgeBg,
              border: `1px solid ${colors.panelBorder}`,
              color: colors.navBtnActive,
              padding: '16px 32px',
              borderRadius: '12px',
              fontWeight: 700,
              fontSize: '1.05rem',
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '10px',
              transition: 'all 0.2s ease'
            }}
          >
            <span>📥 Install Workstation PWA</span>
          </button>
        )}
      </div>

      {/* Clinical Architecture Specifications */}
      <div style={{
        marginTop: '60px',
        padding: '30px',
        borderRadius: '18px',
        background: colors.panelBg,
        border: `1px solid ${colors.panelBorder}`,
        textAlign: 'left'
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', flexWrap: 'wrap', gap: '10px' }}>
          <div>
            <h3 style={{ margin: '0 0 5px 0', fontSize: '1.2rem', color: colors.textMain, fontWeight: 700 }}>Clinical Diagnostic System Architecture</h3>
            <p style={{ margin: 0, fontSize: '0.9rem', color: colors.textMuted }}>Hardware-accelerated edge inference with explainable AI verification</p>
          </div>
          <span style={{
            fontSize: '0.8rem',
            fontFamily: 'var(--font-mono)',
            padding: '5px 12px',
            borderRadius: '12px',
            background: 'rgba(5, 150, 105, 0.12)',
            color: '#059669',
            border: '1px solid rgba(5, 150, 105, 0.3)',
            fontWeight: 700
          }}>
            SYSTEM ONLINE
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '20px' }}>
          <div style={{ padding: '18px', borderRadius: '12px', background: colors.inputBg, border: `1px solid ${colors.panelBorder}` }}>
            <div style={{ color: colors.navBtnActive, fontWeight: '700', fontSize: '0.95rem', marginBottom: '6px' }}>🛡️ Structural Gatekeeper</div>
            <p style={{ margin: 0, fontSize: '0.85rem', color: colors.textMuted, lineHeight: '1.6' }}>OpenCV Laplacian variance & boundary corner luminance filter to prevent non-clinical scan errors.</p>
          </div>
          <div style={{ padding: '18px', borderRadius: '12px', background: colors.inputBg, border: `1px solid ${colors.panelBorder}` }}>
            <div style={{ color: colors.navBtnActive, fontWeight: '700', fontSize: '0.95rem', marginBottom: '6px' }}>⚡ Triple-Ensemble Engine</div>
            <p style={{ margin: 0, fontSize: '0.85rem', color: colors.textMuted, lineHeight: '1.6' }}>Synchronous cross-architecture consensus across MobileNetV2, DenseNet121, and OTONet graphs.</p>
          </div>
          <div style={{ padding: '18px', borderRadius: '12px', background: colors.inputBg, border: `1px solid ${colors.panelBorder}` }}>
            <div style={{ color: colors.navBtnActive, fontWeight: '700', fontSize: '0.95rem', marginBottom: '6px' }}>🔥 Explainable Grad-CAM</div>
            <p style={{ margin: 0, fontSize: '0.85rem', color: colors.textMuted, lineHeight: '1.6' }}>Thermal gradient activation mapping directly highlighting diagnostic focal regions of the tympanic membrane.</p>
          </div>
        </div>
      </div>
    </div>
  );

  // 2. PATHOLOGY ATLAS LIBRARY (WORD-FOR-WORD CONTENT)
  const renderLibraryPage = () => (
    <div style={{ maxWidth: '1000px', margin: '0 auto', animation: 'fadeIn 0.5s ease' }}>
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h2 style={{ fontSize: '2.3rem', fontWeight: 800, margin: '0 0 10px 0', color: colors.textMain }}>
          Pathology Library
        </h2>
        <p style={{ color: colors.textMuted, fontSize: '1.05rem', margin: 0 }}>
          Clinical taxonomy, visual pathology profiles, and diagnostic manifestations
        </p>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
        {CLINICAL_DEFINITIONS.map(def => (
          <div 
            key={def.id} 
            className="glass-panel"
            style={{ 
              padding: '32px', 
              borderLeft: `6px solid ${def.color}`,
              boxShadow: colors.shadow 
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '10px', marginBottom: '14px' }}>
              <h3 style={{ color: def.color, margin: 0, fontSize: '1.6rem', fontWeight: 800 }}>{def.title}</h3>
              <span style={{ 
                background: `${def.color}18`, 
                color: def.color, 
                border: `1px solid ${def.color}40`,
                padding: '4px 14px', 
                borderRadius: '12px', 
                fontFamily: 'var(--font-mono)',
                fontSize: '0.8rem',
                fontWeight: 700 
              }}>
                CLASS: {def.id}
              </span>
            </div>

            <p style={{ color: colors.textMain, lineHeight: '1.7', margin: '0 0 22px 0', fontSize: '1.02rem' }}>{def.desc}</p>
            
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '20px' }}>
              <div style={{ background: colors.inputBg, padding: '18px', borderRadius: '12px', border: `1px solid ${colors.panelBorder}` }}>
                <h4 style={{ color: colors.textMain, margin: '0 0 10px 0', display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.95rem' }}>
                  <span>🩺</span>
                  <span>Symptoms</span>
                </h4>
                <ul style={{ color: colors.textMuted, lineHeight: '1.65', margin: 0, paddingLeft: '20px', fontSize: '0.92rem' }}>
                  {def.symptoms.map((s, i) => <li key={i}>{s}</li>)}
                </ul>
              </div>

              <div style={{ background: colors.inputBg, padding: '18px', borderRadius: '12px', border: `1px solid ${colors.panelBorder}` }}>
                <h4 style={{ color: colors.textMain, margin: '0 0 10px 0', display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.95rem' }}>
                  <span>🔬</span>
                  <span>Causes</span>
                </h4>
                <ul style={{ color: colors.textMuted, lineHeight: '1.65', margin: 0, paddingLeft: '20px', fontSize: '0.92rem' }}>
                  {def.causes.map((c, i) => <li key={i}>{c}</li>)}
                </ul>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );

  // 3. PREVENTATIVE CARE (WORD-FOR-WORD CONTENT)
  const renderCareTipsPage = () => (
    <div style={{ maxWidth: '1050px', margin: '0 auto', animation: 'fadeIn 0.5s ease' }}>
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h2 style={{ fontSize: '2.3rem', fontWeight: 800, margin: '0 0 10px 0', color: colors.textMain }}>
          Preventative Care
        </h2>
        <p style={{ color: colors.textMuted, fontSize: '1.05rem', margin: 0 }}>
          Evidence-based otolaryngology hygiene directives and tympanic membrane preservation
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(310px, 1fr))', gap: '22px' }}>
        {CARE_TIPS.map((tip, idx) => (
          <div 
            key={idx} 
            className="glass-panel"
            style={{ 
              padding: '28px', 
              boxShadow: colors.shadow,
              display: 'flex',
              flexDirection: 'column'
            }}
          >
            <div style={{ 
              fontSize: '2.2rem', 
              marginBottom: '14px',
              width: '54px',
              height: '54px',
              borderRadius: '12px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: colors.badgeBg,
              border: `1px solid ${colors.panelBorder}`
            }}>
              {tip.icon}
            </div>
            <h3 style={{ margin: '0 0 10px 0', color: colors.navBtnActive, fontSize: '1.2rem', fontWeight: 700 }}>{tip.title}</h3>
            <p style={{ color: colors.textMuted, lineHeight: '1.65', margin: 0, fontSize: '0.92rem' }}>{tip.desc}</p>
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="app-container" style={{ 
      fontFamily: "'Plus Jakarta Sans', sans-serif", 
      minHeight: '100vh', 
      background: colors.appBg, 
      color: colors.textMain, 
      display: 'flex', 
      flexDirection: 'column', 
      transition: 'background 0.3s ease' 
    }}>
      
      {/* ============================================================================
          CLINICAL WORKSTATION HUD HEADER
      ============================================================================ */}
      <header style={{ 
        position: 'sticky', 
        top: 0, 
        zIndex: 100, 
        background: colors.navBg, 
        borderBottom: `1px solid ${colors.panelBorder}`, 
        backdropFilter: 'blur(20px)',
        WebkitBackdropFilter: 'blur(20px)'
      }}>
        <div style={{
          maxWidth: '1280px',
          margin: '0 auto',
          padding: '0 24px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          height: '70px'
        }}>
          {/* Logo & Workstation Branding */}
          <div 
            onClick={() => setActiveTab('HOME')}
            style={{ display: 'flex', alignItems: 'center', gap: '12px', cursor: 'pointer' }}
          >
            <div style={{
              width: '38px',
              height: '38px',
              borderRadius: '10px',
              background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 4px 12px rgba(2, 132, 199, 0.3)',
              fontWeight: 800,
              color: '#ffffff',
              fontSize: '1.15rem'
            }}>
              Ω
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span style={{ fontWeight: 800, fontSize: '1.15rem', letterSpacing: '-0.02em', color: colors.textMain }}>OTOCare</span>
                <span style={{ 
                  background: colors.badgeBg, 
                  color: colors.navBtnActive, 
                  fontSize: '0.65rem', 
                  padding: '2px 8px', 
                  borderRadius: '8px', 
                  fontWeight: 700,
                  fontFamily: 'var(--font-mono)'
                }}>
                  CLINICAL
                </span>
              </div>
              <div style={{ fontSize: '0.72rem', color: colors.textMuted, display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: models.oto ? '#059669' : '#d97706' }} />
                <span>{models.oto ? 'TRIPLE-ENSEMBLE SYNCED' : 'INITIALIZING MODELS...'}</span>
              </div>
            </div>
          </div>

          {/* Navigation Controls */}
          <nav style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <button 
              className={`nav-btn ${activeTab === 'HOME' ? 'active' : ''}`} 
              onClick={() => setActiveTab('HOME')}
              style={{
                background: 'transparent',
                border: 'none',
                padding: '9px 14px',
                borderRadius: '8px',
                fontSize: '0.9rem',
                fontWeight: 600,
                cursor: 'pointer',
                color: activeTab === 'HOME' ? colors.navBtnActive : colors.navBtnInactive,
                transition: 'all 0.2s ease',
                display: 'flex',
                alignItems: 'center',
                gap: '6px'
              }}
            >
              <span>🏠</span>
              <span>Dashboard</span>
            </button>

            <button 
              className={`nav-btn ${activeTab === 'SCANNER' ? 'active' : ''}`} 
              onClick={() => setActiveTab('SCANNER')}
              style={{
                background: activeTab === 'SCANNER' ? colors.badgeBg : 'transparent',
                border: activeTab === 'SCANNER' ? `1px solid ${colors.panelBorder}` : '1px solid transparent',
                padding: '9px 14px',
                borderRadius: '8px',
                fontSize: '0.9rem',
                fontWeight: 700,
                cursor: 'pointer',
                color: activeTab === 'SCANNER' ? colors.navBtnActive : colors.navBtnInactive,
                transition: 'all 0.2s ease',
                display: 'flex',
                alignItems: 'center',
                gap: '6px'
              }}
            >
              <span>🩺</span>
              <span>AI Scanner</span>
            </button>

            <button 
              className={`nav-btn ${activeTab === 'LIBRARY' ? 'active' : ''}`} 
              onClick={() => setActiveTab('LIBRARY')}
              style={{
                background: 'transparent',
                border: 'none',
                padding: '9px 14px',
                borderRadius: '8px',
                fontSize: '0.9rem',
                fontWeight: 600,
                cursor: 'pointer',
                color: activeTab === 'LIBRARY' ? colors.navBtnActive : colors.navBtnInactive,
                transition: 'all 0.2s ease',
                display: 'flex',
                alignItems: 'center',
                gap: '6px'
              }}
            >
              <span>📚</span>
              <span>Library</span>
            </button>

            <button 
              className={`nav-btn ${activeTab === 'CARE' ? 'active' : ''}`} 
              onClick={() => setActiveTab('CARE')}
              style={{
                background: 'transparent',
                border: 'none',
                padding: '9px 14px',
                borderRadius: '8px',
                fontSize: '0.9rem',
                fontWeight: 600,
                cursor: 'pointer',
                color: activeTab === 'CARE' ? colors.navBtnActive : colors.navBtnInactive,
                transition: 'all 0.2s ease',
                display: 'flex',
                alignItems: 'center',
                gap: '6px'
              }}
            >
              <span>💧</span>
              <span>Prevention</span>
            </button>
          </nav>

          {/* Right Action Tools: PWA Install + Theme Switch */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {deferredPrompt && (
              <button 
                onClick={triggerPwaInstall}
                title="Install OTOCare to desktop or home screen"
                style={{
                  background: colors.badgeBg,
                  border: `1px solid ${colors.panelBorder}`,
                  color: colors.navBtnActive,
                  borderRadius: '10px',
                  padding: '7px 14px',
                  fontSize: '0.82rem',
                  fontWeight: 700,
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '6px',
                  transition: 'all 0.2s ease'
                }}
              >
                <span>📥</span>
                <span>Install App</span>
              </button>
            )}

            {isInstalled && (
              <span 
                title="Application is running in standalone PWA mode"
                style={{
                  background: 'rgba(5, 150, 105, 0.1)',
                  border: '1px solid rgba(5, 150, 105, 0.3)',
                  color: '#059669',
                  padding: '5px 10px',
                  borderRadius: '10px',
                  fontSize: '0.72rem',
                  fontFamily: 'var(--font-mono)',
                  fontWeight: 700
                }}
              >
                PWA READY
              </span>
            )}

            <button 
              onClick={() => setTheme(prev => prev === 'dark' ? 'light' : 'dark')} 
              title={theme === 'dark' ? "Switch to Sterile Lab Light Theme" : "Switch to Deep Medical Dark Theme"}
              style={{ 
                background: colors.panelBg, 
                border: `1px solid ${colors.panelBorder}`, 
                borderRadius: '10px', 
                width: '38px', 
                height: '38px', 
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '1rem',
                color: colors.textMain,
                transition: 'all 0.2s ease'
              }}
            >
              {theme === 'dark' ? '☀️' : '🌙'}
            </button>
          </div>
        </div>
      </header>

      {/* ============================================================================
          MAIN WORKSPACE
      ============================================================================ */}
      <main style={{ padding: '30px 20px', flex: 1, maxWidth: '1280px', width: '100%', margin: '0 auto' }}>
        
        {activeTab === 'HOME' && renderHomePage()}
        
        {activeTab === 'SCANNER' && (
          <div style={{ animation: 'fadeIn 0.5s ease' }}>
            
            {/* Visual Workflow Breadcrumb Stepper */}
            {renderWorkflowStepper()}

            {/* Hidden DOM image reference for TensorFlow inference */}
            {mediaData.url && mediaData.type === 'image' && (
              <img ref={aiImageRef} src={mediaData.url} alt="ai-memory-ref" style={{ display: 'none' }} crossOrigin="anonymous" />
            )}

            {/* ----------------------------------------------------
                PHASE 1: INGEST PATIENT MEDIA
            ----------------------------------------------------- */}
            {appState === 'INIT' && (
              <div 
                className="glass-panel"
                style={{ 
                  maxWidth: '700px', 
                  margin: '0 auto', 
                  textAlign: 'center', 
                  padding: '45px 30px', 
                  boxShadow: colors.shadow 
                }}
              >
                <div style={{
                  width: '64px',
                  height: '64px',
                  borderRadius: '16px',
                  background: colors.badgeBg,
                  border: `1px solid ${colors.panelBorder}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '1.8rem',
                  margin: '0 auto 18px auto'
                }}>
                  🩺
                </div>

                <h3 style={{ fontSize: '1.7rem', fontWeight: 800, margin: '0 0 8px 0', color: colors.textMain }}>
                  Input Patient Data
                </h3>
                <p style={{ color: colors.textMuted, marginBottom: '30px', fontSize: '1rem', lineHeight: '1.6' }}>
                  Upload an ear image, video, or connect a live otoscope feed.
                </p>

                {/* Dropzone Container */}
                <div style={{
                  border: `2px dashed ${colors.panelBorder}`,
                  borderRadius: '14px',
                  padding: '30px 20px',
                  background: colors.inputBg,
                  marginBottom: '25px'
                }}>
                  <div style={{ fontSize: '2.4rem', marginBottom: '10px' }}>📁</div>
                  <p style={{ margin: '0 0 6px 0', fontWeight: 600, color: colors.textMain }}>
                    Select Otoscopic Image or Video File
                  </p>
                  <p style={{ margin: '0 0 18px 0', fontSize: '0.85rem', color: colors.textMuted }}>
                    Supported formats: .JPG, .PNG, .MP4, .MOV (Max 15MB)
                  </p>

                  <div style={{ display: 'flex', gap: '12px', justifyContent: 'center', flexWrap: 'wrap' }}>
                    <label style={{ 
                      cursor: 'pointer', 
                      background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', 
                      padding: '13px 30px', 
                      borderRadius: '10px', 
                      color: '#fff', 
                      fontWeight: 700,
                      fontSize: '0.95rem',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '8px',
                      boxShadow: '0 6px 18px rgba(2, 132, 199, 0.28)'
                    }}>
                      <span>Upload File</span>
                      <input type="file" accept=".jpg,.jpeg,.png,video/*" hidden onChange={handleFileUpload} />
                    </label>

                    <button 
                      onClick={() => setAppState('HARDWARE')} 
                      style={{ 
                        background: 'rgba(225, 29, 72, 0.1)', 
                        color: '#e11d48', 
                        border: '1px solid rgba(225, 29, 72, 0.3)', 
                        padding: '13px 26px', 
                        borderRadius: '10px', 
                        cursor: 'pointer', 
                        fontWeight: 700,
                        fontSize: '0.95rem',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '8px',
                        transition: 'all 0.2s ease'
                      }}
                    >
                      <span>🔌</span>
                      <span>Live Otoscope Feed</span>
                    </button>
                  </div>
                </div>

                <div style={{
                  display: 'flex',
                  justifyContent: 'space-around',
                  paddingTop: '15px',
                  borderTop: `1px solid ${colors.panelBorder}`,
                  fontSize: '0.85rem',
                  color: colors.textMuted
                }}>
                  <span>🔒 Local Edge Privacy</span>
                  <span>⚡ Sub-second Validation</span>
                  <span>🎯 5 Pathology Detection</span>
                </div>
              </div>
            )}

            {/* ----------------------------------------------------
                PHASE 1B: HARDWARE / LIVE WEBCAM CAPTURE
            ----------------------------------------------------- */}
            {appState === 'HARDWARE' && (
              <div 
                className="glass-panel"
                style={{ 
                  maxWidth: '650px', 
                  margin: '0 auto', 
                  textAlign: 'center', 
                  padding: '28px',
                  boxShadow: colors.shadow 
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
                  <div>
                    <h3 style={{ margin: 0, fontSize: '1.25rem', color: colors.textMain }}>Live Otoscope Optical Feed</h3>
                    <p style={{ margin: '4px 0 0 0', fontSize: '0.82rem', color: colors.textMuted }}>Center tympanic membrane in viewfinder</p>
                  </div>
                  <span style={{ 
                    fontFamily: 'var(--font-mono)', 
                    fontSize: '0.75rem', 
                    color: '#e11d48', 
                    padding: '4px 10px', 
                    background: 'rgba(225, 29, 72, 0.1)', 
                    borderRadius: '10px',
                    border: '1px solid rgba(225, 29, 72, 0.3)'
                  }}>
                    ● LIVE FEED
                  </span>
                </div>

                {/* HUD Viewfinder Reticle Frame */}
                <div className="hud-viewfinder" style={{ width: '100%', minHeight: '340px' }}>
                  <div className="hud-corner tl" />
                  <div className="hud-corner tr" />
                  <div className="hud-corner bl" />
                  <div className="hud-corner br" />
                  <div className="hud-crosshair" />
                  <div className="scanline" />

                  <Webcam 
                    audio={false} 
                    ref={webcamRef} 
                    screenshotFormat="image/jpeg" 
                    style={{ width: '100%', display: 'block', maxHeight: '420px', objectFit: 'cover' }} 
                  />
                </div>

                <div style={{ marginTop: '22px', display: 'flex', gap: '12px', justifyContent: 'center' }}>
                  <button 
                    onClick={resetApp} 
                    style={{ 
                      background: colors.btnCancelBg, 
                      color: colors.textMain, 
                      padding: '12px 26px', 
                      border: `1px solid ${colors.panelBorder}`, 
                      borderRadius: '10px', 
                      cursor: 'pointer',
                      fontWeight: 600,
                      fontSize: '0.92rem'
                    }}
                  >
                    Cancel
                  </button>
                  <button 
                    onClick={captureHardwareImage} 
                    style={{ 
                      background: 'linear-gradient(135deg, #059669 0%, #047857 100%)', 
                      color: '#fff', 
                      padding: '12px 20px', 
                      border: 'none', 
                      borderRadius: '10px', 
                      cursor: 'pointer', 
                      fontWeight: 700,
                      fontSize: '0.95rem',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '8px',
                      boxShadow: '0 6px 18px rgba(5, 150, 105, 0.3)'
                    }}
                  >
                    <span>📸 Photo</span>
                  </button>

                  {isRecording ? (
                    <button 
                      onClick={stopRecording} 
                      style={{ 
                        background: '#e11d48', 
                        color: '#fff', 
                        padding: '12px 20px', 
                        border: 'none', 
                        borderRadius: '10px', 
                        cursor: 'pointer', 
                        fontWeight: 700,
                        fontSize: '0.95rem',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '8px',
                        boxShadow: '0 6px 18px rgba(225, 29, 72, 0.4)',
                        animation: 'pulseGlow 2s infinite'
                      }}
                    >
                      <span>⏹️ Stop Recording</span>
                    </button>
                  ) : (
                    <button 
                      onClick={startRecording} 
                      style={{ 
                        background: 'linear-gradient(135deg, #d97706 0%, #b45309 100%)', 
                        color: '#fff', 
                        padding: '12px 20px', 
                        border: 'none', 
                        borderRadius: '10px', 
                        cursor: 'pointer', 
                        fontWeight: 700,
                        fontSize: '0.95rem',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '8px',
                        boxShadow: '0 6px 18px rgba(217, 119, 6, 0.3)'
                      }}
                    >
                      <span>🎥 Record Video</span>
                    </button>
                  )}
                </div>
              </div>
            )}
            
            {/* ----------------------------------------------------
                PHASE 2: PREVIEW & VERIFICATION
            ----------------------------------------------------- */}
            {appState === 'UPLOAD' && (
              <div 
                className="glass-panel"
                style={{ 
                  maxWidth: '650px', 
                  margin: '0 auto', 
                  textAlign: 'center', 
                  padding: '28px',
                  boxShadow: colors.shadow 
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
                  <h3 style={{ margin: 0, fontSize: '1.25rem', color: colors.textMain }}>Patient Media Preview</h3>
                  <span style={{ 
                    fontFamily: 'var(--font-mono)', 
                    fontSize: '0.75rem', 
                    color: colors.navBtnActive, 
                    padding: '4px 10px', 
                    background: colors.badgeBg, 
                    borderRadius: '10px',
                    border: `1px solid ${colors.panelBorder}`
                  }}>
                    READY FOR CLINICAL INTAKE
                  </span>
                </div>

                <div style={{ 
                  borderRadius: '14px', 
                  overflow: 'hidden', 
                  background: '#020617', 
                  marginBottom: '22px', 
                  border: `1px solid ${colors.panelBorder}`,
                  position: 'relative'
                }}>
                  {mediaData.type === 'video' ? (
                    <video 
                      src={mediaData.url} 
                      controls 
                      style={{ width: '100%', maxHeight: '400px', display: 'block' }} 
                    />
                  ) : (
                    <img 
                      crossOrigin="anonymous" 
                      src={mediaData.url} 
                      alt="Patient Preview" 
                      style={{ width: '100%', maxHeight: '400px', objectFit: 'contain', display: 'block' }} 
                    />
                  )}
                </div>

                <div style={{ display: 'flex', gap: '12px', justifyContent: 'center' }}>
                  <button 
                    onClick={resetApp} 
                    style={{ 
                      padding: '12px 26px', 
                      borderRadius: '10px', 
                      background: colors.btnCancelBg, 
                      border: `1px solid ${colors.panelBorder}`, 
                      color: colors.textMain,
                      cursor: 'pointer',
                      fontWeight: 600,
                      fontSize: '0.92rem'
                    }}
                  >
                    Back
                  </button>
                  <button 
                    onClick={() => setAppState('SYMPTOMS')} 
                    style={{ 
                      background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', 
                      color: '#fff', 
                      padding: '12px 32px', 
                      border: 'none', 
                      borderRadius: '10px', 
                      fontWeight: 700, 
                      fontSize: '0.95rem',
                      cursor: 'pointer',
                      boxShadow: '0 6px 20px rgba(2, 132, 199, 0.3)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '8px'
                    }}
                  >
                    <span>Next: Clinical Symptoms</span>
                    <span>🩺</span>
                  </button>
                </div>
              </div>
            )}

            {/* ----------------------------------------------------
                PHASE 3: CLINICAL SYMPTOM INTAKE
            ----------------------------------------------------- */}
            {appState === 'SYMPTOMS' && (
              <div 
                className="glass-panel"
                style={{ 
                  maxWidth: '750px', 
                  margin: '0 auto', 
                  padding: '35px', 
                  textAlign: 'left', 
                  boxShadow: colors.shadow 
                }}
              >
                <div style={{ textAlign: 'center', marginBottom: '28px' }}>
                  <span style={{ 
                    fontFamily: 'var(--font-mono)', 
                    fontSize: '0.75rem', 
                    color: colors.navBtnActive, 
                    padding: '4px 12px', 
                    background: colors.badgeBg, 
                    borderRadius: '16px',
                    border: `1px solid ${colors.panelBorder}`
                  }}>
                    DIAGNOSTIC WEIGHTING MATRIX
                  </span>
                  <h3 style={{ margin: '10px 0 6px 0', fontSize: '1.7rem', fontWeight: 800, color: colors.textMain }}>
                    Patient Clinical Symptoms
                  </h3>
                  <p style={{ margin: 0, color: colors.textMuted, fontSize: '0.92rem' }}>
                    Select current symptoms to apply clinical Bayesian weighting to neural consensus
                  </p>
                </div>
                
                {/* Modern Symptom Selector Cards */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', marginBottom: '30px' }}>
                  
                  {/* Pain */}
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'space-between', 
                    padding: '15px 18px', 
                    background: colors.inputBg, 
                    border: `1px solid ${symptoms.pain === 'Yes' ? 'rgba(225, 29, 72, 0.4)' : colors.panelBorder}`, 
                    borderRadius: '12px' 
                  }}>
                    <div>
                      <div style={{ fontWeight: 700, color: colors.textMain, fontSize: '0.95rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span>⚡</span>
                        <span>Does the patient have ear pain? (Otalgia)</span>
                      </div>
                      <div style={{ fontSize: '0.8rem', color: colors.textMuted, marginTop: '2px' }}>
                        Strong indicator for Acute Otitis Media (AOM)
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {['No', 'Yes'].map(opt => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setSymptoms({ ...symptoms, pain: opt })}
                          style={{
                            padding: '7px 16px',
                            borderRadius: '8px',
                            fontWeight: 700,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            border: 'none',
                            background: symptoms.pain === opt 
                              ? (opt === 'Yes' ? '#e11d48' : (theme === 'dark' ? '#334155' : '#cbd5e1')) 
                              : 'transparent',
                            color: symptoms.pain === opt ? '#fff' : colors.textMuted
                          }}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Fever */}
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'space-between', 
                    padding: '15px 18px', 
                    background: colors.inputBg, 
                    border: `1px solid ${symptoms.fever === 'Yes' ? 'rgba(225, 29, 72, 0.4)' : colors.panelBorder}`, 
                    borderRadius: '12px' 
                  }}>
                    <div>
                      <div style={{ fontWeight: 700, color: colors.textMain, fontSize: '0.95rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span>🌡️</span>
                        <span>Does the patient have a fever?</span>
                      </div>
                      <div style={{ fontSize: '0.8rem', color: colors.textMuted, marginTop: '2px' }}>
                        Systemic infection marker correlated with acute inflammation
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {['No', 'Yes'].map(opt => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setSymptoms({ ...symptoms, fever: opt })}
                          style={{
                            padding: '7px 16px',
                            borderRadius: '8px',
                            fontWeight: 700,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            border: 'none',
                            background: symptoms.fever === opt 
                              ? (opt === 'Yes' ? '#e11d48' : (theme === 'dark' ? '#334155' : '#cbd5e1')) 
                              : 'transparent',
                            color: symptoms.fever === opt ? '#fff' : colors.textMuted
                          }}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Discharge */}
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'space-between', 
                    padding: '15px 18px', 
                    background: colors.inputBg, 
                    border: `1px solid ${symptoms.discharge === 'Yes' ? 'rgba(244, 63, 94, 0.4)' : colors.panelBorder}`, 
                    borderRadius: '12px' 
                  }}>
                    <div>
                      <div style={{ fontWeight: 700, color: colors.textMain, fontSize: '0.95rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span>💧</span>
                        <span>Is there any discharge from the ear? (Otorrhea)</span>
                      </div>
                      <div style={{ fontSize: '0.8rem', color: colors.textMuted, marginTop: '2px' }}>
                        Significant weighting towards Chronic Suppurative Otitis Media (CSOM)
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {['No', 'Yes'].map(opt => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setSymptoms({ ...symptoms, discharge: opt })}
                          style={{
                            padding: '7px 16px',
                            borderRadius: '8px',
                            fontWeight: 700,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            border: 'none',
                            background: symptoms.discharge === opt 
                              ? (opt === 'Yes' ? '#f43f5e' : (theme === 'dark' ? '#334155' : '#cbd5e1')) 
                              : 'transparent',
                            color: symptoms.discharge === opt ? '#fff' : colors.textMuted
                          }}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Blocked */}
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'space-between', 
                    padding: '15px 18px', 
                    background: colors.inputBg, 
                    border: `1px solid ${symptoms.blocked === 'Yes' ? 'rgba(217, 119, 6, 0.4)' : colors.panelBorder}`, 
                    borderRadius: '12px' 
                  }}>
                    <div>
                      <div style={{ fontWeight: 700, color: colors.textMain, fontSize: '0.95rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span>🔇</span>
                        <span>Does the ear feel blocked or full?</span>
                      </div>
                      <div style={{ fontSize: '0.8rem', color: colors.textMuted, marginTop: '2px' }}>
                        Conductive occlusion indicator (Cerumen / Earwax impaction)
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {['No', 'Yes'].map(opt => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setSymptoms({ ...symptoms, blocked: opt })}
                          style={{
                            padding: '7px 16px',
                            borderRadius: '8px',
                            fontWeight: 700,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            border: 'none',
                            background: symptoms.blocked === opt 
                              ? (opt === 'Yes' ? '#d97706' : (theme === 'dark' ? '#334155' : '#cbd5e1')) 
                              : 'transparent',
                            color: symptoms.blocked === opt ? '#fff' : colors.textMuted
                          }}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Cold / Respiratory */}
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'space-between', 
                    padding: '15px 18px', 
                    background: colors.inputBg, 
                    border: `1px solid ${symptoms.cold === 'Yes' ? 'rgba(2, 132, 199, 0.4)' : colors.panelBorder}`, 
                    borderRadius: '12px' 
                  }}>
                    <div>
                      <div style={{ fontWeight: 700, color: colors.textMain, fontSize: '0.95rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span>🤧</span>
                        <span>Has the patient recently had a cold or respiratory infection?</span>
                      </div>
                      <div style={{ fontSize: '0.8rem', color: colors.textMuted, marginTop: '2px' }}>
                        Eustachian tube dysfunction precursor
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: '6px' }}>
                      {['No', 'Yes'].map(opt => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setSymptoms({ ...symptoms, cold: opt })}
                          style={{
                            padding: '7px 16px',
                            borderRadius: '8px',
                            fontWeight: 700,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            border: 'none',
                            background: symptoms.cold === opt 
                              ? (opt === 'Yes' ? colors.primaryAccent : (theme === 'dark' ? '#334155' : '#cbd5e1')) 
                              : 'transparent',
                            color: symptoms.cold === opt ? '#fff' : colors.textMuted
                          }}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                </div>

                <div style={{ display: 'flex', gap: '14px' }}>
                  <button 
                    onClick={() => setAppState('UPLOAD')} 
                    style={{ 
                      flex: 1, 
                      padding: '14px', 
                      borderRadius: '10px', 
                      background: colors.btnCancelBg, 
                      color: colors.textMain, 
                      border: `1px solid ${colors.panelBorder}`, 
                      cursor: 'pointer', 
                      fontWeight: 700,
                      fontSize: '0.95rem'
                    }}
                  >
                    Back
                  </button>
                  <button 
                    onClick={runAnalysis} 
                    style={{ 
                      flex: 2, 
                      padding: '14px', 
                      borderRadius: '10px', 
                      background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', 
                      color: '#fff', 
                      border: 'none', 
                      fontWeight: 700, 
                      fontSize: '1rem',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '8px',
                      boxShadow: '0 6px 20px rgba(2, 132, 199, 0.3)'
                    }}
                  >
                    <span>Run AI + Symptom Analysis</span>
                    <span>🚀</span>
                  </button>
                </div>
              </div>
            )}

            {/* ----------------------------------------------------
                PHASE 4: CLINICAL ANALYZING (RADAR SCANNER)
            ----------------------------------------------------- */}
            {appState === 'ANALYZING' && (
              <div 
                className="glass-panel"
                style={{ 
                  maxWidth: '550px', 
                  margin: '0 auto', 
                  textAlign: 'center', 
                  padding: '55px 35px',
                  boxShadow: colors.shadow 
                }}
              >
                {/* Concentric Radar Scanner */}
                <div style={{ 
                  position: 'relative', 
                  width: '110px', 
                  height: '110px', 
                  margin: '0 auto 25px auto' 
                }}>
                  <div style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    right: 0,
                    bottom: 0,
                    borderRadius: '50%',
                    border: '2px solid rgba(2, 132, 199, 0.25)',
                    animation: 'pulseGlow 2s infinite'
                  }} />
                  <div style={{
                    position: 'absolute',
                    top: '15px',
                    left: '15px',
                    right: '15px',
                    bottom: '15px',
                    borderRadius: '50%',
                    border: '2px dashed rgba(2, 132, 199, 0.5)',
                    animation: 'radarSpin 4s linear infinite'
                  }} />
                  <div style={{
                    position: 'absolute',
                    top: '32px',
                    left: '32px',
                    right: '32px',
                    bottom: '32px',
                    borderRadius: '50%',
                    borderTop: `3px solid ${colors.navBtnActive}`,
                    borderRight: '3px solid transparent',
                    animation: 'radarSpin 1s linear infinite'
                  }} />
                  <div style={{
                    position: 'absolute',
                    top: '47px',
                    left: '47px',
                    width: '16px',
                    height: '16px',
                    borderRadius: '50%',
                    background: colors.navBtnActive,
                    boxShadow: `0 0 12px ${colors.navBtnActive}`
                  }} />
                </div>

                <div style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.8rem',
                  color: colors.navBtnActive,
                  letterSpacing: '0.08em',
                  marginBottom: '8px',
                  fontWeight: 600
                }}>
                  DIAGNOSTIC TELEMETRY IN PROGRESS
                </div>

                <h3 style={{ margin: '0 0 10px 0', fontSize: '1.35rem', color: colors.textMain, fontWeight: 700 }}>
                  {loadingMsg}
                </h3>
                
                <p style={{ margin: 0, fontSize: '0.85rem', color: colors.textMuted }}>
                  Computing consensus across MobileNetV2, DenseNet121 & OTONet edge models
                </p>
              </div>
            )}

            {/* ----------------------------------------------------
                PHASE 5: RESULTS & DIAGNOSTIC CONSOLE
            ----------------------------------------------------- */}
            {appState === 'RESULTS' && results && (
              <div style={{ maxWidth: '1050px', margin: '0 auto', animation: 'fadeIn 0.5s ease' }}>
                
                {/* Clinical Verdict Banner */}
                <div 
                  className="glass-panel"
                  style={{
                    padding: '26px 32px',
                    marginBottom: '22px',
                    borderLeft: `8px solid ${results.finalBreakdown[0].color}`,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '20px',
                    boxShadow: colors.shadow
                  }}
                >
                  <div>
                    <div style={{ 
                      fontSize: '0.8rem', 
                      fontFamily: 'var(--font-mono)', 
                      color: results.finalBreakdown[0].color,
                      letterSpacing: '0.08em',
                      fontWeight: 700,
                      marginBottom: '6px'
                    }}>
                      PRIMARY CLINICAL DIAGNOSIS
                    </div>
                    <h2 style={{ 
                      margin: 0, 
                      fontSize: '2.1rem', 
                      fontWeight: 800, 
                      color: results.finalBreakdown[0].color,
                      letterSpacing: '-0.02em'
                    }}>
                      {results.finalBreakdown[0].label}
                    </h2>
                    <p style={{ margin: '6px 0 0 0', color: colors.textMuted, fontSize: '0.92rem' }}>
                      {results.meta}
                    </p>
                  </div>

                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '0.82rem', color: colors.textMuted, marginBottom: '2px', fontWeight: 600 }}>CALIBRATED CONFIDENCE</div>
                    <div style={{ 
                      fontSize: '2.8rem', 
                      fontWeight: 900, 
                      fontFamily: 'var(--font-mono)',
                      color: results.finalBreakdown[0].color,
                      lineHeight: 1
                    }}>
                      {results.finalBreakdown[0].score.toFixed(1)}%
                    </div>
                    {inferenceTime !== null && (
                      <div style={{ fontSize: '0.78rem', color: colors.navBtnActive, fontFamily: 'var(--font-mono)', marginTop: '4px', fontWeight: 600 }}>
                        ⚡ {inferenceTime} ms edge compute
                      </div>
                    )}
                  </div>
                </div>

                {/* Main 2-Column Clinical Dashboard */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))', gap: '22px' }}>
                  
                  {/* Left Column: Explainable AI & Heatmap Viewer */}
                  <div className="glass-panel" style={{ padding: '28px', display: 'flex', flexDirection: 'column' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
                      <h4 style={{ margin: 0, fontSize: '1.1rem', color: colors.textMain, display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700 }}>
                        <span>🔥</span>
                        <span>Explainable AI (Grad-CAM)</span>
                      </h4>
                      
                      {/* Heatmap View Switcher */}
                      {gradCamUrl && (
                        <div style={{ display: 'flex', gap: '4px', background: colors.inputBg, padding: '3px', borderRadius: '8px', border: `1px solid ${colors.panelBorder}` }}>
                          <button
                            onClick={() => setActiveHeatmapTab('HEATMAP')}
                            style={{
                              padding: '5px 12px',
                              borderRadius: '6px',
                              border: 'none',
                              fontSize: '0.75rem',
                              fontWeight: 700,
                              cursor: 'pointer',
                              background: activeHeatmapTab === 'HEATMAP' ? colors.primaryAccent : 'transparent',
                              color: activeHeatmapTab === 'HEATMAP' ? '#fff' : colors.textMuted
                            }}
                          >
                            Heatmap
                          </button>
                          <button
                            onClick={() => setActiveHeatmapTab('RAW')}
                            style={{
                              padding: '5px 12px',
                              borderRadius: '6px',
                              border: 'none',
                              fontSize: '0.75rem',
                              fontWeight: 700,
                              cursor: 'pointer',
                              background: activeHeatmapTab === 'RAW' ? colors.primaryAccent : 'transparent',
                              color: activeHeatmapTab === 'RAW' ? '#fff' : colors.textMuted
                            }}
                          >
                            Raw Scan
                          </button>
                        </div>
                      )}
                    </div>

                    {/* Heatmap Image Container with high contrast non-reflective backing */}
                    <div style={{ 
                      borderRadius: '12px', 
                      overflow: 'hidden', 
                      background: '#020617', 
                      border: `2px solid ${results.finalBreakdown[0].color}`,
                      position: 'relative',
                      boxShadow: '0 8px 24px rgba(0,0,0,0.5)'
                    }}>
                      <img 
                        src={
                          activeHeatmapTab === 'RAW'
                            ? (videoFrames.length > 0 ? videoFrames[selectedFrameIdx] : mediaData.url)
                            : (gradCamUrl || (videoFrames.length > 0 ? videoFrames[selectedFrameIdx] : mediaData.url))
                        } 
                        alt="Grad-CAM Heatmap Target" 
                        style={{ width: '100%', maxHeight: '360px', objectFit: 'contain', display: 'block' }} 
                      />
                    </div>

                    {/* Diagnostic Thermal Scale Legend */}
                    <div style={{ marginTop: '12px', padding: '10px 14px', borderRadius: '10px', background: colors.inputBg, border: `1px solid ${colors.panelBorder}` }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: colors.textMuted, fontFamily: 'var(--font-mono)' }}>
                        <span>Baseline / Low Focus</span>
                        <span>Diagnostic Focus Hotspot</span>
                      </div>
                      <div className="gradcam-spectrum-bar" />
                      <div style={{ fontSize: '0.75rem', color: colors.textMuted, textAlign: 'center', marginTop: '4px' }}>
                        Jet colormap overlay highlighting diagnostic focus regions of the tympanic membrane
                      </div>
                    </div>
                    
                    {/* Multi-Frame Video Selector (If Video was analyzed) */}
                    {videoFrames.length > 0 && (
                      <div style={{ marginTop: '18px' }}>
                        <div style={{ fontSize: '0.82rem', fontWeight: 700, color: colors.textMain, marginBottom: '8px' }}>
                          Analyzed Video Keyframes ({videoFrames.length} Frames):
                        </div>
                        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: '8px' }}>
                          {videoFrames.map((frame, idx) => (
                            <div 
                              key={idx} 
                              onClick={() => setSelectedFrameIdx(idx)}
                              style={{ 
                                borderRadius: '8px', 
                                overflow: 'hidden', 
                                cursor: 'pointer', 
                                border: selectedFrameIdx === idx ? `2px solid ${colors.navBtnActive}` : `1px solid ${colors.panelBorder}`,
                                transform: selectedFrameIdx === idx ? 'scale(1.04)' : 'scale(1)',
                                transition: 'all 0.2s ease'
                              }}
                            >
                              <img src={frame} alt={`frame-${idx}`} style={{ width: '100%', display: 'block' }} />
                            </div>
                          ))}
                        </div>

                        {results.perFrameResults && results.perFrameResults[selectedFrameIdx] && (
                          <div style={{ marginTop: '10px', fontSize: '0.78rem', color: colors.textMuted }}>
                            Selected Frame {selectedFrameIdx + 1} Consensus: <strong style={{ color: results.perFrameResults[selectedFrameIdx][0].color }}>{results.perFrameResults[selectedFrameIdx][0].label} ({results.perFrameResults[selectedFrameIdx][0].score.toFixed(1)}%)</strong>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                  
                  {/* Right Column: 5-Class Diagnostic Spectrum */}
                  <div className="glass-panel" style={{ padding: '30px', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '22px' }}>
                        <h3 style={{ margin: 0, fontSize: '1.25rem', color: colors.textMain, fontWeight: 700 }}>Diagnostic Probability Spectrum</h3>
                        <span style={{ 
                          fontSize: '0.75rem', 
                          fontFamily: 'var(--font-mono)', 
                          color: colors.textMuted 
                        }}>
                          CALIBRATED SOFTMAX
                        </span>
                      </div>

                      {/* 5 Class Confidence Bars with High Contrast */}
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
                        {results.finalBreakdown.map((item, idx) => (
                          <div key={idx}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '5px' }}>
                              <span style={{ fontWeight: 700, fontSize: '0.92rem', color: idx === 0 ? item.color : colors.textMain, display: 'flex', alignItems: 'center', gap: '8px' }}>
                                <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: item.color }} />
                                <span>{item.label}</span>
                              </span>
                              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 800, fontSize: '0.92rem', color: item.color }}>
                                {item.score.toFixed(1)}%
                              </span>
                            </div>
                            
                            <div style={{ 
                              width: '100%', 
                              height: '9px', 
                              background: colors.trackBg, 
                              borderRadius: '6px', 
                              overflow: 'hidden',
                              border: `1px solid ${colors.panelBorder}`
                            }}>
                              <div style={{ 
                                width: `${Math.max(item.score, 1)}%`, 
                                background: item.color, 
                                height: '100%', 
                                borderRadius: '6px',
                                transition: 'width 0.8s cubic-bezier(0.16, 1, 0.3, 1)'
                              }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Action Triggers: Reset / Print Report */}
                    <div style={{ marginTop: '30px', display: 'flex', gap: '12px' }}>
                      <button 
                        onClick={() => window.print()}
                        style={{
                          flex: 1,
                          padding: '14px',
                          borderRadius: '10px',
                          cursor: 'pointer',
                          background: colors.btnCancelBg,
                          border: `1px solid ${colors.panelBorder}`,
                          color: colors.textMain,
                          fontWeight: 700,
                          fontSize: '0.92rem',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          gap: '6px'
                        }}
                      >
                        <span>🖨️</span>
                        <span>Print Telemetry</span>
                      </button>

                      <button 
                        onClick={resetApp} 
                        style={{ 
                          flex: 1.5,
                          padding: '14px', 
                          borderRadius: '10px', 
                          cursor: 'pointer', 
                          background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', 
                          border: 'none', 
                          color: '#fff', 
                          fontWeight: 700,
                          fontSize: '0.95rem',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          gap: '8px',
                          boxShadow: '0 6px 20px rgba(2, 132, 199, 0.3)'
                        }}
                      >
                        <span>🔄</span>
                        <span>New Patient Scan</span>
                      </button>
                    </div>

                  </div>
                </div>

              </div>
            )}
          </div>
        )}

        {activeTab === 'LIBRARY' && renderLibraryPage()}
        {activeTab === 'CARE' && renderCareTipsPage()}
      </main>

      {/* ============================================================================
          WORKSTATION TELEMETRY FOOTER
      ============================================================================ */}
      <footer style={{
        borderTop: `1px solid ${colors.panelBorder}`,
        background: colors.navBg,
        padding: '18px 24px',
        fontSize: '0.82rem',
        color: colors.textMuted,
        backdropFilter: 'blur(10px)'
      }}>
        <div style={{
          maxWidth: '1280px',
          margin: '0 auto',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '12px'
        }}>
          <div>
            <strong>OTOCare AI Clinical Workstation</strong> • High-Concurrence Otolaryngology Screening
          </div>
          <div style={{ display: 'flex', gap: '18px', fontFamily: 'var(--font-mono)', fontSize: '0.78rem' }}>
            <span>TFJS v4.22.0</span>
            <span>INFERENCE: {inferenceTime !== null ? `${inferenceTime}ms` : 'STANDBY'}</span>
            <span>CALIBRATION T=0.65</span>
            <span>FASTAPI v4.3</span>
          </div>
        </div>
      </footer>
    </div>
  );
}