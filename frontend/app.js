const API_BASE = 'http://localhost:8000';

let selectedFile = null;
let currentPredictionResult = null;
let currentExplanation = null;
let currentViewMode = 'overlay'; // 'original', 'heatmap', 'overlay'
let loadedImageBase64 = null;

// DOM Elements
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const imagePreview = document.getElementById('imagePreview');
const imagePreviewContainer = document.getElementById('imagePreviewContainer');
const imageFileName = document.getElementById('imageFileName');
const backendStatus = document.getElementById('backendStatus');

const resultsWrapper = document.getElementById('resultsWrapper');
const placeholderWrapper = document.getElementById('placeholderWrapper');

const primaryFindingName = document.getElementById('primaryFindingName');
const primaryFindingProb = document.getElementById('primaryFindingProb');
const primaryFindingSupport = document.getElementById('primaryFindingSupport');

const targetClassSelect = document.getElementById('targetClassSelect');
const tabOriginal = document.getElementById('tabOriginal');
const tabHeatmap = document.getElementById('tabHeatmap');
const tabOverlay = document.getElementById('tabOverlay');
const opacitySlider = document.getElementById('opacitySlider');
const opacityVal = document.getElementById('opacityVal');
const xaiDisplayImg = document.getElementById('xaiDisplayImg');
const explanationText = document.getElementById('explanationText');
const findingsList = document.getElementById('findingsList');
const disclaimerText = document.getElementById('disclaimerText');

// Check backend status on load
async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (res.ok) {
      const data = await res.json();
      if (data.checkpoint_available) {
        backendStatus.innerHTML = `<span class="status-dot"></span> Backend & Model Ready`;
        backendStatus.style.background = 'rgba(16, 185, 129, 0.1)';
        backendStatus.style.color = '#34d399';
      } else {
        backendStatus.innerHTML = `<span class="status-dot" style="background: #f59e0b; box-shadow: 0 0 8px #f59e0b;"></span> Model Checkpoint Pending`;
        backendStatus.style.background = 'rgba(245, 158, 11, 0.1)';
        backendStatus.style.color = '#fbbf24';
      }
    } else {
      throw new Error();
    }
  } catch (err) {
    backendStatus.innerHTML = `<span class="status-dot" style="background: #ef4444; box-shadow: 0 0 8px #ef4444;"></span> Backend Offline`;
    backendStatus.style.background = 'rgba(239, 68, 68, 0.1)';
    backendStatus.style.color = '#f87171';
  }
}

// Drag & Drop Listeners
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.style.background = 'rgba(6, 182, 212, 0.15)';
});

dropzone.addEventListener('dragleave', () => {
  dropzone.style.background = 'rgba(6, 182, 212, 0.03)';
});

dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.style.background = 'rgba(6, 182, 212, 0.03)';
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFileSelect(e.target.files[0]);
  }
});

function handleFileSelect(file) {
  selectedFile = file;
  imageFileName.innerText = file.name;
  
  const reader = new FileReader();
  reader.onload = (e) => {
    loadedImageBase64 = e.target.result;
    imagePreview.src = loadedImageBase64;
    imagePreviewContainer.style.display = 'block';
    analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

// Analyze button trigger
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  
  analyzeBtn.disabled = true;
  analyzeBtn.innerText = 'Analyzing X-Ray image...';
  
  const formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('opacity', (parseFloat(opacitySlider.value) / 100.0).toString());
  
  try {
    const res = await fetch(`${API_BASE}/api/predict-and-explain`, {
      method: 'POST',
      body: formData
    });
    
    if (!res.ok) {
      const errData = await res.json();
      alert(`Error: ${errData.detail || 'Failed to analyze X-ray image'}`);
      return;
    }
    
    const data = await res.json();
    currentPredictionResult = data;
    currentExplanation = data.explanation;
    
    renderResults(data);
    
  } catch (err) {
    alert(`Connection error: ${err.message}. Make sure backend server is running on ${API_BASE}.`);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerText = 'Analyze X-Ray Image';
  }
});

function renderResults(data) {
  placeholderWrapper.style.display = 'none';
  resultsWrapper.style.display = 'flex';
  
  // 1. Primary Finding
  const primary = data.primary_finding;
  primaryFindingName.innerText = primary.class;
  primaryFindingProb.innerText = primary.probability_percentage;
  primaryFindingSupport.innerText = primary.confidence_category;
  
  // 2. Populate Target Class Selector
  targetClassSelect.innerHTML = '';
  data.all_predictions.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.class;
    opt.innerText = `${p.class} (${p.probability_percentage})`;
    if (p.class === data.explanation.target_class) {
      opt.selected = true;
    }
    targetClassSelect.appendChild(opt);
  });
  
  // 3. Populate 14 Findings List
  findingsList.innerHTML = '';
  data.all_predictions.forEach(p => {
    const row = document.createElement('div');
    row.className = `finding-row ${p.predicted ? 'positive' : ''}`;
    
    const probVal = Math.round(p.probability * 100);
    
    row.innerHTML = `
      <div style="display: flex; align-items: center; gap: 0.75rem; width: 40%;">
        <span class="finding-name">${p.class}</span>
        ${p.predicted ? '<span style="background: rgba(239, 68, 68, 0.2); color: #f87171; font-size: 0.65rem; font-weight: 700; padding: 0.15rem 0.4rem; border-radius: 4px;">POSITIVE</span>' : ''}
      </div>
      <div style="display: flex; align-items: center; gap: 1rem; width: 60%; justify-content: flex-end;">
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" style="width: ${probVal}%;"></div>
        </div>
        <span class="finding-prob" style="width: 50px; text-align: right;">${p.probability_percentage}</span>
        <span style="font-size: 0.75rem; color: var(--text-muted); width: 140px; text-align: right;">${p.confidence_category}</span>
      </div>
    `;
    findingsList.appendChild(row);
  });
  
  // 4. Set Explanation Text
  explanationText.innerText = data.human_readable_explanation;
  disclaimerText.innerText = data.disclaimer;
  
  // 5. Update Visual Display
  updateXaiDisplay();
}

function updateXaiDisplay() {
  if (!currentExplanation) return;
  
  if (currentViewMode === 'original') {
    xaiDisplayImg.src = loadedImageBase64;
  } else if (currentViewMode === 'heatmap') {
    xaiDisplayImg.src = currentExplanation.heatmap_url;
  } else { // overlay
    xaiDisplayImg.src = currentExplanation.overlay_url;
  }
}

// Tab Listeners
tabOriginal.addEventListener('click', () => {
  currentViewMode = 'original';
  setTabActive(tabOriginal);
  updateXaiDisplay();
});

tabHeatmap.addEventListener('click', () => {
  currentViewMode = 'heatmap';
  setTabActive(tabHeatmap);
  updateXaiDisplay();
});

tabOverlay.addEventListener('click', () => {
  currentViewMode = 'overlay';
  setTabActive(tabOverlay);
  updateXaiDisplay();
});

function setTabActive(activeBtn) {
  [tabOriginal, tabHeatmap, tabOverlay].forEach(b => b.classList.remove('active'));
  activeBtn.classList.add('active');
}

// Target Class Dropdown Change -> Fetch new Grad-CAM
targetClassSelect.addEventListener('change', async (e) => {
  const newTarget = e.target.value;
  if (!selectedFile || !newTarget) return;
  
  const formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('target_class', newTarget);
  formData.append('opacity', (parseFloat(opacitySlider.value) / 100.0).toString());
  
  try {
    const res = await fetch(`${API_BASE}/api/explain`, {
      method: 'POST',
      body: formData
    });
    
    if (res.ok) {
      const expData = await res.json();
      currentExplanation = expData;
      
      const probPct = expData.probability_percentage;
      explanationText.innerText = `The model assigned a ${newTarget} probability of ${probPct}. The highlighted regions in the Grad-CAM visualization represent image areas that contributed most strongly to the model's ${newTarget} output.`;
      
      updateXaiDisplay();
    }
  } catch (err) {
    console.error('Error fetching new Grad-CAM:', err);
  }
});

// Opacity Slider Change
opacitySlider.addEventListener('input', (e) => {
  const val = e.target.value;
  opacityVal.innerText = `${val}%`;
});

opacitySlider.addEventListener('change', async (e) => {
  const newTarget = targetClassSelect.value;
  if (!selectedFile || !newTarget) return;
  
  const formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('target_class', newTarget);
  formData.append('opacity', (parseFloat(e.target.value) / 100.0).toString());
  
  try {
    const res = await fetch(`${API_BASE}/api/explain`, {
      method: 'POST',
      body: formData
    });
    
    if (res.ok) {
      const expData = await res.json();
      currentExplanation = expData;
      updateXaiDisplay();
    }
  } catch (err) {
    console.error('Error updating opacity Grad-CAM:', err);
  }
});

// Initialize
checkBackendHealth();
