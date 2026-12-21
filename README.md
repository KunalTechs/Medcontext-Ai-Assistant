# MedContext AI — Multimodal Clinical Decision Support System

**MedContext AI** is a zero-cost (`$0`), multi-tenant clinical assistant that ingests Lab Report PDFs (digital or scanned), Chest X-Rays (PNG/JPEG/DICOM), and OPD Clinical Notes—highlighting **Red (Worsened / New Abnormal)**, **Amber (Persistent)**, and **Green (Improved / Resolved)** changes across visits with clickable source citations.

> **Disclaimer:** Assistive clinical decision support tool only. Lab flags are deterministic rules and Chest X-Ray Grad-CAM overlays are visual ROI cues only. All outputs require verification and sign-off by a licensed clinician.

---

## Architecture Highlights
- **Deterministic Lab Pipeline (`ai-engine/lab_pipeline/`):** PyMuPDF coordinate table parser + `rapidocr-onnxruntime` (300 DPI + OpenCV deskew/CLAHE) + Indian/international unit normalization + age/sex clinical threshold rules.
- **Vision Highlighter (`ai-engine/vision_pipeline/`):** DICOM/PNG preprocessing, ONNX Runtime DenseNet121 inference, and pure NumPy/OpenCV Grad-CAM overlay generation.
- **Clinical NLP & Scoped RAG (`ai-engine/nlp_rag_pipeline/`):** INT8 BioBERT ONNX + Qdrant vector store enforcing `{doctor_id, patient_id}` payload filters + Gemini/Groq Free API with offline Jinja2 fallback.
- **Gated Fusion (`ai-engine/fusion_engine/`):** Missingness-invariant `[m_v, m_t]` fusion + temperature calibration.
- **Longitudinal Diff & Audit (`backend/app/services/`):** Visit-to-visit Red/Amber/Green comparison + immutable clinician `audit_logs`.
- **Frontend (`frontend/`):** React 18 + TypeScript + Tailwind CSS v4 + Recharts 4-panel `CaseWorkspace` + HMS/RIS/LIS Hospital Simulator.

---

## Quick Local Run (`$0` Zero-Setup)

### 1. Backend + AI Engine (Two Terminals)
```bash
# Activate virtual environment
.venv\Scripts\activate   # Windows (or source .venv/bin/activate on Linux/macOS)

# Terminal 1: Start AI Engine (port 8001)
uvicorn app.main:app --app-dir ai-engine --port 8001 --reload

# Terminal 2: Start Backend Gateway (port 8000, SQLite dev DB by default)
uvicorn app.main:app --app-dir backend --port 8000 --reload
```

### 2. Frontend (Terminal 3)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`, register a doctor account, and click **Simulate Visit** in the Hospital Simulator to run the full end-to-end pipeline in one click!

### 3. Generate Sample Demo Files & Run Tests
```bash
python scripts/seed_demo_cases.py
pytest tests/ -v
npm --prefix frontend run build
```

---

## Docker Stack (Oracle Cloud Always Free / Local)
```bash
cp .env.example .env
docker compose up --build -d
```
