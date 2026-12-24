# 🦺 PPE Detection System
This is a Streamlit-based web application for detecting Personal Protective Equipment (PPE) in videos using a custom YOLOE segmentation model. The system identifies whether people in a video are wearing safety gear such as helmets, gloves, vests, goggles, and shoes, and displays real-time analysis with annotated results.
---
## 🚀 Features
- Real-time detection of:
  - 🦺 Safety Vest
  - 🪖 Helmet
  - 🧤 Gloves
  - 🥽 Goggles
  - 🥾 Shoes
- Supports:
  - 📥 Video upload
  - 🎥 Sample video selection
- 🔍 Frame-by-frame PPE analysis
- 📊 Side-by-side comparison: Original vs. Detection
- 📋 Compliance summary after each video: share of people wearing each item,
  frames with missing gear, and a downloadable CSV timeline
- ⚙️ Sidebar settings: detection confidence, how much of an item must sit inside
  a person's box, and how many frames per second to analyse
- ✅ Easy-to-use web interface powered by Streamlit

## 🧠 How it works

1. A YOLOE model is prompted with the classes `person`, `safety vest`, `helmet`,
   `gloves`, `goggles`, `shoes` (built once and cached as `yoloe-11l-seg-ppe.pt`).
2. About twice a second, a frame is analysed. People are numbered left to right.
3. Each detected item is given to the **one** person whose box holds most of it
   (at least 75% by default), so gear between two people is not counted twice.
4. Results are added up into the compliance summary. People are not tracked between
   frames, so the numbers are per analysed frame.
---
## 📦 Requirements
- Docker (recommended)  
  OR  
- Python 3.10+ with `pip` for manual setup
---
## 🐳 Run with Docker
### Step 1: Build the Docker Image
```bash
docker build -t ppe-detection .
```
### Step 2: Run the Container
```bash
docker run -p 8501:8501 ppe-detection
```
Then open your browser and go to: [http://localhost:8501](http://localhost:8501)
---
## 🧪 Manual Setup (Without Docker)
### 1. Clone the repository
```bash
git clone https://github.com/FathirAMM/PPE-Detection.git
cd PPE-Detection
```
### 2. Install dependencies
```bash
pip install -r requirements.txt
```
### 3. Run the app
```bash
streamlit run app.py
```
---
## 📁 Project Structure
```
.
├── app.py               # Main Streamlit app
├── ppe_logic.py         # Matching gear to people, compliance summary (no ML deps)
├── tests/               # Unit tests for ppe_logic.py
├── Dockerfile           # Docker configuration
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---
## ✅ Tests
The matching and summary logic is tested without the model or a GPU:
```bash
python -m unittest discover -s tests -v
```

## ⚙️ Optional environment variables
| Variable | Default | Meaning |
|---|---|---|
| `PPE_MODEL_PATH` | `yoloe-11l-seg-ppe.pt` | Where the prompted model is saved |
| `PPE_BASE_MODEL` | `yoloe-11l-seg.pt` | Base YOLOE weights |
| `PPE_SAMPLE_FOLDER_ID` | project's Drive folder | Google Drive folder with sample videos |
