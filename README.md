# EventSight-AI: Multimodal Event Intelligence & Venue Analytics

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection-00B4A6?style=for-the-badge)
![SAM](https://img.shields.io/badge/Meta%20SAM-Segmentation-0D1117?style=for-the-badge)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-BLIP--2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Groq](https://img.shields.io/badge/Groq-LLaMA%203%2070B-E8572A?style=for-the-badge)

EventSight is an AI-powered event intelligence platform designed to analyze venue images, monitor crowd densities, segment spatial zones, answer visual questions, and provide interactive scene chat. It integrates multiple state-of-the-art Computer Vision and Language models to deliver actionable insights for event organizers and venue managers.

---

## 📈 System Workflow & Architecture

The workflow of EventSight is visualized in the flowchart below:

```mermaid
graph TD
    A[Upload Venue Image / Select Sample] --> B[Configure Parameters & Groq API Key]
    B --> C[Click 'Analyze Image']
    C --> D[Run Multimodal CV & AI Pipeline]
    
    subgraph CV Pipeline [Core Multimodal CV & AI Pipeline]
        D1[YOLOv8 Detection] -->|Detect & Count Persons/Objects| D2[Extract Scene Metadata]
        D3[Meta SAM Segmentation] -->|Generate Mask Overlays| D4[Calculate Zone Occupancy]
        D5[Hugging Face BLIP-2] -->|Caption Scene Context| D6[Establish Facts Registry]
    end
    
    D2 --> E[Spatial Analytics Engine]
    D4 --> E
    D6 --> E
    
    E --> F1[Generate Density Heatmaps & Plots]
    E --> F2[Formulate LLM System Prompt]
    
    F2 --> G[Groq LLaMA 3 70B Engine]
    G --> H[Interactive Scene Chat Q&A]
    
    F1 --> I[FPDF2 PDF Report Generator]
    F2 --> I
    H --> I
    I --> J[Download Detailed Venue Report]
```

---

## 📸 Application Screenshots

Here are the key interfaces and capabilities of EventSight:

### 1. 🖥️ Main Application Dashboard (`dashboard.png`)
The primary interface where users upload venue images, configure model thresholds (like detection confidence, count mode), and toggle SAM segmentation or BLIP-2 VQA.
![Main Dashboard](ss/dashboard.png)

---

### 2. 🔍 Object & Crowd Detection (`Detection.png`)
Utilizes Ultralytics YOLOv8 to locate and count persons, chairs, tables, and other venue elements in real-time, displaying bounding boxes and summary statistics.
![YOLOv8 Detection](ss/Detection.png)

---

### 3. 🗺️ SAM Zone Segmentation (`SAM Segmentation.png`)
Employs Meta's Segment Anything Model (SAM) to isolate specific zones in the venue (e.g., stage, seating areas, pathways) to analyze zone-specific occupancy and crowd distribution.
![Meta SAM Segmentation](ss/SAM%20Segmentation.png)

---

### 4. 🔥 Spatial Density Heatmap (`HeatMap.png`)
Computes crowd density using SciPy and Gaussian kernels, rendering a visual heatmap and occupancy charts to highlight high-traffic regions and venue bottlenecks.
![Crowd Density Heatmap](ss/HeatMap.png)

---

### 5. 💬 AI Scene Assistant (`BLIP-LLM.png`)
Combines Hugging Face's BLIP-2 for visual description and Groq's LLaMA 3 (70B) for an interactive chat experience. Users can ask questions about the scene, and the AI answers using the extracted scene facts.
![AI Scene Chat](ss/BLIP-LLM.png)

---

## 🛠️ Features

- **Object Detection & Counting**: YOLOv8 detects and counts persons, bags, bottles, chairs, tables, and other venue objects.
- **Venue Zone Segmentation**: Interactive Segment Anything Model (SAM) overlays to partition sections of the venue.
- **Visual Question Answering**: BLIP-2 translates venue images into text descriptions and answers targeted visual questions.
- **AI Scene Chat Assistant**: Chat with LLaMA 3 (70B) via Groq API, pre-conditioned on detections, VQA output, and density statistics for contextual, scene-aware Q&A.
- **Crowd Density Heatmaps**: Gaussian density estimation maps showing crowd clustering.
- **Professional PDF Reports**: Export complete analysis reports including summary data, heatmaps, VQA findings, and venue safety/utilization recommendations.

---

## 🚀 Installation & Setup

Follow these steps to set up and run EventSight locally:

### 1. Clone the Repository
```bash
git clone https://github.com/huzaifanoon/EventSight-AI-CV-Project.git
cd EventSight-AI-CV-Project
```

### 2. Install Dependencies
Make sure you have Python 3.10 or higher installed. Then run:
```bash
pip install -r requirements.txt
```

### 3. Install Segment Anything Model (SAM) Weights
The app uses the Segment Anything `ViT-B` model.
1. Create a `models/` directory:
   ```bash
   mkdir models
   ```
2. Download the model weight file [sam_vit_b_01ec2c.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec2c.pth) (375MB) and place it inside the `models/` folder as `sam_vit_b.pth`.

### 4. Set Up Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
On Windows PowerShell:
```powershell
Copy-Item .env.example .env
```
Open `.env` and add your **Groq API Key**:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the Streamlit Application
```bash
streamlit run app.py
```

---

## 📁 Repository Structure

```text
EventSight-AI-CV-Project/
│
├── app.py                 # Main Streamlit application entrypoint
├── requirements.txt       # Python dependencies
├── .env.example           # Environment template
├── .gitignore             # Git exclusion rules
│
├── src/                   # Core application logic modules
│   ├── __init__.py
│   ├── analytics.py       # Density, heatmaps, and spatial calculations
│   ├── cache_loader.py    # VQA / model cache operations
│   ├── detection.py       # YOLOv8 object detection wrapper
│   ├── groq_chat.py       # Groq API LLaMA 3 integration
│   ├── report.py          # Professional PDF report builder (FPDF2)
│   ├── segmentation.py    # Segment Anything Model (SAM) integration
│   └── utils.py           # Helper utilities
│
├── assets/                # Local images and templates
│   ├── sample_events/     # Sample images for testing (concert, conference, etc.)
│   └── create_samples.py
│
├── ss/                    # Screenshots for documentation
│   ├── BLIP-LLM.png
│   ├── Detection.png
│   ├── HeatMap.png
│   ├── SAM Segmentation.png
│   └── dashboard.png
│
└── models/                # [Ignored] Dir for sam_vit_b.pth weights
```

---

## 💻 Tech Stack

| Component | Technology | Role in System |
| --- | --- | --- |
| **User Interface** | Streamlit | Responsive dashboard, controls, and markdown styling |
| **Object Detection** | Ultralytics YOLOv8n | Localizes and counts persons, seats, and equipment |
| **Image Segmentation** | Meta SAM (ViT-B) | Segments designated event/venue zones |
| **Visual QA (VQA)** | Hugging Face BLIP-2 | Converts visual layout and context to descriptive text |
| **Scene Assistant LLM** | Groq LLaMA 3 70B | Interactive scene-aware chatbot using venue data |
| **Spatial Analytics** | NumPy, SciPy, Matplotlib | Computes density estimation, heatmap contours, and charts |
| **Document Export** | FPDF2 | Dynamically compiles findings into a PDF report |
| **Image Pipeline** | OpenCV, Pillow | Image resizing, drawing overlays, and color conversions |

---

## 👥 Contributors & Credits

- **Usbah Saleem** (FA23-BCS-113)
- **Muhammad Huzaifa** (FA23-BCS-143)

**Course**: Computer Vision, BSAI Semester 5, COMSATS University Islamabad  
**Instructor**: Maheen Gul
