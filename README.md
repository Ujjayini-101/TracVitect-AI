# TRACVITECT AI

<p align="center">
  <img src="frontend/src/assets/logo-2.png" width="240" alt="TracVitect AI Logo">
</p>

<h3 align="center">
  See the Track. Understand the Risk. Act Before the Race.
</h3>

<p align="center">
  AI-powered track-condition intelligence for smarter and earlier pre-race decisions.
</p>

<p align="center">

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=111111)](https://react.dev/)
[![Flask](https://img.shields.io/badge/Flask-Backend-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLOv8-Computer%20Vision-FF0000)](https://github.com/ultralytics/ultralytics)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AI%20Models-FFD21E?logo=huggingface&logoColor=111111)](https://huggingface.co/)
[![Cloudinary](https://img.shields.io/badge/Cloudinary-Media%20Processing-3448C5?logo=cloudinary&logoColor=white)](https://cloudinary.com/)

</p>

---

## 1. What is TracVitect AI?

**TracVitect AI** is an intelligent track-condition decision-support system designed to help racing teams and track-management teams understand the condition of a racing surface **before track problems become race-time disturbances**.

During pre-race inspection, teams traditionally depend heavily on human observation, communication and manual assessment. While human expertise remains essential, subtle cracks, localized road damage or wet/damp regions can be difficult to identify consistently across large amounts of video footage.

TracVitect adds an AI-powered visual intelligence layer to this process.

The system analyzes track footage using computer vision and converts raw video into:

- Localized road-damage detection
- Wet/damp surface segmentation
- Track-aware visual evidence
- Multi-frame validation
- Track-condition risk intelligence
- Risk progression over time
- Future-lap risk prediction
- Actionable recommendations
- Structured PDF reports

### Core Principle

> **AI should not replace race engineers or track-management teams. It should give them another intelligent set of eyes before the race begins.**

---

# 2. The Problem

Track condition can directly influence race readiness, vehicle stability, grip, tyre strategy and driving decisions.

Before a race, racing teams and track-management personnel need to understand whether the racing surface contains localized conditions that could create problems later.

The conventional workflow can be represented as:

```text
Track Footage
      |
      v
Human Inspection
      |
      v
Driver / Marshal Observation
      |
      v
Communication
      |
      v
Decision
```

Every stage depends on human observation and communication.

The challenge is that subtle or localized conditions can be missed, especially when:

- The affected region is small.
- The condition blends into the surrounding road surface.
- The footage contains shadows or reflections.
- Multiple sections of track need to be inspected.
- Conditions change between different points of the track.
- Human inspection must process large amounts of visual information.

### Conditions TracVitect focuses on

| Track Condition | Potential Impact |
|---|---|
| Cracks | Vehicle and tyre risk |
| Road damage / potholes | Unexpected driving-line and vehicle-control issues |
| Wet / damp surface | Grip and tyre-strategy changes |
| Visibility-related conditions | Reduced situational awareness |

The goal is not to remove human expertise.

The goal is to provide **additional evidence before decisions are made**.

---

# 3. Our Solution

TracVitect introduces an AI-powered inspection layer between **track footage** and **race-day decision making**.

Instead of simply asking:

> "Is there a problem?"

TracVitect aims to answer:

> **What condition is present, where is it located, how strong is the evidence, and what should the team consider before the race?**

### From Video to Intelligence

```text
RAW TRACK VIDEO
       |
       v
FRAME EXTRACTION
       |
       v
TRACK-AWARE ANALYSIS
       |
       +----------------------+
       |                      |
       v                      v
ROAD DAMAGE              WET / DAMP
DETECTION                SEGMENTATION
       |                      |
       |                      v
       |               PIXEL-LEVEL MASK
       |                      |
       +----------+-----------+
                  |
                  v
          TEMPORAL VALIDATION
                  |
                  v
           RISK INTELLIGENCE
                  |
                  v
          AI RECOMMENDATIONS
                  |
                  v
             PDF REPORT
```

This transforms raw visual information into structured track-condition intelligence.

---

# 4. Why TracVitect Matters

The key idea behind TracVitect is **earlier awareness**.

A track-management team should not have to discover every condition only after it becomes operationally important.

TracVitect is designed to help teams:

- Inspect track footage systematically.
- Identify localized road conditions.
- Detect wet/damp surface regions.
- Validate visual evidence across frames.
- Understand risk progression.
- Identify potentially affected areas earlier.
- Generate structured analysis for review.
- Support precautionary decisions before the race.

### Human Expertise + AI Intelligence

```text
             HUMAN EXPERTISE
                    +
          AI TRACK INTELLIGENCE
                    |
                    v
        BETTER PRE-RACE DECISIONS
```

TracVitect is therefore positioned as a **decision-support system**, not a replacement for race engineers or track officials.

---

# 5. How TracVitect Works

The current processing pipeline consists of several coordinated stages.

## Stage 1 — Video Input

A track or formation-lap video is uploaded to the application.

Supported video processing is handled through the backend pipeline.

## Stage 2 — Frame Extraction

The video is processed into frames so that representative sections of the track can be analyzed.

The project includes dedicated frame-extraction logic inside:

```text
backend/ai/extract_frames.py
```

## Stage 3 — Track-Aware Analysis

The system uses track/road-surface localization logic to focus computer-vision analysis on the relevant racing surface.

```text
backend/ai/track_roi.py
```

## Stage 4 — Road-Damage Detection

The road-damage pipeline analyzes the track for conditions such as:

- Cracks
- Potholes
- Road damage

The relevant implementation is maintained separately from the wetness pipeline:

```text
backend/ai/detect_road_damage.py
```

## Stage 5 — Wet/Damp Surface Segmentation

Wetness is treated differently from road damage.

Instead of depending only on rectangular bounding boxes, the wetness pipeline uses a segmentation model capable of producing pixel-level masks.

Current model asset:

```text
backend/models/wet_surface_yolov8_seg.pt
```

Implementation:

```text
backend/ai/detect_weather.py
```

## Stage 6 — Evidence Validation

Detected conditions are evaluated using track-aware and multi-frame processing so that the system does not rely entirely on one isolated frame.

## Stage 7 — Risk Intelligence

The detected track conditions are converted into structured risk information.

```text
backend/ai/risk_score.py
```

## Stage 8 — Recommendations

The detected conditions are converted into actionable recommendations.

```text
backend/ai/recommendations.py
```

## Stage 9 — Visualization and Reporting

The frontend presents:

- Current risk score
- Condition indicators
- Future-lap prediction
- Risk-over-time graph
- Event timeline
- AI recommendations
- Processed video

The backend also generates structured PDF analysis reports.

---

# 6. AI Architecture

TracVitect uses specialized computer-vision paths rather than forcing one model to perform every task.

```mermaid
flowchart TD

A[TRACVITECT AI] --> B[Road Damage]
A --> C[Weather / Wetness]

B --> D[YOLOv8 Road-Damage Model]
D --> E[Crack / Pothole Detection]

C --> F[YOLOv8-Seg Wetness Model]
F --> G[Pixel-Level Wet Surface Mask]

G --> H[Track ROI]
G --> I[Model Confidence]

H --> J[Valid Wet Pixel Coverage]
I --> J

J --> K[Temporal Confirmation]

E --> L[Risk Calculation]
K --> L

L --> M[Existing Frontend]
L --> N[Recommendations]
L --> O[PDF Report]
```

### Why two vision paths?

Road damage and wetness are visually different problems.

Road damage can often be represented as localized objects or regions.

Wetness, however, may have irregular boundaries and occupy only part of the visible road surface.

Therefore:

```text
Road Damage
     |
     v
YOLOv8 Detection
     |
     v
Crack / Pothole
```

while:

```text
Wet / Damp Surface
       |
       v
YOLOv8-Segmentation
       |
       v
Pixel-Level Mask
       |
       v
Track-Aware Wet Coverage
```

This separation allows each model to focus on its specific visual task.

---

# 7. Wetness Detection Architecture

Wetness is not always a clearly defined object.

A wet region can have:

- Irregular boundaries
- Different shapes
- Partial track coverage
- Reflections
- Shadows
- Small localized regions

For this reason, TracVitect uses segmentation for wet/damp surface analysis.

```text
YOLOv8-Seg
     |
     v
Wet Surface Mask
     |
     +-------------------+
     |                   |
     v                   v
Track ROI           Confidence
     |                   |
     +---------+---------+
               |
               v
       Valid Wet Coverage
               |
               v
      Temporal Confirmation
               |
               v
        Wetness Evidence
               |
               v
          Risk Score
```

The important distinction is:

> **The wetness model provides a pixel-level representation of the affected surface rather than only a rectangular bounding box.**

---

# 8. 🤗 Hugging Face Integration

## Why Hugging Face?

🤗 Hugging Face is an important part of the project's AI model ecosystem.

TracVitect uses the Hugging Face ecosystem for accessing and working with computer-vision model resources and pretrained model assets.

This allows the project to:

- Access existing AI model resources.
- Experiment with pretrained computer-vision architectures.
- Integrate model weights into a custom inference pipeline.
- Iterate faster during development.
- Keep model experimentation separate from the application layer.

### Model Ecosystem

```mermaid
flowchart LR

HF[Hugging Face Model Ecosystem]

HF --> A[YOLOv8 Road-Damage Model]
HF --> B[YOLOv8-Seg Wetness Model]

A --> C[Crack / Pothole Detection]
B --> D[Wet / Damp Pixel Segmentation]

C --> E[TracVitect AI]
D --> E
```

### Current wetness model asset

```text
backend/models/wet_surface_yolov8_seg.pt
```

This model is integrated into the existing Python/OpenCV inference pipeline rather than replacing the rest of the TracVitect architecture.

---

# 9. From Detection to Decision

TracVitect is not designed to stop at object detection.

The system follows a broader intelligence pipeline:

```text
DETECT
   |
   v
LOCALIZE
   |
   v
VALIDATE
   |
   v
QUANTIFY
   |
   v
INTERPRET
   |
   v
ACT
```

### Example: Wet Surface

```text
Wet Region Detected
        |
        v
Located on Relevant Track Surface
        |
        v
Evidence Validated Across Frames
        |
        v
Affected Surface Quantified
        |
        v
Risk Intelligence Generated
        |
        v
Recommendation Presented
```

This is the core distinction between a generic computer-vision demo and TracVitect's intended workflow.

| Generic Vision System | TracVitect AI |
|---|---|
| Raw detections | Track-condition intelligence |
| Single-frame evidence | Multi-frame validation |
| Generic image analysis | Track-aware analysis |
| Bounding-box focused | Pixel-level wetness segmentation |
| Detection output | Risk + recommendations + report |

---

# 10. Risk Intelligence

TracVitect converts detected track conditions into a visual risk representation.

The dashboard provides:

### Current Risk

A summarized view of the current track-condition risk.

### Risk Over Time

A timeline showing how detected risk changes during the analyzed video.

### Future Lap Prediction

A visual estimate of projected risk for upcoming laps based on analyzed track conditions.

### Event Timeline

Important detected events are presented chronologically so the user can understand when and where conditions were observed.

### Recommendations

The system provides AI-generated recommendations based on detected track conditions.

---

# 11. Application Dashboard

The React frontend provides a unified analysis dashboard for monitoring processed track footage, risk intelligence, lap predictions, recommendations, and analysis reports.

## Dashboard Overview

The application interface is designed to give race teams and track-management personnel a centralized view of the AI-generated track-condition intelligence.

### Main Dashboard

<p align="center">
  <img src="backend/uploads/Tracvitect-UI1.png" width="100%" alt="TracVitect AI Application Dashboard"/>
</p>

### Track Analysis & Intelligence

<p align="center">
  <img src="backend/uploads/Tracvitect-UI2.png" width="100%" alt="TracVitect AI Track Analysis Dashboard"/>
</p>

The dashboard brings together:

- Processed track video
- Current track-condition risk
- Future lap prediction
- Risk progression over time
- Event timeline
- Recommendations
- Analysis reports
- Session information
- Navigation for different analysis modules

> **The dashboard is designed to turn complex computer-vision results into a clear interface that helps teams understand track conditions and make informed decisions before the race.**

The frontend is implemented using:

```text
ReactJS
Tailwind CSS
JavaScript
Vite
```

---

# 12. Current Application Capabilities

The current application combines computer vision, backend processing and an interactive frontend.

| Capability | Implementation |
|---|---|
| Track video processing | Python + OpenCV |
| Frame extraction | OpenCV pipeline |
| Road-damage detection | YOLOv8-based model |
| Crack / pothole detection | Computer vision |
| Wet/damp detection | YOLOv8-Seg |
| Wetness localization | Pixel-level segmentation |
| Track localization | ROI processing |
| Temporal validation | Multi-frame analysis |
| Risk calculation | Python backend |
| Risk visualization | React frontend |
| Future-lap prediction | React visualization + backend analysis |
| AI recommendations | Recommendation engine |
| PDF reporting | Backend report generation |
| Processed video delivery | Cloudinary |
| API | Flask |

---

# 13. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | ReactJS | Interactive dashboard |
| Frontend Styling | Tailwind CSS | UI styling |
| Build Tool | Vite | Frontend development/build |
| Backend | Python | AI and processing pipeline |
| API | Flask | Backend API |
| Computer Vision | OpenCV | Video/frame processing |
| Road Damage AI | YOLOv8 | Crack / pothole detection |
| Wetness AI | YOLOv8-Seg | Pixel-level wet/damp segmentation |
| Model Ecosystem | Hugging Face | Model and weight ecosystem |
| Media Processing | Cloudinary | Processed video handling |
| Reporting | Python PDF pipeline | Analysis reports |
| Future Authentication | Firebase Authentication | Planned user authentication |
| Future Database | Firebase Firestore | Planned session/history storage |

---

# 14. Repository Structure

The repository is organized around separate frontend, backend, AI and routing layers.

```text
TRACVITECT-AI/
│
├── .venv/
│
├── backend/
│   │
│   ├── ai/
│   │   ├── __pycache__/
│   │   ├── detect_road_damage.py
│   │   ├── detect_weather.py
│   │   ├── extract_frames.py
│   │   ├── models.py
│   │   ├── recommendations.py
│   │   ├── risk_score.py
│   │   └── track_roi.py
│   │
│   ├── models/
│   │   └── wet_surface_yolov8_seg.pt
│   │
│   ├── processed/
│   │
│   ├── routes/
│   │   ├── __pycache__/
│   │   ├── analysis.py
│   │   ├── report.py
│   │   └── upload.py
│   │
│   ├── uploads/
│   │
│   ├── venv/
│   │
│   ├── .env
│   ├── app.py
│   ├── requirements.txt
│   ├── run_output.txt
│   ├── test_health.py
│   ├── test_phase2.py
│   ├── test_pipeline.py
│   ├── test_wetness_pipeline.py
│   ├── validate_pipeline.py
│   ├── verify_demo.py
│   ├── verify_result.json
│   └── yolov8n.pt
│
├── frontend/
│   │
│   ├── dist/
│   ├── node_modules/
│   │
│   ├── public/
│   │
│   ├── src/
│   │   ├── assets/
│   │   │
│   │   ├── components/
│   │   │   ├── LapPredictionModal.jsx
│   │   │   ├── RecommendationModal.jsx
│   │   │   ├── RiskGauge.jsx
│   │   │   ├── RiskGraph.jsx
│   │   │   ├── SessionInfoModal.jsx
│   │   │   ├── Sidebar.jsx
│   │   │   └── VideoPlayer.jsx
│   │   │
│   │   ├── pages/
│   │   │   └── Dashboard.jsx
│   │   │
│   │   ├── services/
│   │   │   └── api.js
│   │   │
│   │   ├── App.css
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── .gitignore
│   ├── eslint.config.js
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   ├── README.md
│   └── vite.config.js
│
├── .gitignore
└── README.md
```

### Important repository note

Generated/runtime directories such as:

```text
__pycache__/
.pytest_cache/
node_modules/
dist/
venv/
.venv/
```

should normally remain excluded from version control through `.gitignore`.

Sensitive configuration such as:

```text
.env
```

must never contain committed API keys, credentials or private secrets.

---

# 15. Backend Architecture

The backend is separated into AI processing, routing and application layers.

```mermaid
flowchart TD

A[app.py] --> B[routes/upload.py]
A --> C[routes/analysis.py]
A --> D[routes/report.py]

C --> E[ai/extract_frames.py]
C --> F[ai/track_roi.py]

E --> G[ai/detect_road_damage.py]
E --> H[ai/detect_weather.py]

G --> I[ai/risk_score.py]
H --> I

I --> J[ai/recommendations.py]

J --> K[Processed Analysis]
K --> L[PDF Report]
K --> M[Processed Video]
```

This separation allows the AI pipeline to evolve without requiring a complete rewrite of the application interface.

---

# 16. Frontend Architecture

The frontend follows a component-based React architecture.

```mermaid
flowchart TD

A[App.jsx] --> B[Dashboard.jsx]

B --> C[VideoPlayer.jsx]
B --> D[RiskGauge.jsx]
B --> E[RiskGraph.jsx]
B --> F[LapPredictionModal.jsx]
B --> G[RecommendationModal.jsx]
B --> H[SessionInfoModal.jsx]
B --> I[Sidebar.jsx]

B --> J[services/api.js]
```

The dashboard combines the output from the backend into a single decision-support interface.

---

# 17. Demo

## From Raw Track Footage to Track Intelligence

The demonstration shows the complete workflow:

```text
TRACK VIDEO
     |
     v
FRAME EXTRACTION
     |
     v
AI COMPUTER VISION
     |
     +--------------------+
     |                    |
     v                    v
ROAD DAMAGE          WET SURFACE
DETECTION            SEGMENTATION
     |                    |
     +---------+----------+
               |
               v
       TRACK-AWARE VALIDATION
               |
               v
         RISK INTELLIGENCE
               |
               v
         RECOMMENDATIONS
               |
               v
             REPORT
```

### Demo Video

The project demo video is stored within the backend upload directory.

```text
backend/uploads/
```
<video controls width="100%">
  <source src="backend/uploads/demo.mp4" type="video/mp4">
  Your browser does not support embedded video.
</video>


GitHub does not render the video directly due to repository/file-size limitations, provided the hosted demo link here:
**Demo:** [view demo video](https://drive.google.com/file/d/1bwSy3yLk_TSq5XzD_-s_cJMRZzw2WRR7/view?usp=sharing)

---

# 19. Decision Intelligence

TracVitect is designed to convert computer-vision evidence into structured information.

| Intelligence | Meaning |
|---|---|
| Wetness | Wet/damp surface evidence |
| Road Damage | Crack / pothole evidence |
| Localization | Where the condition occurs |
| Temporal Evidence | Whether the condition persists |
| Risk | Overall track-condition risk |
| Prediction | Projected future-lap risk |
| Recommendation | Suggested precaution |
| Report | Structured analysis summary |

The objective is not simply to produce more detections.

The objective is to provide **better information before the race**.

---

# 20. Future Roadmap

TracVitect is designed to evolve beyond formation-lap video analysis into a broader track-intelligence platform.

## Phase 1 — Image-Based Track Analysis

Allow users to upload individual track images and obtain detailed condition analysis.

## Phase 2 — Spatial Heatmaps

Generate heatmaps showing where different track conditions are concentrated.

```text
TRACK IMAGE
     |
     v
AI ANALYSIS
     |
     v
CONDITION MAP
     |
     v
HEATMAP + OVERLAY
     |
     v
STRUCTURED REPORT
```

## Phase 3 — Firebase Authentication

Introduce secure user authentication.

Planned capability:

```text
User
 |
 v
Firebase Authentication
 |
 v
Secure Application Access
```

## Phase 4 — Firebase Firestore

Store:

- User profiles
- Analysis sessions
- Track metadata
- Previous reports
- Session history

## Phase 5 — Real-Time Driver Intelligence

Integrate the computer-vision system with driver dashcams.

```text
DRIVER DASHCAM
       |
       v
REAL-TIME VIDEO
       |
       v
AI TRACK ANALYSIS
       |
       v
LIVE TRACK CONDITIONS
       |
       +----------------+
       |                |
       v                v
    DRIVER       RACE MANAGEMENT
```

This can reduce dependence on manually communicating every track condition from management to the driver.

---
# 21. Long-Term Vision

TracVitect is designed to evolve through three stages — from **pre-race video analysis**, to **spatial image intelligence**, and ultimately to **real-time driver assistance**.

```mermaid
flowchart LR

    %% =========================
    %% NOW
    %% =========================

    subgraph NOW["NOW"]
        direction TB

        NOW_TITLE["Video-Based Track Analysis"]

        NOW1["Crack / Pothole Detection"]
        NOW2["Wet / Damp Segmentation"]
        NOW3["Risk Intelligence"]
        NOW4["Recommendations & Reports"]

        NOW_TITLE --> NOW1
        NOW1 --> NOW2
        NOW2 --> NOW3
        NOW3 --> NOW4
    end


    %% =========================
    %% NEXT
    %% =========================

    subgraph NEXT["NEXT"]
        direction TB

        NEXT_TITLE["Image-Based Track Analysis"]

        NEXT1["Spatial Analysis"]
        NEXT2["Heatmaps"]
        NEXT3["Condition Overlays"]
        NEXT4["Firebase Authentication"]
        NEXT5["Firebase Firestore"]
        NEXT6["Persistent Session History"]

        NEXT_TITLE --> NEXT1
        NEXT1 --> NEXT2
        NEXT2 --> NEXT3
        NEXT3 --> NEXT4
        NEXT4 --> NEXT5
        NEXT5 --> NEXT6
    end


    %% =========================
    %% FUTURE
    %% =========================

    subgraph FUTURE["FUTURE"]
        direction TB

        FUTURE_TITLE["Real-Time Driver Intelligence"]

        FUTURE1["Driver Dashcam Integration"]
        FUTURE2["Continuous AI Detection"]
        FUTURE3["Shared Driver + Management Intelligence"]

        FUTURE_TITLE --> FUTURE1
        FUTURE1 --> FUTURE2
        FUTURE2 --> FUTURE3
    end


    NOW --> NEXT
    NEXT --> FUTURE


    %% =========================
    %% STYLING
    %% =========================

    classDef nowTitle fill:#111111,stroke:#eeeeee,color:#ffffff,stroke-width:2px;
    classDef nowNode fill:#222222,stroke:#eeeeee,color:#ffffff;

    classDef nextTitle fill:#160000,stroke:#eeeeee,color:#ffffff,stroke-width:2px;
    classDef nextNode fill:#250000,stroke:#eeeeee,color:#ffffff;

    classDef futureTitle fill:#5b0b45,stroke:#ff2b6d,color:#ffffff,stroke-width:2px;
    classDef futureNode fill:#6d0d50,stroke:#ff2b6d,color:#ffffff;

    class NOW_TITLE nowTitle;
    class NOW1,NOW2,NOW3,NOW4 nowNode;

    class NEXT_TITLE nextTitle;
    class NEXT1,NEXT2,NEXT3,NEXT4,NEXT5,NEXT6 nextNode;

    class FUTURE_TITLE futureTitle;
    class FUTURE1,FUTURE2,FUTURE3 futureNode;


# 22. What Makes TracVitect Different?

## Track-Aware Analysis

The system focuses computer-vision reasoning on the relevant racing surface.

## Specialized AI Models

Different visual problems use specialized model paths:

```text
YOLOv8
   |
   +--> Road Damage
         Crack / Pothole

YOLOv8-Seg
   |
   +--> Wet / Damp Surface
         Pixel-Level Mask
```

## Pixel-Level Wetness

Wet surfaces are represented using segmentation masks instead of relying exclusively on bounding boxes.

## Multi-Frame Evidence

Conditions are evaluated across video frames rather than treating every isolated prediction as final evidence.

## Risk Intelligence

Detections are transformed into:

```text
Detection
    |
    v
Evidence
    |
    v
Risk
    |
    v
Recommendation
    |
    v
Report
```

## Built for Race Operations

The central question is:

> **What does this track condition mean for the team, and what can they do about it before the race?**

---

# 23. Engineering Philosophy

TracVitect follows a simple principle:

> **Detection is only the beginning.**

A useful track-intelligence system needs to answer four questions:

```text
WHAT?
What condition was detected?

       |

WHERE?
Where is the condition located?

       |

HOW STRONG?
Is the evidence sufficiently reliable and persistent?

       |

SO WHAT?
What should the team know or consider doing?
```

This philosophy moves TracVitect from a basic computer-vision detector toward a practical **track-condition decision-support system**.

---

# 24. Testing and Validation

The backend repository contains dedicated validation and testing scripts.

```text
backend/
├── test_health.py
├── test_phase2.py
├── test_pipeline.py
├── test_wetness_pipeline.py
├── validate_pipeline.py
└── verify_demo.py
```

These scripts are used during development to validate different parts of the processing pipeline.

The project also maintains verification output:

```text
backend/verify_result.json
```

---

# 25. Running the Project

## Backend

Navigate to the backend directory:

```bash
cd backend
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure required environment variables in:

```text
backend/.env
```

Start the Flask backend:

```bash
python app.py
```

---

## Frontend

Open a second terminal:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

The frontend will then connect to the configured backend API.

---

# 26. Security Notes

Do not commit private credentials to the repository.

The following should remain private:

```text
backend/.env
API keys
Cloudinary credentials
Private service credentials
Firebase credentials
```

Use `.gitignore` to prevent sensitive files and generated artifacts from being committed.

---

# 27. Planned Platform Layer

The next platform phase is planned to introduce:

| Planned Feature | Technology |
|---|---|
| User Authentication | Firebase Authentication |
| Session Storage | Firebase Firestore |
| User Profiles | Firebase Firestore |
| Analysis History | Firebase Firestore |
| Persistent Reports | Firebase Storage / application storage layer |

These are **planned platform capabilities**, while the current project focuses primarily on the AI-powered track-analysis pipeline.

---

# 28. Project Goal

TracVitect AI aims to make pre-race track inspection:

**More systematic.**

**More localized.**

**More evidence-driven.**

**More actionable.**

The objective is simple:

> **Give racing teams and track-management teams better track intelligence before the race starts.**

---

# 29. Team

## TracVitect AI

Built with a focus on:

- Artificial Intelligence
- Computer Vision
- Racing Technology
- Track Intelligence
- Decision Support
- Practical AI Engineering

---

# 30. Final Vision

<p align="center">

<strong>SEE THE TRACK.</strong>

<br>

<strong>UNDERSTAND THE RISK.</strong>

<br>

<strong>ACT BEFORE THE RACE.</strong>

<br><br>

<strong>TRACVITECT AI</strong>

</p>

---

## Repository Links

| Resource | Link |
|---|---|
| Source Code | [view repo link](https://github.com/Nisha-Mallick/TracVitect-AI)|
| Demo Video | [view demo video](https://drive.google.com/file/d/1bwSy3yLk_TSq5XzD_-s_cJMRZzw2WRR7/view?usp=sharing) |
| Live Application | `NA` |
| Project Presentation | [View PPT](https://docs.google.com/presentation/d/1x3d-R0y3KCYN5KfVOMJI8f3dX5etSGY8xoT_uGReeng/edit?usp=sharing) |

---

<p align="center">
  <sub>TRACVITECT AI — AI-powered track-condition intelligence for smarter pre-race decisions.</sub>
</p>