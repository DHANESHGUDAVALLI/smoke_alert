# 🚨 Smoke Alert System

> A computer-vision safety monitoring application for detecting smoking/cigarette activity from live camera feeds and uploaded media, with real-time alerts, statistics, and detection logs.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red?logo=opencv)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io/)

## 📌 Overview

**Smoke Alert System** is a real-time computer-vision application designed to identify smoking-related activity and provide an immediate visual/audio alert.

The application supports multiple input modes, including:

- 📹 Live camera
- 🖼️ Image upload
- 🎬 Video upload

The dashboard provides detection statistics, confidence information, FPS monitoring, and logs. When smoking or cigarette detections are identified, the application can trigger an alert.

## 🎯 Problem Statement

Smoking in restricted environments such as workplaces, educational institutions, hospitals, public facilities, and industrial areas can create safety, health, and compliance concerns.

Traditional monitoring depends heavily on manual observation. This project explores an automated computer-vision approach that can continuously analyze visual input and surface potential smoking events.

## ✨ Key Features

- 📹 **Live camera monitoring**
- 🖼️ **Image-based analysis**
- 🎬 **Video-based analysis**
- 🔍 **Smoking/cigarette detection**
- 🚨 **Configurable alerts**
- 🔊 **Audio alert support**
- 📊 **Real-time statistics**
- 🚀 **FPS monitoring**
- 📋 **Detection history and logs**
- 🎚️ **Confidence threshold configuration**
- 🧾 **Detection details including confidence and bounding box**
- 🖥️ **Interactive Streamlit dashboard**

## 🔄 How It Works

```text
Camera / Image / Video
          ↓
   Frame Extraction
          ↓
 Computer Vision Model
          ↓
 Detection + Confidence
          ↓
 ┌────────┴─────────┐
 ↓                  ↓
Smoking/Cigarette   No Detection
 ↓
Alert + Statistics + Logs
```

For live camera input, frames are continuously processed, annotated, displayed, and added to the application's detection history. The dashboard tracks total detections, smoking detections, cigarette detections, and average FPS.

## 🖥️ Dashboard

The application is organized around three primary areas:

### 📹 Detection

Live or uploaded media is analyzed and annotated with detected objects.

### 📊 Analytics

Detection counts and performance information are presented for monitoring.

### 📋 Logs

Detection history can be reviewed as part of the monitoring workflow.

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Detection | Computer-vision detection model integrated in the application |
| Alerts | Audio alert (`alert.mp3`) |
| Input | Camera / Image / Video |

## 📂 Project Structure

```text
smoke_alert/
├── static/
├── templates/
├── app.py
├── alert.mp3
└── .gitignore
```

## ⚙️ Installation

```bash
git clone https://github.com/DHANESHGUDAVALLI/smoke_alert.git
cd smoke_alert

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install streamlit opencv-python numpy
```

Install the remaining dependencies required by the detection model used by your local version of `app.py`.

## ▶️ Run the Application

```bash
streamlit run app.py
```

Open the Streamlit URL shown in the terminal.

## 🎛️ Typical Workflow

1. Start the application.
2. Select the desired input mode.
3. Configure the detection confidence threshold.
4. Start live monitoring or upload media.
5. Review annotated detections.
6. Monitor FPS and detection counts.
7. Review detection details/logs.
8. Respond to alerts when required.

## 🌍 Real-World Applications

Potential applications include:

- 🚭 Smoke-free workplace monitoring
- 🏫 Educational institutions
- 🏥 Healthcare facilities
- 🏭 Industrial environments
- 🏢 Corporate facilities
- 🚉 Public infrastructure
- 🏨 Hospitality environments

## 🔐 Responsible Deployment

This system should be treated as a **monitoring and alerting aid**, not as a sole basis for disciplinary or legal decisions.

Production deployments should consider:

- Privacy and consent
- Camera placement and access controls
- False positives and false negatives
- Model validation in the target environment
- Secure retention/deletion of captured data
- Human review for consequential decisions

## 🚀 Future Enhancements

- Cloud-based monitoring
- Multi-camera support
- Event notifications through email/SMS
- Persistent database logging
- Role-based dashboards
- Model performance analytics
- Edge-device deployment
- Configurable alert policies
- Historical trend visualization
- Improved detection model and calibration
- Containerized deployment

## 🔗 Repository

[View Smoke Alert System on GitHub](https://github.com/DHANESHGUDAVALLI/smoke_alert)

## 👨‍💻 Author

**Dhanesh Gudavalli**

If this project is useful, consider giving the repository a ⭐.
