# AI-Powered Face Recognition System 🤖📷

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-27338e?logo=OpenCV&logoColor=white)](https://opencv.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

A robust, real-time facial recognition and attendance tracking system. This project integrates state-of-the-art deep learning models to detect, track, and verify faces, providing a seamless user management experience through an interactive web dashboard.

## ✨ Key Features

* **Real-Time Face Tracking:** Utilizes **DeepSort** for high-speed, robust object tracking, preventing ID switching when faces temporarily leave the frame.
* **High-Accuracy Detection & Verification:** Combines **MTCNN** for precise face detection and **DeepFace (Facenet)** for generating robust facial embeddings.
* **Frontal Face Validation:** Custom algorithmic checks ensure only high-quality, frontal faces are processed for embeddings, drastically reducing false positives.
* **Automated Data Augmentation:** Automatically augments user registration images (brightness, contrast, mirroring) to build a resilient recognition profile.
* **Smart Attendance Logging:** Exports attendance directly to an Excel (`.xlsx`) file, complete with timestamps, confidence scores, and **embedded cropped face images** of the recognized individual.
* **Interactive Streamlit Dashboard:** * Live webcam recognition feed.
    * 1-click attendance log viewing and downloading.
    * On-the-fly user registration via a 5-second video capture.
    * Dynamic setting adjustments (recognition thresholds, absence timeouts, and cooldowns).
* **Hardware Acceleration:** Automatic detection and dynamic memory allocation for GPUs to ensure smooth, real-time video processing.



## 🏗️ System Architecture

1.  **Face Detection:** `MTCNN` extracts bounding boxes and facial landmarks.
2.  **Tracking:** `DeepSort` assigns and maintains unique IDs for individuals across consecutive frames.
3.  **Embedding & Matching:** `DeepFace` generates a vector representation of the tracked face, which is compared against a pre-computed database of known embeddings using Cosine Similarity.
4.  **Logging:** Validated matches trigger an entry in the Pandas/Openpyxl-powered Excel ledger.

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.8 or higher installed. If you plan to use GPU acceleration, ensure CUDA and cuDNN are properly configured for TensorFlow/PyTorch.

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/muakbar04/AI-Powered-Face-Recognition-System.git](https://github.com/muakbar04/AI-Powered-Face-Recognition-System.git)
   cd AI-Powered-Face-Recognition-System

```

2. **Create a virtual environment (Recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```


3. **Install dependencies:**
```bash
pip install -r requirements.txt

```



## 💻 Usage

### Launching the Dashboard (Recommended)

The easiest way to interact with the system is through the Streamlit web interface:

```bash
streamlit run app.py

```

*Navigate to the provided `localhost` URL in your browser to view the live feed, register new users, and download attendance logs.*

### Running the Raw Pipeline

If you prefer to run the script without the web UI:

```bash
python facial_recognition_pipeline.py

```

*Press `q` to quit the video stream, or `n` to trigger the CLI-based new user registration process.*

## 📂 Directory Structure

```text
├── app.py                           # Streamlit dashboard and UI logic
├── facial_recognition_pipeline.py   # Core CV, tracking, and embedding logic
├── requirements.txt                 # Project dependencies
├── Faces/                           # Auto-generated directory for storing user images
├── gym_combined_embeddings.pkl      # Serialized dictionary of user face embeddings
└── gym_attendance.xlsx              # Auto-generated attendance ledger

```

## ⚙️ Configuration

You can adjust the system's sensitivity directly from the **Settings** tab in the Streamlit app:

* **Recognition Threshold:** Adjusts strictness for matching faces (Default: `0.8`).
* **Cooldown Minutes:** Prevents spamming the attendance log for a person standing in front of the camera.
* **Absence Threshold:** How many seconds a person must be out of frame before the system considers them "gone".

## 👤 Author

Developed by **muakbar04**