import streamlit as st
import cv2
import pandas as pd
import numpy as np
import os
import time
from datetime import datetime, timedelta
from collections import defaultdict, deque
import pickle
import shutil
from PIL import Image
import logging
from deepface import DeepFace
from mtcnn import MTCNN
from deep_sort_realtime.deepsort_tracker import DeepSort

from facial_recognition_pipeline import (
    FaceRecognitionPipeline,
    PipelineConfig,
    extract_frames,
    load_combined_embeddings,
    cosine_similarity,
    append_to_excel,
    combine_embedding_pkls,
    logger,
    is_frontal_face
)

def get_last_attendance_time(file_path, person_name):
    if os.path.exists(file_path):
        try:
            df = pd.read_excel(file_path)
            df = df[df["Member Name"] == person_name]
            if not df.empty:
                return pd.to_datetime(df["Time"].max())
        except Exception as e:
            logging.warning(f"Error reading last attendance time for {person_name}: {e}")
    return None

st.set_page_config(
    page_title="Face Recognition Attendance System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .reportview-container {
        margin-top: -2em;
    }
    #MainMenu {visibility: hidden;}
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    #stDecoration {display:none;}
    .css-18e3th9 {
        padding-top: 0rem;
        padding-bottom: 10rem;
    }
    .css-1d391kg {
        padding-top: 3.5rem;
        padding-right: 1rem;
        padding-bottom: 3.5rem;
        padding-left: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_app():
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.config = PipelineConfig(
            embedding_model="Facenet",
            detector_backend="mtcnn",
            threshold=0.8,
            min_images_per_person=5,
            cooldown_minutes=1,
            frame_absence_threshold_seconds=2,
            max_verification_attempts=5
        )
        st.session_state.pipeline = FaceRecognitionPipeline(
            base_path="Faces",
            config=st.session_state.config
        )
        st.session_state.combined_embeddings_file = "gym_combined_embeddings.pkl"
        st.session_state.known_embeddings = load_combined_embeddings(st.session_state.combined_embeddings_file)
        st.session_state.attendance_file = "gym_attendance.xlsx"
        st.session_state.next_log_available_after = defaultdict(lambda: datetime.min)
        st.session_state.logged_status_for_entry = defaultdict(lambda: False)
        st.session_state.detector = MTCNN()
        st.session_state.tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=0.7)
        st.session_state.track_id_to_name = {}
        st.session_state.track_verification_attempts = defaultdict(int)
        st.session_state.last_drawn_faces = []

        # Ensure directories exist
        os.makedirs("Faces", exist_ok=True)

initialize_app()

with st.sidebar:
    st.title("Navigation")
    page = st.radio("Go to", ["Live Recognition", "Attendance Log", "User Management", "Settings"])

    st.title("System Status")
    st.info(f"{len(st.session_state.known_embeddings)} users registered.")
    if os.path.exists(st.session_state.attendance_file):
        try:
            df_attendance = pd.read_excel(st.session_state.attendance_file)
            st.info(f"{len(df_attendance)} attendance records found.")
        except Exception:
            st.warning("Could not read attendance file.")
    else:
        st.info("No attendance records yet.")


if page == "Live Recognition":
    st.title("Live Face Recognition")
    st.write("The system will detect faces from the webcam feed and mark attendance.")

    run = st.checkbox('Run Recognition', value=True)
    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0)

    FRAME_SKIP_RATE = 3 # Process one frame every n frames to reduce load
    frame_counter = 0
    next_log_available_after = st.session_state.next_log_available_after
    logged_status_for_entry = st.session_state.logged_status_for_entry
    attendance_file = st.session_state.attendance_file
    known_embeddings = st.session_state.known_embeddings
    config = st.session_state.config
    detector = st.session_state.detector
    tracker = st.session_state.tracker
    track_id_to_name = st.session_state.track_id_to_name
    track_verification_attempts = st.session_state.track_verification_attempts
    last_drawn_faces = st.session_state.last_drawn_faces

    if not cap.isOpened():
        st.error("Could not open webcam. Please check camera permissions.")
    else:
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to grab frame from camera. Please restart the app.")
                break
            frame_counter += 1
            if frame_counter % FRAME_SKIP_RATE == 0:
                now = datetime.now()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last_drawn_faces.clear()
                try:
                    detected_faces = detector.detect_faces(frame_rgb)
                    detections_for_tracker = []
                    for face_data in detected_faces:
                        if face_data['confidence'] < 0.95:
                            continue
                        if not is_frontal_face(face_data.get("keypoints", {})):
                            continue
                        x, y, w, h = face_data['box']
                        x, y = max(0, x), max(0, y)
                        w, h = min(w, frame_rgb.shape[1] - x), min(h, frame_rgb.shape[0] - y)
                        if w * h < 40 * 40:
                            continue
                        detections_for_tracker.append(([x, y, w, h], face_data['confidence'], 'face'))
                    tracks = tracker.update_tracks(detections_for_tracker, frame=frame_rgb)
                    active_track_ids = set(track.track_id for track in tracks if track.is_confirmed())
                    for track_id in list(track_id_to_name.keys()):
                        if track_id not in active_track_ids:
                            track_id_to_name.pop(track_id, None)
                            track_verification_attempts.pop(track_id, None)
                    for track in tracks:
                        if not track.is_confirmed():
                            continue
                        track_id = track.track_id
                        ltrb = track.to_ltrb()
                        x, y, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
                        w, h = x2 - x, y2 - y
                        box = (x, y, w, h)
                        if track_id not in track_id_to_name:
                            if track_verification_attempts[track_id] < config.max_verification_attempts:
                                track_verification_attempts[track_id] += 1
                                face_img = frame_rgb[y:y+h, x:x+w]
                                if face_img.size > 0:
                                    try:
                                        emb_result = DeepFace.represent(img_path=face_img, model_name=config.embedding_model, detector_backend="skip", enforce_detection=False)
                                        if emb_result:
                                            emb = np.array(emb_result[0]["embedding"])
                                            emb /= np.linalg.norm(emb)
                                            best_name, best_score = "Unverified", -1.0
                                            for name, known_emb in known_embeddings.items():
                                                sim = cosine_similarity(emb, known_emb)
                                                if sim > best_score:
                                                    best_score, best_name = sim, name
                                            if best_score >= config.threshold:
                                                track_id_to_name[track_id] = (best_name, best_score)
                                                del track_verification_attempts[track_id]
                                    except Exception as e:
                                        logger.debug(f"Recognition attempt failed for track {track_id}: {e}")
                            elif track_id not in track_id_to_name:
                                track_id_to_name[track_id] = ("Unverified", 0.0)
                                del track_verification_attempts[track_id]
                        label = f"ID: {track_id} Verifying..."
                        display_color = (255, 165, 0)
                        if track_id in track_id_to_name:
                            best_name, best_score = track_id_to_name[track_id]
                            if best_name != "Unverified":
                                display_color = (0, 255, 0)
                                label = f"ID: {track_id} {best_name} ({best_score:.2f})"
                                if now >= next_log_available_after[best_name] and not logged_status_for_entry[best_name]:
                                    record = {"Member Name": best_name, "Time": now.strftime("%Y-%m-%d %H:%M:%S"), "Confidence": round(best_score, 4)}
                                    face_img_for_log = frame_rgb[y:y+h, x:x+w]
                                    append_to_excel(attendance_file, record, face_img_for_log)
                                    logger.info(f"Logged: {record['Member Name']} at {record['Time']}")
                                    logged_status_for_entry[best_name] = True
                                if logged_status_for_entry[best_name]:
                                    label += " (Logged)"
                            else:
                                label = f"Unverified #{track_id}"
                                display_color = (0, 0, 255)
                        last_drawn_faces.append((box, label, display_color))
                except Exception as e:
                    logging.error(f"Recognition error: {e}")
            for box, label, color in last_drawn_faces:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame)
        cap.release()


elif page == "Attendance Log":
    st.title("Attendance Log")
    if os.path.exists(st.session_state.attendance_file):
        try:
            df = pd.read_excel(st.session_state.attendance_file)
            st.dataframe(df.style.set_properties(**{'text-align': 'left'}).set_table_styles([dict(selector='th', props=[('text-align', 'left')])]))

            with open(st.session_state.attendance_file, "rb") as file:
                st.download_button(
                    label="Download Attendance as Excel",
                    data=file,
                    file_name="gym_attendance.xlsx",
                    mime="application/vnd.ms-excel"
                )
        except Exception as e:
            st.error(f"Failed to load attendance file: {e}")
    else:
        st.warning("No attendance records found.")

elif page == "User Management":
    st.title("User Management")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("Register New User via Video")
        new_user_name = st.text_input("Enter New User's Name", key="new_user_name_input")

        if st.button("Start 5-Second Video Recording"):
            if not new_user_name:
                st.warning("Please enter a name for the new user before recording.")
            else:
                video_filename = f"{new_user_name}_temp_video.avi"
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("Cannot open webcam.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if fps == 0: fps = 30 # Fallback
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    out = cv2.VideoWriter(video_filename, fourcc, fps, (int(cap.get(3)), int(cap.get(4))))
                    start_time = time.time()
                    st.info("Recording... Look at the camera.")
                    recording_placeholder = st.empty()
                    while time.time() - start_time < 5:
                        ret, frame = cap.read()
                        if not ret:
                            st.error("Failed to capture frame.")
                            break
                        out.write(frame)
                        remaining = 5 - (time.time() - start_time)
                        display_frame = frame.copy()
                        cv2.putText(display_frame, f"Recording: {remaining:.1f}s", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                        recording_placeholder.image(display_frame)
                    out.release()
                    cap.release()
                    recording_placeholder.empty()
                    st.success(f"Recording complete. Video saved as {video_filename}")
                    with st.spinner(f"Processing video for {new_user_name}... This may take a moment."):
                        try:
                            st.write("Step 1: Extracting frames from video...")
                            extract_frames(video_filename, user_name=new_user_name, output_base=st.session_state.pipeline.base_path)
                            st.write("Step 2: Augmenting extracted images...")
                            st.session_state.pipeline.augment_single_person(new_user_name)
                            st.write("Step 3: Generating face embedding...")
                            new_user_dir = st.session_state.pipeline.person_dir / new_user_name
                            avg_embedding, num_accepted = st.session_state.pipeline.get_average_embedding(new_user_dir, st.session_state.detector)
                            if avg_embedding is not None:
                                st.write("Step 4: Appending new user's embedding to gym_combined_embeddings.pkl...")
                                st.info(f"{num_accepted} images were used for generating the embedding.")
                                combined_path = "gym_combined_embeddings.pkl"
                                if os.path.exists(combined_path):
                                    with open(combined_path, "rb") as f:
                                        combined_embeddings = pickle.load(f)
                                else:
                                    combined_embeddings = {}
                                combined_embeddings[new_user_name] = avg_embedding
                                with open(combined_path, "wb") as f:
                                    pickle.dump(combined_embeddings, f)
                                st.session_state.known_embeddings = load_combined_embeddings(combined_path)
                                st.success(f"User '{new_user_name}' has been registered successfully!")
                            else:
                                st.error(f"Could not generate embedding for {new_user_name}. Please try recording again with a clear, well-lit view of the face.")
                                if new_user_dir.exists():
                                    shutil.rmtree(new_user_dir)
                        except Exception as e:
                            st.error(f"An error occurred during registration: {e}")
                        finally:
                            if os.path.exists(video_filename):
                                os.remove(video_filename)
                            st.rerun()

    with col2:
        st.header("Registered Users")
        if not st.session_state.known_embeddings:
            st.info("No users are registered yet.")
        else:
            for user_name in sorted(st.session_state.known_embeddings.keys()):
                with st.expander(user_name):
                    st.write(f"Manage data for {user_name}")
                    user_face_dir = os.path.join("Faces", user_name)
                    if os.path.exists(user_face_dir):
                        image_files = [os.path.join(user_face_dir, f) for f in os.listdir(user_face_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                        if image_files:
                            st.image(image_files[:5], width=100, caption=[f"Img {i+1}" for i in range(len(image_files[:5]))])
                    if st.button(f"Delete {user_name}", key=f"delete_{user_name}"):
                        if user_name in st.session_state.known_embeddings:
                            del st.session_state.known_embeddings[user_name]
                        if os.path.exists(user_face_dir):
                            shutil.rmtree(user_face_dir)
                        embedding_file = os.path.join("Embeddings", f"{user_name}.pkl")
                        if os.path.exists(embedding_file):
                            os.remove(embedding_file)
                        # Rebuild combined embeddings file to match t3.py structure
                        combined_path = st.session_state.combined_embeddings_file
                        if os.path.exists(combined_path):
                            with open(combined_path, "rb") as f:
                                combined_embeddings = pickle.load(f)
                            if user_name in combined_embeddings:
                                del combined_embeddings[user_name]
                            with open(combined_path, "wb") as f:
                                pickle.dump(combined_embeddings, f)
                        st.session_state.known_embeddings = load_combined_embeddings(combined_path)
                        st.success(f"User {user_name} has been deleted.")
                        st.rerun()

elif page == "Settings":
    st.title("Settings")
    st.write("Adjust the facial recognition pipeline parameters here.")

    new_threshold = st.slider(
        "Recognition Threshold",
        min_value=0.1, max_value=1.0,
        value=st.session_state.config.threshold,
        step=0.05,
        help="Cosine similarity threshold. Higher values mean stricter matching."
    )
    new_cooldown = st.slider(
        "Cooldown (minutes)",
        min_value=0, max_value=60,
        value=st.session_state.config.cooldown_minutes,
        step=1,
        help="How long to wait before logging the same person again after they leave the frame."
    )
    new_absence_threshold = st.slider(
        "Absence Threshold (seconds)",
        min_value=1, max_value=30,
        value=st.session_state.config.frame_absence_threshold_seconds,
        step=1,
        help="How long a person must be absent from the frame to trigger the cooldown period."
    )

    if st.button("Save Settings"):
        st.session_state.config.threshold = new_threshold
        st.session_state.config.cooldown_minutes = new_cooldown
        st.session_state.config.frame_absence_threshold_seconds = new_absence_threshold
        
        st.session_state.pipeline.config = st.session_state.config
        st.success("Settings updated successfully!")
        st.toast("Settings have been saved.")