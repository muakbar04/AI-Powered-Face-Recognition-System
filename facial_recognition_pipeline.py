import os
import shutil
import pickle
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from deepface import DeepFace
from collections import defaultdict, deque
from PIL import Image, ImageEnhance, ImageOps
from dataclasses import dataclass
from datetime import datetime, timedelta
import cv2
import pandas as pd
import time
from openpyxl.drawing.image import Image as ExcelImage
import tempfile
import tensorflow as tf
from openpyxl import load_workbook, Workbook
from openpyxl.utils import get_column_letter
from mtcnn import MTCNN
from deep_sort_realtime.deepsort_tracker import DeepSort


# Show available GPUs and enable dynamic memory allocation if available
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU detected")
    try:
        # Enable dynamic memory allocation
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"🖥 Using {len(gpus)} Physical and {len(logical_gpus)} Logical GPUs")
    except RuntimeError as e:
        print(f"❌ RuntimeError: {e}")
else:
    print("❌ No GPU detected")

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def is_frontal_face(landmarks: Dict[str, Tuple[int, int]], tolerance: float = 0.5, vertical_tilt_tolerance: float = 0.15) -> bool:
    """
    Returns True if the face is likely frontal based on horizontal and vertical symmetry of facial landmarks.
    """
    try:
        nose_x, nose_y = landmarks['nose']
        left_eye_x, left_eye_y = landmarks['left_eye']
        right_eye_x, right_eye_y = landmarks['right_eye']
        mouth_left_x, mouth_left_y = landmarks['mouth_left']
        mouth_right_x, mouth_right_y = landmarks['mouth_right']
        # Horizontal symmetry: nose should be centered between eyes
        dist_nose_to_left_eye = nose_x - left_eye_x
        dist_nose_to_right_eye = right_eye_x - nose_x
        if dist_nose_to_right_eye <= 0 or dist_nose_to_left_eye <= 0:
            return False
        eye_symmetry_ratio = dist_nose_to_left_eye / dist_nose_to_right_eye
        if not (1 - tolerance < eye_symmetry_ratio < 1 + tolerance):
            return False
        # Vertical tilt: eyes should be at similar height
        eye_vertical_diff = abs(left_eye_y - right_eye_y)
        eye_avg_height = (left_eye_y + right_eye_y) / 2
        if eye_avg_height > 0 and eye_vertical_diff / eye_avg_height > vertical_tilt_tolerance:
            return False
        # Nose should be roughly centered vertically between eyes and mouth
        mouth_avg_y = (mouth_left_y + mouth_right_y) / 2
        nose_to_mouth = mouth_avg_y - nose_y
        eyes_to_nose = nose_y - eye_avg_height
        if nose_to_mouth > 0:
            vertical_ratio = eyes_to_nose / nose_to_mouth
            if not (0.8 < vertical_ratio < 1.2):
                return False
        else:
            return False
        return True
    except Exception as e:
        logger.debug(f"Could not perform frontal check due to missing landmarks: {e}")
        return False

@dataclass
class PipelineConfig:
    embedding_model: str = "Facenet"
    detector_backend: str = "mtcnn"
    threshold: float = 0.8
    min_images_per_person: int = 10
    cooldown_minutes: int = 0.2
    frame_absence_threshold_seconds: int = 3
    max_verification_attempts: int = 10

class FaceRecognitionPipeline:
    def __init__(self, base_path: str, config: PipelineConfig):
        self.base_path = Path(base_path)
        self.person_dir = self.base_path
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        self.config = config

    def augment_image(self, img_path: Path) -> List[Tuple[str, Image.Image]]:
        image = Image.open(img_path).convert("RGB")
        augmentations = [
            ("", image),
            ("_flip", ImageOps.mirror(image)),
            ("_bright", ImageEnhance.Brightness(image).enhance(1.2)),
            ("_dark", ImageEnhance.Brightness(image).enhance(0.8)),
            ("_contrast", ImageEnhance.Contrast(image).enhance(1.3))
        ]
        return augmentations
    
    def augment_all_faces(self):
        people = self.get_person_directories(self.person_dir)
        for person in tqdm(people, desc="Augmenting"):
            person_dir = self.person_dir / person
            valid_images = self._get_valid_images(person_dir)
            for img_path in valid_images:
                try:
                    augmentations = self.augment_image(img_path)
                    for suffix, aug_img in augmentations:
                        new_name = f"{img_path.stem}{suffix}{img_path.suffix}"
                        aug_img.save(person_dir / new_name)
                except Exception as e:
                    logger.error(f"Failed to augment {img_path}: {e}")
                    
    def augment_single_person(self, person_name: str):
        person_dir = self.person_dir / person_name
        if not person_dir.exists():
            logger.error(f"Directory for {person_name} not found at {person_dir}")
            return
    
        valid_images = self._get_valid_images(person_dir)
        for img_path in valid_images:
            try:
                augmentations = self.augment_image(img_path)
                for suffix, aug_img in augmentations:
                    new_name = f"{img_path.stem}{suffix}{img_path.suffix}"
                    aug_img.save(person_dir / new_name)
            except Exception as e:
                logger.error(f"Failed to augment {img_path}: {e}")

    def _get_valid_images(self, person_dir: Path) -> List[Path]:
        return [f for f in person_dir.iterdir() if f.suffix.lower() in self.image_extensions and f.stat().st_size > 0]

    def get_person_directories(self, directory: Path) -> List[str]:
        return sorted([
            d.name for d in directory.iterdir()
            if d.is_dir() and len(self._get_valid_images(d)) >= self.config.min_images_per_person
        ])

    def get_robust_embedding(self, image_path: Path, detector: MTCNN) -> Optional[np.ndarray]:
        """
        Generate a face embedding for the most prominent frontal face in an image.
        Returns None if no suitable face is found.
        """
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                logger.warning(f"Could not read image: {image_path}")
                return None
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            detected_faces = detector.detect_faces(img_rgb)
            frontal_faces = [
                face for face in detected_faces 
                if face['confidence'] > 0.9 and is_frontal_face(face['keypoints'])
            ]
            if not frontal_faces:
                logger.debug(f"No frontal face found in {image_path}")
                return None
            best_face = max(frontal_faces, key=lambda f: f['box'][2] * f['box'][3])
            x, y, w, h = best_face['box']
            x, y = max(0, x), max(0, y)
            cropped_face = img_rgb[y:y+h, x:x+w]
            if cropped_face.size == 0:
                logger.warning(f"Empty crop from {image_path}, skipping.")
                return None
            result = DeepFace.represent(
                img_path=cropped_face,
                model_name=self.config.embedding_model,
                detector_backend="skip",
                enforce_detection=False
            )
            if result:
                return np.array(result[0]["embedding"])
        except Exception as e:
            logger.warning(f"Failed to get robust embedding for {image_path}: {e}")
        return None

    def get_average_embedding(self, person_dir: Path, detector: MTCNN) -> Tuple[Optional[np.ndarray], int]:
        """
        Returns (average_embedding, num_accepted_images)
        """
        embeddings = []
        for img_path in self._get_valid_images(person_dir):
            embedding = self.get_robust_embedding(img_path, detector)
            if embedding is not None:
                embeddings.append(embedding)
        return (np.mean(embeddings, axis=0) if embeddings else None, len(embeddings))

    def generate_embeddings(self, detector: MTCNN) -> Dict[str, int]:
        stats = {"successful": 0, "failed": 0, "total": 0}
        for person_dir in tqdm(list((self.target_dir).iterdir()), desc="Generating embeddings"):
            stats["total"] += 1
            avg_embedding, num_accepted = self.get_average_embedding(person_dir, detector)
            if avg_embedding is not None:
                with open(self.embedding_dir / f"{person_dir.name}.pkl", "wb") as f:
                    pickle.dump((avg_embedding, num_accepted), f)
                stats["successful"] += 1
            else:
                stats["failed"] += 1
        return stats

    def load_embeddings(self) -> Dict[str, np.ndarray]:
        embeddings = {}
        for file in self.embedding_dir.glob("*.pkl"):
            with open(file, "rb") as f:
                embedding, num_accepted = pickle.load(f)
                embeddings[file.stem] = embedding
        return embeddings

    def recognize_person(self, img_path: Path, known_embeddings: Dict[str, np.ndarray], threshold: float = None) -> Tuple[str, float]:
        pass

def combine_embedding_pkls(pkl_folder: str, output_file: str):
    combined = {}
    for file in Path(pkl_folder).glob("*.pkl"):
        try:
            with open(file, "rb") as f:
                combined[file.stem] = pickle.load(f)
        except Exception as e:
            logger.error(f"❌ Failed to load {file.name}: {e}")
    with open(output_file, "wb") as out_f:
        pickle.dump(combined, out_f)
    print(f"✅ Combined {len(combined)} embeddings into '{output_file}'")

def cosine_similarity(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a / norm_a, b / norm_b)

def append_to_excel(file_path, record, face_image_rgb):
    face_image_bgr = cv2.cvtColor(face_image_rgb, cv2.COLOR_RGB2BGR)

    # Create workbook if it doesn't exist
    if not os.path.exists(file_path):
        wb = Workbook()
        ws = wb.active
        headers = list(record.keys()) + ["person_id", "Face Image"]
        ws.append(headers)
        wb.save(file_path)

    wb = load_workbook(file_path)
    ws = wb.active

    # Check for existing person to assign ID
    try:
        df = pd.read_excel(file_path, engine='openpyxl')
    except Exception as e:
        logger.error(f"Could not read excel file: {e}. Starting with a new one.")
        df = pd.DataFrame(columns=["Member Name", "person_id"]) # a minimal df

    person_name = record["Member Name"]
    if "person_id" not in df.columns:
        df["person_id"] = pd.Series(dtype=int)

    if "Member Name" in df.columns and person_name in df["Member Name"].values:
        try:
            # Get the first matching person_id and ensure it's a valid number
            person_id_series = df.loc[df["Member Name"] == person_name, "person_id"].dropna()
            if not person_id_series.empty:
                person_id = int(person_id_series.iloc[0])
            else: # If a person exists but has no ID, assign a new one
                person_id = (df["person_id"].max() + 1) if not df["person_id"].isna().all() else 1
        except (IndexError, ValueError):
             person_id = (df["person_id"].max() + 1) if not df["person_id"].isna().all() else 1
    else:
        person_id = (df["person_id"].max() + 1) if not df["person_id"].isna().all() else 1
    
    record["person_id"] = int(person_id)
    
    # Append data to the next available row
    next_row = ws.max_row + 1
    col_keys = list(record.keys()) + ["Face Image"]
    for idx, key in enumerate(col_keys[:-1], start=1):
        ws.cell(row=next_row, column=idx, value=record.get(key, ""))
    
    # Save image to a temporary file to insert into Excel
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_path = tmp.name
        cv2.imwrite(temp_path, face_image_bgr)

    img = ExcelImage(temp_path)
    img.width = 80
    img.height = 80
    img_col = len(col_keys)
    col_letter = get_column_letter(img_col)
    ws.add_image(img, f"{col_letter}{next_row}")
    ws.row_dimensions[next_row].height = 60
    
    # Adjust column widths
    for col in ws.iter_cols(min_row=1, max_row=ws.max_row, max_col=ws.max_column):
        max_length = 0
        col_letter_adjust = get_column_letter(col[0].column)
        for cell in col:
            if cell.value:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
        adjusted_width = (max_length + 2)
        ws.column_dimensions[col_letter_adjust].width = max(adjusted_width, 14 if col_letter_adjust == col_letter else 10)

    wb.save(file_path)
    os.remove(temp_path)
    print(f"✅ Attendance recorded for {record['Member Name']} (ID: {record['person_id']}) with embedded face image.")


def load_combined_embeddings(file_path):
    if not os.path.exists(file_path):
        logger.warning(f"⚠️ Combined embeddings file not found: {file_path}. Starting with empty embeddings.")
        return {}
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        # The structure is assumed to be {name: embedding_array}
        known = {name: np.array(emb) for name, emb in data.items()}
        logger.info(f"✅ Loaded {len(known)} known embeddings from '{file_path}'")
        return known
    except Exception as e:
        logger.error(f"❌ Failed to load combined embeddings from '{file_path}': {e}")
        return {}


def extract_frames(video_path, user_name, output_base="Faces", frames_per_second=3):
    # Extract frames from a video file for a given user
    output_dir = os.path.join(output_base, user_name)
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"❌ Failed to open video file: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        logger.warning(f"⚠️ FPS is 0 from video: {video_path}. Defaulting to 30 FPS.")
        fps = 30

    frame_interval = int(round(fps / frames_per_second))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"🎞 Video FPS: {fps} | Extracting every {frame_interval} frame(s) to {output_dir}")

    frame_count = 0
    saved_count = 0

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = os.path.join(output_dir, f"{user_name}_{saved_count+1}.jpg")
            try:
                cv2.imwrite(filename, frame)
                saved_count += 1
            except Exception as e:
                logger.error(f"Failed to write frame {frame_count} to {filename}: {e}")

        frame_count += 1

    cap.release()
    logger.info(f"✅ Extracted {saved_count} frames to {output_dir}")

try:
    detector = MTCNN()
    logger.info("✅ MTCNN detector initialized successfully.")
except Exception as e:
    logger.critical(f"❌ Failed to initialize MTCNN detector: {e}")
    exit()

if __name__ == "__main__":
    config = PipelineConfig(
        embedding_model="Facenet",
        detector_backend="mtcnn",
        threshold=0.8,
        min_images_per_person=10,
        cooldown_minutes=0.2,
        frame_absence_threshold_seconds=2,
        max_verification_attempts=10 # Max frames to try recognizing a new face
    )

    pipeline = FaceRecognitionPipeline(
        base_path="Faces",
        config=config
    )

    combined_embeddings_file = "gym_combined_embeddings.pkl"
    known_embeddings = load_combined_embeddings(combined_embeddings_file)

    # Initialize Tracker and tracking variables
    tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=0.7)
    track_id_to_name = {} # {track_id: (name, score)}
    track_verification_attempts = defaultdict(int) # {track_id: attempt_count}


    # REAL TIME FACE RECOGNITION LOOP
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.critical("Could not open camera. Exiting.")
        exit()

    logger.info("✅ Webcam active. Press 'q' to quit. Press 'n' to register new user.")

    next_log_available_after = defaultdict(lambda: datetime.min)
    logged_status_for_entry = defaultdict(lambda: False)
    attendance_file = "gym_attendance.xlsx"

    FRAME_SKIP_RATE = 3 # Process one frame every n frames
    frame_counter = 0
    last_drawn_faces = [] # Store the last known locations to draw on skipped frames

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to grab frame from camera. Exiting.")
            break

        frame_counter += 1

        if frame_counter % FRAME_SKIP_RATE == 0:
            now = datetime.now()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Reset the list of faces to draw for this processing cycle
            last_drawn_faces = []

            try:
                # MTCNN detection and formatting for DeepSort
                detected_faces = detector.detect_faces(frame_rgb)
                detections_for_tracker = []
                for face_data in detected_faces:
                    if face_data['confidence'] < 0.95: continue
                    # Skip if not frontal
                    if not is_frontal_face(face_data.get("keypoints", {})):
                        continue

                    x, y, w, h = face_data['box']
                    x, y = max(0, x), max(0, y)
                    w, h = min(w, frame_rgb.shape[1] - x), min(h, frame_rgb.shape[0] - y)
                    if w * h < 40 * 40:
                        continue
                    detections_for_tracker.append(([x, y, w, h], face_data['confidence'], 'face'))
                
                # Update tracker
                tracks = tracker.update_tracks(detections_for_tracker, frame=frame_rgb)

                # Track cleanup: remove identities for tracks that are no longer active
                active_track_ids = set(track.track_id for track in tracks if track.is_confirmed())

                # Remove track data for those who are no longer in frame
                for track_id in list(track_id_to_name.keys()):
                    if track_id not in active_track_ids:
                        best_name, _ = track_id_to_name[track_id]
                        logger.info(f"🛑 Track {track_id} ({best_name}) is out of frame. Removing tracking info.")
                        # Start cooldown timer for this person
                        next_log_available_after[best_name] = datetime.now() + timedelta(minutes=config.cooldown_minutes)
                        logged_status_for_entry[best_name] = False  # Reset log status for next entry
                        track_id_to_name.pop(track_id, None)
                        track_verification_attempts.pop(track_id, None)

                
                # Process each track
                for track in tracks:
                    if not track.is_confirmed(): continue

                    track_id = track.track_id
                    ltrb = track.to_ltrb()
                    x, y, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
                    w, h = x2 - x, y2 - y
                    box = (x, y, w, h) # Store box as a tuple

                    # Verification logic for new tracks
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
                                            if sim > best_score: best_score, best_name = sim, name
                                        
                                        if best_score >= config.threshold:
                                            track_id_to_name[track_id] = (best_name, best_score)
                                            del track_verification_attempts[track_id] 
                                except Exception as e:
                                    logger.debug(f"Recognition attempt failed for track {track_id}: {e}")
                        elif track_id not in track_id_to_name:
                            track_id_to_name[track_id] = ("Unverified", 0.0)
                            del track_verification_attempts[track_id]
                    
                    # Prepare drawing info
                    label = f"ID: {track_id} Verifying..."
                    display_color = (255, 165, 0) # Orange

                    if track_id in track_id_to_name:
                        best_name, best_score = track_id_to_name[track_id]
                        if best_name != "Unverified":
                            display_color = (0, 255, 0) # Green
                            label = f"ID: {track_id} {best_name} ({best_score:.2f})"
                            # Only log if cooldown has expired and not already logged in this entry
                            if now >= next_log_available_after[best_name] and not logged_status_for_entry[best_name]:
                                record = {"Member Name": best_name, "Time": now.strftime("%Y-%m-%d %H:%M:%S"), "Confidence": round(best_score, 4)}
                                face_img_for_log = frame_rgb[y:y+h, x:x+w]
                                append_to_excel(attendance_file, record, face_img_for_log)
                                logger.info(f"Logged: {record['Member Name']} at {record['Time']}")
                                logged_status_for_entry[best_name] = True
                            if logged_status_for_entry[best_name]: label += " (Logged)"
                        else:
                            label = f"Unverified #{track_id}"
                            display_color = (0, 0, 255) # Red
                    
                    # Add face info to be drawn on all frames until next processing cycle
                    last_drawn_faces.append((box, label, display_color))
            except Exception as e:
                logger.error(f"Error during processing loop: {e}", exc_info=True)
        
        # Drawing Logic (runs on EVERY frame)
        for box, label, color in last_drawn_faces:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Live Face Recognition with Tracking - Press 'q' to quit, 'n' for new user", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            logger.info("👋 Exiting system.")
            break
        elif key == ord('n'):
            # New User Registration Logic
            logger.info("Admin triggered new user registration.")
            video_filename = "new_user_video.avi"
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(video_filename, fourcc, fps, (frame.shape[1], frame.shape[0]))
            
            logger.info("Recording video for 5 seconds...")
            start_time = time.time()
            while time.time() - start_time < 5:
                ret, record_frame = cap.read()
                if not ret: logger.error("Failed to grab frame during recording."); break
                out.write(record_frame)
                cv2.putText(record_frame, "Recording... Press 'q' to stop early", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                cv2.imshow("Recording New User", record_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): logger.info("Recording stopped early by user."); break
            out.release()
            cv2.destroyWindow("Recording New User")
            
            new_user_name = input("Enter name of new user: ").strip()
            if not new_user_name:
                logger.warning("No user name provided. Aborting registration.")
                if os.path.exists(video_filename): os.remove(video_filename)
                continue
                
            logger.info(f"Extracting frames for {new_user_name}...")
            extract_frames(video_filename, user_name=new_user_name, output_base=str(pipeline.base_path))
            
            logger.info(f"Augmenting {new_user_name}'s images...")
            pipeline.augment_single_person(new_user_name)
            
            logger.info(f"Generating embedding for '{new_user_name}'...")
            new_user_dir = pipeline.person_dir / new_user_name
            avg_embedding, num_accepted = pipeline.get_average_embedding(new_user_dir, detector)
            
            if avg_embedding is not None:
                known_embeddings[new_user_name] = avg_embedding
                with open(combined_embeddings_file, "wb") as f:
                    pickle.dump(known_embeddings, f)
                logger.info(f"Embedding for '{new_user_name}' created and added to live session. Used {num_accepted} images.")
            else:
                logger.error(f"Could not generate embedding for {new_user_name}. Check if frontal faces were found.")
                if new_user_dir.exists(): shutil.rmtree(new_user_dir)

            if os.path.exists(video_filename): os.remove(video_filename)
            logger.info(f"User '{new_user_name}' registration process complete.")

    cap.release()
    cv2.destroyAllWindows()