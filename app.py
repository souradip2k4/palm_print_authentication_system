import streamlit as st
import numpy as np
import torch
import cv2
import os
import re
from PIL import Image
import tempfile
import logging
from client.cosine_similarity import calculate_similarity, find_best_matches
from database.vector_store import VectorStore
from preprocess.preprocessor import preprocess_image
from self_supervised.model import PalmprintEncoder

# Configure logging
logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'tiff', 'tif'}
EMBEDDING_DIM = 512  # Must match model output


st.set_page_config(page_title="Match Viewer", layout="wide")
# Custom CSS for background and styling
st.markdown(
  """
  <style>
  body {
      background-color: #f5f5f5;
      font-family: Arial, sans-serif;
  }
  .score-text {
      color: green;
      font-weight: bold;
      font-size: 16px;
  }
  </style>
  """,
  unsafe_allow_html=True
)

ENCODER_PATH = 'output/model/palmprint_encoder.pth'
PREPROCESSED_DATA_DIR = 'dataset/new'  # Path to preprocessed images


def validate_user_name(user_name: str) -> tuple[bool, str]:
  """Validate user name input for security and format."""
  if not user_name or not user_name.strip():
    return False, "User name cannot be empty"
  if len(user_name) > 100:
    return False, "User name too long (max 100 characters)"
  if not re.match(r'^[a-zA-Z0-9\s_-]+$', user_name):
    return False, "User name can only contain letters, numbers, spaces, hyphens and underscores"
  return True, ""


def validate_file_upload(uploaded_file) -> tuple[bool, str]:
  """Validate uploaded file for security."""
  if uploaded_file is None:
    return False, "No file uploaded"

  # Check file extension
  file_ext = uploaded_file.name.split('.')[-1].lower()
  if file_ext not in ALLOWED_EXTENSIONS:
    return False, f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"

  # Check file size
  file_size_mb = uploaded_file.size / (1024 * 1024)
  if file_size_mb > MAX_FILE_SIZE_MB:
    return False, f"File too large ({file_size_mb:.1f}MB). Maximum: {MAX_FILE_SIZE_MB}MB"

  return True, ""


def verify_model_architecture(encoder, expected_dim: int = EMBEDDING_DIM) -> bool:
  """Verify loaded model produces correct embedding dimensions."""
  try:
    dummy_input = torch.randn(1, 3, 138, 138).to(device)
    with torch.no_grad():
      output = encoder(dummy_input)
    actual_dim = output.shape[1]
    if actual_dim != expected_dim:
      logger.error(f"Model dimension mismatch: expected {expected_dim}, got {actual_dim}")
      return False
    return True
  except Exception as e:
    logger.error(f"Model verification failed: {e}")
    return False


# Initialize encoder
encoder = PalmprintEncoder().encoder

# Detect device (GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Load model onto the correct device
try:
  encoder.load_state_dict(torch.load(ENCODER_PATH, map_location=device))
  encoder.to(device)
  encoder.eval()

  # Verify model architecture
  if not verify_model_architecture(encoder):
    st.error("⚠ Model architecture verification failed. Please check the model file.")
    st.stop()
  logger.info(f"Model loaded successfully with {EMBEDDING_DIM}-dimensional embeddings")
except Exception as e:
  logger.error(f"Failed to load model: {e}")
  st.error(f"Failed to load model: {e}")
  st.stop()

# --- Vector Store Setup & Seeding ---
vs = VectorStore()

# Migration note: Run database/migrate_data.py separately to seed from .npy files
# This ensures proper user_name, department, and role metadata
if vs.count() == 0:
  st.info("Database is empty. Run 'python database/migrate_data.py' to migrate existing data.")


@st.cache_data(ttl=60)  # Cache for 60 seconds
def load_embeddings_for_matching():
  """Load embeddings and metadata from vector store with caching."""
  try:
    count = vs.count()
    logger.info(f"Loading {count} embeddings from database")

    if count > 0:
      # get_all returns: embeddings, user_names, image_names, metadatas
      db_embeddings, db_user_names, db_image_names, db_metadatas = vs.get_all()

      if db_embeddings.size > 0:
        # Validate embedding dimensions
        if db_embeddings.shape[1] != EMBEDDING_DIM:
          logger.error(f"Database embedding dimension mismatch: {db_embeddings.shape[1]} vs {EMBEDDING_DIM}")
          st.error(f"⚠ Database contains incompatible embeddings (dimension mismatch)")
          return np.empty((0, 0), dtype=np.float32), [], [], []

        logger.info(f"Successfully loaded {len(db_embeddings)} embeddings")
        return db_embeddings, db_image_names, db_user_names, db_metadatas

    logger.warning("Database is empty")
  except Exception as e:
    logger.error(f"Vector DB read error: {e}")
    st.error(f"Database error: {str(e)}")

  return np.empty((0, 0), dtype=np.float32), [], [], []


# --- Streamlit App ---
st.title("Biometric of Palm veins")

mode = st.sidebar.radio("Select Mode", ["Authenticate", "Enroll"])

if mode == "Authenticate":
  uploaded_file = st.file_uploader("Choose a palmprint image...", type=["jpg", "jpeg", "png", "tiff"])

  if uploaded_file is not None:
    try:
      with tempfile.NamedTemporaryFile(delete=False, suffix=".tiff") as temp_file:  # Create a temporary TIFF file
        temp_file.write(uploaded_file.read())  # Write uploaded data to file
        temp_file_path = temp_file.name  # Get the path to the temporary file

      # --- Process uploaded image (using temp file path)
      image = Image.open(uploaded_file).convert("RGB")  # Still open original for display
      image = np.array(image)
      preprocessed_roi = preprocess_image(temp_file_path)  # Correct: Pass temp file path
      os.remove(temp_file_path)  # Remove temporary file

      if preprocessed_roi is None:
        st.error("Error: Could not preprocess the uploaded image. Please check the image quality.")
      else:
        with st.container():
          col1, col2 = st.columns([6.5, 4])  # 30% for uploaded image, 70% for matches

          # Display uploaded image
          with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

          # Display matched images
          with col2:
            # --- Feature Extraction for Uploaded Image ---
            preprocessed_roi = np.expand_dims(preprocessed_roi, axis=0)
            preprocessed_roi = torch.from_numpy(preprocessed_roi).float().repeat(1, 3, 1, 1).to(
              device)  # Add batch and channel dims, move to device
            with torch.no_grad():  # disable gradient calculations
              query_embedding = encoder(preprocessed_roi).cpu().numpy().flatten()

            # --- Load DB Embeddings ---
            # Now unpacking 4 return values properly
            all_embeddings, image_names, user_names, metadatas = load_embeddings_for_matching()

            if all_embeddings.size == 0 or len(image_names) == 0:
              st.warning("No embeddings are available yet. Please enroll users first.")
            else:
              # --- Matching ---
              similarity_scores = calculate_similarity(query_embedding, all_embeddings)
              best_matches, match_found = find_best_matches(similarity_scores, image_names, threshold=0.9)

              st.subheader("Matching Results:")

              if match_found:
                st.success("Match found!")
              else:
                st.warning("No match found above the threshold.")

              rows = 2
              cols = 3
              images_per_row = cols
              total_matches = len(best_matches)

              for i in range(0, total_matches, images_per_row):
                row_images = best_matches[i:i + images_per_row]
                columns = st.columns(images_per_row)

                for col, (image_name, score) in zip(columns, row_images):
                  try:
                    # Find the index to get metadata
                    # Note: If there are duplicates in image_names, index() finds the first one.
                    # Ideally match by ID, but here we use the name/path.
                    idx = image_names.index(image_name)
                    user_name = user_names[idx]
                    metadata = metadatas[idx]

                    # Extract folder and filename from image_name (session1/05974.tiff)
                    # Or it could be a direct path if manually enrolled
                    if os.path.isabs(image_name) or "/" in image_name or "\\" in image_name:
                      # It's likely a path (either relative to dataset/new or full path)
                      # Check relative first
                      rel_path = os.path.join(PREPROCESSED_DATA_DIR, image_name)
                      if os.path.exists(rel_path):
                        image_path = rel_path
                      # Check if it is stored as absolute path or direct path
                      elif os.path.exists(image_name):
                        image_path = image_name
                      else:
                        # Fallback for legacy data
                        image_path = os.path.join(PREPROCESSED_DATA_DIR, image_name)
                    else:
                      image_path = os.path.join(PREPROCESSED_DATA_DIR, image_name)


                    # Load TIFF image as NumPy array
                    if os.path.exists(image_path):
                      matched_image = np.array(Image.open(image_path).convert("RGB"))
                    else:
                      # If not found, just show the name
                      matched_image = None

                    # Display image and score with user info
                    with col:
                      if matched_image is not None:
                        st.image(matched_image, use_container_width=True)
                      st.markdown(
                        f"<div style='color: green; font-weight: bold;'>Score: {score * 100:.2f}%</div>",
                        unsafe_allow_html=True
                      )
                      st.write(f"*User:* {user_name if user_name else 'Unknown'}")
                      st.write(f"*Department:* {metadata.get('department', 'N/A')}")
                      st.write(f"*Role:* {metadata.get('role', 'N/A')}")

                  except Exception as e:
                    st.error(f"Error loading image {image_name}: {e}")
                    continue
    except Exception as e:
      st.error(f"An error occurred: {e}")

elif mode == "Enroll":
  st.subheader("Enroll New User")
  user_name = st.text_input("User name (identifier)")
  department = st.text_input("Department")
  role = st.text_input("Role")
  additional_note = st.text_input("Note (optional)")

  enroll_files = st.file_uploader(
    "Upload one or more palmprint images for enrollment",
    type=["jpg", "jpeg", "png", "tiff"],
    accept_multiple_files=True,
  )
  enroll_button = st.button("Add to Database", type="primary")

  if enroll_button:
    if not user_name:
      st.error("Please enter a user name before enrolling.")
    elif not department:
      st.error("Please enter a department.")
    elif not role:
      st.error("Please enter a role.")
    elif not enroll_files:
      st.error("Please upload at least one image to enroll.")
    else:
      added = 0
      # Directory to store enrolled images
      ENROLLED_IMAGES_DIR = os.path.join(PREPROCESSED_DATA_DIR, "enrolled")
      os.makedirs(ENROLLED_IMAGES_DIR, exist_ok=True)

      for idx, file in enumerate(enroll_files):
        try:
          with tempfile.NamedTemporaryFile(delete=False, suffix=".tiff") as temp_file:
            temp_file.write(file.read())
            temp_file_path = temp_file.name

          pre = preprocess_image(temp_file_path)

          if pre is None:
            st.warning(f"Skipping {file.name} - preprocessing failed.")
            os.remove(temp_file_path)
            continue

          # Save the original uploaded image (or preprocessed one) to disk
          # so it can be retrieved later for display.
          # Generating a safe filename
          safe_username = "".join([c for c in user_name if c.isalnum() or c in (' ', '_', '-')]).rstrip()
          file_ext = os.path.splitext(file.name)[1]
          # Use a unique name: username_dept_idx.ext
          image_filename = f"{safe_username}{department}{idx:05d}{file_ext}"
          saved_image_path = os.path.join(ENROLLED_IMAGES_DIR, image_filename)

          # Copy temp file content to permanent storage
          import shutil
          shutil.copy(temp_file_path, saved_image_path)

          os.remove(temp_file_path)

          # Generate embedding
          pre = np.expand_dims(pre, axis=0)
          tensor = torch.from_numpy(pre).float().repeat(1, 3, 1, 1).to(device)
          with torch.no_grad():
            emb = encoder(tensor).cpu().numpy().flatten()

          # Construct metadata
          metadata = {
            "source": "enrollment",
            "note": additional_note or "",
            "department": department,
            "role": role
          }

          # Use the SAVED PATH as the image_name so it can be found later
          # Saving relative path to keep it portable if needed, or just full path
          # Here saving relative to PREPROCESSED_DATA_DIR
          rel_saved_path = os.path.join("enrolled", image_filename)

          vs.add_embedding(emb, user_name=user_name, image_name=rel_saved_path, metadata=metadata)

          added += 1
        except Exception as e:
          st.error(f"Failed to process file {file.name}: {e}")

      if added > 0:
        st.success(f"Enrolled {added} image(s) for user '{user_name}'. You can now authenticate.")