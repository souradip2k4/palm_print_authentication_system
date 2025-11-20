import numpy as np
import os
from vector_store import VectorStore

EMBEDDINGS_PATH = 'output/embeddings/all_embeddings.npy'
NAMES_PATH = 'output/embeddings/image_names.npy'

def extract_user_id(filename):
  """Helper to get a unique ID from filename for display purposes"""
  try:
    # Turns 'session1/05974.tiff' -> '05974'
    base = os.path.basename(filename)
    return base.split('.')[0]
  except:
    return ""

def migrate():
  print("Initializing VectorStore...")
  db = VectorStore()

  # Optional: Clear DB if you want to restart migration cleanly
  # db.clear()

  if db.count() > 0:
    print(f"Database already contains {db.count()} records. Skipping migration.")
    return

  if not os.path.exists(EMBEDDINGS_PATH):
    print(f"Error: Files not found at {EMBEDDINGS_PATH}")
    return

  print("Loading .npy files...")
  all_embeddings = np.load(EMBEDDINGS_PATH)
  image_names = np.load(NAMES_PATH, allow_pickle=True).tolist()

  print(f"Preparing {len(all_embeddings)} records with default dataset values...")

  user_names = []
  metadatas = []

  for img_name in image_names:
    # 1. Generate User Name
    # We use the file ID to make "Dataset User" unique, e.g., "Dataset User 05974"
    # If you want them ALL to be exactly "Dataset User", remove the ID part.
    uid = extract_user_id(img_name)
    display_name = f"Dataset User {uid}" if uid else "Dataset User"
    user_names.append(display_name)

    # 2. Generate Metadata with Default Values
    meta = {
      "department": "Dataset Department",
      "role": "Dataset Role",
      "source": "legacy_dataset"
    }
    metadatas.append(meta)

  print("Inserting into SQLite (this may take a moment)...")

  # 3. Batch Insert everything
  db.add_embeddings_batch(
    embeddings=all_embeddings,
    user_names=user_names,     # Now contains "Dataset User ..."
    image_names=image_names,   # Keeps original path e.g. "session1/001.tiff"
    metadatas=metadatas        # Now contains "Dataset Role", "Dataset Dept"
  )

  print(f"✓ Success! Migrated {db.count()} records.")

if __name__ == "__main__":
  migrate()