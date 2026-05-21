import os

from dotenv import load_dotenv
from pymongo import MongoClient


# Ensure environment variables from backend/.env are available even when importing db directly.
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
	raise RuntimeError(
		"Missing MONGO_URI. Set it in backend/.env (see backend/.env.example)."
	)

# Use conservative timeouts so API calls fail fast instead of hanging
# when the MongoDB cluster is unreachable (common after restarts).
try:
	client = MongoClient(
		MONGO_URI,
		serverSelectionTimeoutMS=int(os.getenv("MONGO_SERVER_SELECTION_TIMEOUT_MS", "5000")),
		connectTimeoutMS=int(os.getenv("MONGO_CONNECT_TIMEOUT_MS", "5000")),
		socketTimeoutMS=int(os.getenv("MONGO_SOCKET_TIMEOUT_MS", "10000")),
	)
except Exception:
	client = MongoClient(MONGO_URI)

db = client["podcast_db"]

podcasts_collection = db["podcasts"]
chunks_collection = db["chunks"]