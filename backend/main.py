from fastapi import FastAPI, UploadFile, File, HTTPException
import os
import tempfile
import uuid
from datetime import datetime, timezone
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
from gridfs import GridFS
load_dotenv()

from db import db

app = FastAPI()
fs = GridFS(db)


def _utterances_to_text(utterances: list[dict]) -> str:
    lines: list[str] = []
    for utt in utterances or []:
        text = (utt.get("text") or "").strip()
        if not text:
            continue
        speaker = (utt.get("speaker") or "").strip()
        if speaker and speaker != "UNKNOWN":
            lines.append(f"{speaker}: {text}")
        else:
            lines.append(text)
    return "\n".join(lines)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload/")
async def upload(file: UploadFile = File(...)):
    from whisper_service import process_podcast
    from qa_service import generate_embeddings
    from db import podcasts_collection

    podcast_id = str(uuid.uuid4())
    original_filename = file.filename or f"{podcast_id}.mp3"

    audio_bytes = await file.read()
    audio_file_id = fs.put(
        audio_bytes,
        filename=original_filename,
        content_type=file.content_type,
        metadata={"podcast_id": podcast_id},
    )

    suffix = os.path.splitext(original_filename)[1] or ".mp3"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        utterances = process_podcast(tmp_path, podcast_id)
        transcript_text = _utterances_to_text(utterances)
        podcasts_collection.insert_one(
            {
                "podcast_id": podcast_id,
                "filename": original_filename,
                "audio_file_id": audio_file_id,
                "content_type": file.content_type,
                "created_at": datetime.now(timezone.utc),

                # Keep the original field for backwards compatibility,
                # but also store a single concatenated text version.
                "transcript": utterances,
                "transcript_utterances": utterances,
                "transcript_text": transcript_text,
                "transcript_version": 2,
            }
        )

        generate_embeddings(podcast_id, utterances)

        return {"podcast_id": podcast_id, "filename": original_filename}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.get("/podcasts/")
async def list_podcasts():
    from db import podcasts_collection

    items = list(
        podcasts_collection.find(
            {},
            {"_id": 0, "podcast_id": 1, "filename": 1, "created_at": 1},
        ).sort("created_at", -1)
    )
    return {"podcasts": items}


@app.get("/podcasts/{podcast_id}")
async def get_podcast(podcast_id: str):
    from db import podcasts_collection

    doc = podcasts_collection.find_one(
        {"podcast_id": podcast_id},
        {
            "_id": 0,
            "podcast_id": 1,
            "filename": 1,
            "created_at": 1,
            "content_type": 1,
            "transcript_version": 1,
            "transcript_text": 1,
            "transcript_utterances": 1,
            "transcript": 1,
        },
    )

    if not doc:
        raise HTTPException(status_code=404, detail="Podcast not found")

    # Backfill transcript_text for older documents.
    if not doc.get("transcript_text"):
        utterances = doc.get("transcript_utterances") or doc.get("transcript") or []
        doc["transcript_text"] = _utterances_to_text(utterances)

        # Persist so it is visible directly in MongoDB.
        podcasts_collection.update_one(
            {"podcast_id": podcast_id},
            {"$set": {"transcript_text": doc["transcript_text"], "transcript_version": 2}},
        )

    return doc


@app.get("/podcasts/{podcast_id}/transcript")
async def get_podcast_transcript(podcast_id: str):
    from db import podcasts_collection

    doc = podcasts_collection.find_one(
        {"podcast_id": podcast_id},
        {"_id": 0, "podcast_id": 1, "filename": 1, "transcript_text": 1, "transcript_utterances": 1, "transcript": 1},
    )

    if not doc:
        raise HTTPException(status_code=404, detail="Podcast not found")

    text = doc.get("transcript_text")
    if not text:
        utterances = doc.get("transcript_utterances") or doc.get("transcript") or []
        text = _utterances_to_text(utterances)

        podcasts_collection.update_one(
            {"podcast_id": podcast_id},
            {"$set": {"transcript_text": text, "transcript_version": 2}},
        )

    return {"podcast_id": podcast_id, "filename": doc.get("filename"), "transcript_text": text}


@app.post("/podcasts/{podcast_id}/reindex")
async def reindex_podcast(podcast_id: str):
    from db import podcasts_collection
    from qa_service import generate_embeddings

    doc = podcasts_collection.find_one(
        {"podcast_id": podcast_id},
        {"_id": 0, "podcast_id": 1, "transcript_utterances": 1, "transcript": 1},
    )

    if not doc:
        raise HTTPException(status_code=404, detail="Podcast not found")

    utterances = doc.get("transcript_utterances") or doc.get("transcript") or []
    if not utterances:
        raise HTTPException(status_code=400, detail="Podcast has no transcript to index")

    generate_embeddings(podcast_id, utterances)
    return {"status": "ok", "podcast_id": podcast_id}


@app.post("/podcasts/backfill_transcripts")
async def backfill_transcripts(limit: int = 200):
    from db import podcasts_collection

    updated = 0
    cursor = podcasts_collection.find(
        {"$or": [{"transcript_text": {"$exists": False}}, {"transcript_text": ""}]},
        {"podcast_id": 1, "transcript_utterances": 1, "transcript": 1},
    ).limit(int(limit))

    for doc in cursor:
        podcast_id = doc.get("podcast_id")
        if not podcast_id:
            continue
        utterances = doc.get("transcript_utterances") or doc.get("transcript") or []
        text = _utterances_to_text(utterances)
        podcasts_collection.update_one(
            {"podcast_id": podcast_id},
            {"$set": {"transcript_text": text, "transcript_version": 2}},
        )
        updated += 1

    return {"status": "ok", "updated": updated, "limit": int(limit)}


@app.post("/ask/")
async def ask(question: str, filename: str | None = None, podcast_id: str | None = None):
    from qa_service import answer_question
    from db import podcasts_collection

    resolved_podcast_id = podcast_id
    if filename:
        doc = podcasts_collection.find_one(
            {"filename": filename},
            {"podcast_id": 1},
            sort=[("created_at", -1)],
        )
        if not doc:
            raise HTTPException(status_code=404, detail="Podcast not found for the given filename")
        resolved_podcast_id = doc["podcast_id"]

    if not resolved_podcast_id:
        raise HTTPException(status_code=400, detail="Provide either filename or podcast_id")

    answer = answer_question(resolved_podcast_id, question)

    return {"answer": answer}