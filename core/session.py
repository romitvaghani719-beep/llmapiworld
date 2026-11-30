import sqlite3
import json
import time
import uuid
from typing import List, Dict, Any, Optional

class SessionManager:
    """
    Guarantees persistent chat and multimodal session continuity.
    Conversations, images, and model responses survive across provider failovers and key rotations.
    """
    def __init__(self, db_path: str = "data/sessions.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at REAL,
                    updated_at REAL,
                    metadata TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    images_json TEXT,
                    timestamp REAL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.commit()

    def create_session(self, title: str = "Garment Session", system_prompt: Optional[str] = None) -> str:
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        now = time.time()
        metadata = {}
        if system_prompt:
            metadata["system_prompt"] = system_prompt

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sessions (session_id, title, created_at, updated_at, metadata) VALUES (?, ?, ?, ?, ?)",
                (session_id, title, now, now, json.dumps(metadata))
            )
            if system_prompt:
                cursor.execute(
                    "INSERT INTO messages (session_id, role, content, images_json, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (session_id, "system", system_prompt, None, now)
                )
            conn.commit()
        return session_id

    def list_sessions(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT session_id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC")
            rows = cursor.fetchall()
            return [
                {
                    "session_id": r[0],
                    "title": r[1],
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[2])),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[3])),
                }
                for r in rows
            ]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        images: Optional[List[str]] = None
    ):
        now = time.time()
        images_json = json.dumps(images) if images else None

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO messages (session_id, role, content, images_json, timestamp) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, images_json, now)
            )
            cursor.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id)
            )
            conn.commit()

    def get_messages_for_llm(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Formats messages into OpenAI multimodal structure.
        Images are formatted as 'image_url': {'url': 'data:image/...'}
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT role, content, images_json FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,)
            )
            rows = cursor.fetchall()

        formatted_messages = []
        for role, content, images_json in rows:
            images = json.loads(images_json) if images_json else None
            if not images or role == "system":
                formatted_messages.append({"role": role, "content": content})
            else:
                # Multimodal content block
                content_parts = [{"type": "text", "text": content}]
                for img in images:
                    url = img if img.startswith("http") or img.startswith("data:") else f"data:image/jpeg;base64,{img}"
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {"url": url}
                    })
                formatted_messages.append({"role": role, "content": content_parts})

        return formatted_messages

    def clear_session(self, session_id: str):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
