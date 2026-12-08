import io
import json
import os
import re
import sqlite3
import tempfile
import textwrap
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from google import genai
from google.genai import types
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="SourceMind AI — NotebookLM-Style Study & Research Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = "sourcemind_library.db"
DEFAULT_MODEL = "gemini-3.5-flash"
AVAILABLE_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

# Custom Styling
st.markdown(
    """
    <style>
    .source-card {
        background-color: #1e2130;
        border: 1px solid #31364f;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 8px;
    }
    .flashcard-box {
        background: linear-gradient(135deg, #1b2234 0%, #252e47 100%);
        border: 1px solid #3d4b75;
        border-radius: 12px;
        padding: 28px;
        min-height: 200px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
        margin-bottom: 16px;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 12px;
        background-color: #2e3b5e;
        color: #93c5fd;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SQLITE PERSISTENT STORAGE LAYER
# ==============================================================================
def init_db() -> None:
    """Initialize SQLite database tables for persistent source and artifact storage."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                metadata TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                source_name TEXT NOT NULL,
                location_label TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def db_add_source(
    name: str, source_type: str, chunks: List[Dict[str, str]], metadata: str = ""
) -> int:
    """Save a processed source and its chunks into SQLite."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sources (name, source_type, metadata, created_at) VALUES (?, ?, ?, ?)",
            (name, source_type, metadata, now),
        )
        source_id = cursor.lastrowid
        chunk_rows = [
            (
                source_id,
                name,
                c["location"],
                idx,
                c["text"],
            )
            for idx, c in enumerate(chunks)
        ]
        cursor.executemany(
            """
            INSERT INTO chunks (source_id, source_name, location_label, chunk_index, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            chunk_rows,
        )
        conn.commit()
    return source_id


def db_get_sources() -> List[Dict[str, Any]]:
    """Retrieve all stored sources."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT s.id, s.name, s.source_type, s.metadata, s.created_at,
                   COUNT(c.id) as chunk_count
            FROM sources s
            LEFT JOIN chunks c ON s.id = c.source_id
            GROUP BY s.id
            ORDER BY s.id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def db_get_all_chunks(selected_source_ids: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Retrieve chunks, optionally filtered by active source IDs."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if selected_source_ids:
            placeholders = ",".join("?" for _ in selected_source_ids)
            query = f"""
                SELECT id, source_id, source_name, location_label, chunk_index, content
                FROM chunks
                WHERE source_id IN ({placeholders})
                ORDER BY source_id ASC, chunk_index ASC
            """
            rows = conn.execute(query, selected_source_ids).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, source_id, source_name, location_label, chunk_index, content
                FROM chunks
                ORDER BY source_id ASC, chunk_index ASC
                """
            ).fetchall()
    return [dict(r) for r in rows]


def db_delete_source(source_id: int) -> None:
    """Delete a single source and its chunks."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
        conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        conn.commit()


def db_clear_workspace() -> None:
    """Remove all sources, chunks, and chat history."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM sources")
        conn.execute("DELETE FROM chat_history")
        conn.commit()


def db_save_message(role: str, content: str) -> None:
    """Persist a chat message."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO chat_history (role, content, created_at) VALUES (?, ?, ?)",
            (role, content, now),
        )
        conn.commit()


def db_get_chat_history() -> List[Dict[str, str]]:
    """Load persisted chat history."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT role, content, created_at FROM chat_history ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def db_clear_chat_history() -> None:
    """Clear only the chat conversation."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM chat_history")
        conn.commit()


# ==============================================================================
# TEXT CHUNKING & DOCUMENT EXTRACTION
# ==============================================================================
def split_text_into_chunks(
    text: str, location: str, chunk_size: int = 1200, overlap: int = 200
) -> List[Dict[str, str]]:
    """Split text cleanly along paragraph/sentence boundaries while preserving location metadata."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []

    chunks = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at newline or period
            break_pos = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if break_pos == -1:
                break_pos = cleaned.rfind(". ", start + chunk_size // 2, end)
                if break_pos != -1:
                    break_pos += 1
            if break_pos != -1:
                end = break_pos

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append({"location": location, "text": segment})

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_pdf(file_bytes: bytes) -> Tuple[List[Dict[str, str]], str]:
    """Extract text page-by-page from a PDF using PyPDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    if reader.is_encrypted:
        raise ValueError("PDF is password-protected/encrypted and cannot be read.")
    if len(reader.pages) == 0:
        raise ValueError("PDF contains zero pages.")

    all_chunks: List[Dict[str, str]] = []
    pages_with_text = 0

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages_with_text += 1
            page_chunks = split_text_into_chunks(
                page_text, location=f"Page {page_num}"
            )
            all_chunks.extend(page_chunks)

    if not all_chunks:
        raise ValueError(
            "No extractable text found in PDF (it may be a scanned image-only PDF)."
        )

    return all_chunks, f"{len(reader.pages)} pages ({pages_with_text} with text)"


def extract_docx(file_bytes: bytes) -> Tuple[List[Dict[str, str]], str]:
    """Extract paragraphs and tables from a DOCX file using python-docx."""
    doc = DocxDocument(io.BytesIO(file_bytes))
    sections: List[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            sections.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_vals:
                sections.append(" | ".join(row_vals))

    full_text = "\n\n".join(sections)
    if not full_text.strip():
        raise ValueError("The Word document appears to be empty.")

    chunks = split_text_into_chunks(full_text, location="Document Body")
    return chunks, f"{len(doc.paragraphs)} paragraphs"


def extract_plain_text(file_bytes: bytes, label: str = "Document") -> Tuple[List[Dict[str, str]], str]:
    """Extract TXT or Markdown files with UTF-8/Latin-1 fallback."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="ignore")

    if not text.strip():
        raise ValueError("The uploaded text file is empty.")

    chunks = split_text_into_chunks(text, location=label)
    return chunks, f"{len(text):,} characters"


def extract_csv(file_bytes: bytes) -> Tuple[List[Dict[str, str]], str]:
    """Convert CSV rows into readable structured chunks."""
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The CSV file contains no rows.")

    df = df.fillna("")
    rows_per_chunk = 25
    chunks: List[Dict[str, str]] = []

    for start_row in range(0, len(df), rows_per_chunk):
        subset = df.iloc[start_row : start_row + rows_per_chunk]
        lines = []
        for idx, row in subset.iterrows():
            row_str = "; ".join(f"{col}: {row[col]}" for col in df.columns)
            lines.append(f"Row {idx + 1}: {row_str}")
        chunks.append(
            {
                "location": f"Rows {start_row + 1}–{min(start_row + rows_per_chunk, len(df))}",
                "text": "\n".join(lines),
            }
        )

    return chunks, f"{len(df)} rows × {len(df.columns)} columns"


def extract_website(url: str) -> Tuple[str, List[Dict[str, str]], str]:
    """Scrape readable text from a public webpage."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid HTTP or HTTPS URL.")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        )
    }
    resp = requests.get(url.strip(), headers=headers, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else parsed.netloc
    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    raw_text = main_container.get_text(separator="\n")
    lines = [line.strip() for line in raw_text.splitlines() if len(line.strip()) > 2]
    clean_text = "\n\n".join(lines)

    if len(clean_text) < 50:
        raise ValueError("Could not extract sufficient readable text from this webpage.")

    chunks = split_text_into_chunks(clean_text, location=f"Web: {parsed.netloc}")
    return f"Web: {title[:70]}", chunks, url.strip()


def extract_youtube_video_id(url: str) -> Optional[str]:
    """Parse standard, shortened, embed, or shorts YouTube URLs."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        return parsed.path.lstrip("/").split("/")[0] or None
    if "youtube.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith(("/embed/", "/shorts/", "/v/")):
            parts = parsed.path.strip("/").split("/")
            return parts[1] if len(parts) > 1 else None
    return None


def format_timestamp(seconds: float) -> str:
    """Convert seconds into MM:SS or HH:MM:SS format."""
    total = int(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def extract_youtube_transcript(url: str) -> Tuple[str, List[Dict[str, str]], str]:
    """Fetch YouTube captions/transcripts with preserved timestamps."""
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Could not find a video ID.")

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.fetch(video_id)
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise ValueError(
            "Captions/transcripts are disabled or unavailable for this video. "
            "Use the manual transcript paste fallback below."
        ) from exc
    except VideoUnavailable as exc:
        raise ValueError("This YouTube video is unavailable or private.") from exc
    except Exception as exc:
        raise ValueError(
            f"YouTube blocked or failed transcript fetch ({exc}). "
            "Cloud/Colab IPs are sometimes rate-limited by YouTube—use the manual paste fallback below."
        ) from exc

    # Group transcript snippets into ~90-second timestamped blocks
    chunks: List[Dict[str, str]] = []
    buffer_lines: List[str] = []
    block_start: Optional[float] = None
    last_time: float = 0.0

    for entry in transcript_list:
        start = float(getattr(entry, "start", 0.0))
        text = str(getattr(entry, "text", "")).replace("\n", " ").strip()
        if not text:
            continue
        if block_start is None:
            block_start = start
        ts = format_timestamp(start)
        buffer_lines.append(f"[{ts}] {text}")
        last_time = start

        if (start - block_start) >= 90 and len(" ".join(buffer_lines)) >= 500:
            loc = f"Timestamp {format_timestamp(block_start)}–{format_timestamp(last_time)}"
            chunks.append({"location": loc, "text": "\n".join(buffer_lines)})
            buffer_lines = []
            block_start = None

    if buffer_lines and block_start is not None:
        loc = f"Timestamp {format_timestamp(block_start)}–{format_timestamp(last_time)}"
        chunks.append({"location": loc, "text": "\n".join(buffer_lines)})

    if not chunks:
        raise ValueError("Transcript was empty.")

    return f"YouTube ({video_id})", chunks, url.strip()


def process_manual_transcript(
    title: str, raw_transcript: str
) -> Tuple[str, List[Dict[str, str]], str]:
    """Process user-pasted YouTube transcript text while preserving any timestamps."""
    if len(raw_transcript.strip()) < 30:
        raise ValueError("Please paste at least 30 characters of transcript text.")
    clean_title = title.strip() or "Pasted YouTube Transcript"
    chunks = split_text_into_chunks(raw_transcript, location="Transcript")
    return f"YouTube (Manual): {clean_title}", chunks, "Manual Transcript Input"


# ==============================================================================
# SCIKIT-LEARN TF-IDF RETRIEVAL ENGINE
# ==============================================================================
def retrieve_relevant_chunks(
    query: str, chunks: List[Dict[str, Any]], top_k: int = 8
) -> List[Dict[str, Any]]:
    """Rank chunks against a user query using TF-IDF + Cosine Similarity."""
    if not chunks:
        return []
    if len(chunks) <= top_k:
        return chunks

    corpus = [
        f"{c['source_name']} ({c['location_label']}): {c['content']}" for c in chunks
    ]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])
        query_vec = tfidf_matrix[-1]
        doc_vecs = tfidf_matrix[:-1]
        scores = cosine_similarity(query_vec, doc_vecs).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        # If all similarity scores are 0 (e.g., generic prompt like "summarize everything"),
        # return evenly sampled chunks across all sources.
        if scores[top_indices[0]] <= 0.01:
            step = max(1, len(chunks) // top_k)
            return chunks[::step][:top_k]

        return [chunks[i] for i in top_indices]
    except ValueError:
        return chunks[:top_k]


def build_context_block(chunks: List[Dict[str, Any]], max_chars: int = 28000) -> str:
    """Format retrieved chunks with explicit source & page/timestamp citations."""
    formatted_parts = []
    total_chars = 0
    for c in chunks:
        entry = (
            f"--- SOURCE: {c['source_name']} | LOCATION: {c['location_label']} ---\n"
            f"{c['content']}\n"
        )
        if total_chars + len(entry) > max_chars:
            break
        formatted_parts.append(entry)
        total_chars += len(entry)
    return "\n".join(formatted_parts)


# ==============================================================================
# GEMINI API CLIENT & GENERATION HELPERS
# ==============================================================================
def get_gemini_client(api_key: str) -> genai.Client:
    """Instantiate official google-genai SDK client."""
    if not api_key or not api_key.strip():
        raise ValueError("Please enter your Gemini API key in the sidebar.")
    return genai.Client(api_key=api_key.strip())


def generate_gemini_text(
    api_key: str,
    model_name: str,
    prompt: str,
    system_instruction: str,
    temperature: float = 0.3,
) -> str:
    """Call Gemini Flash via google-genai SDK."""
    client = get_gemini_client(api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )
    return response.text or "No response generated."


def generate_gemini_json(
    api_key: str,
    model_name: str,
    prompt: str,
    system_instruction: str,
) -> Any:
    """Generate structured JSON output for Flashcards and Quizzes."""
    client = get_gemini_client(api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    raw = (response.text or "").strip()
    # Strip accidental markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


# ==============================================================================
# REPORTLAB PDF & AUDIO (gTTS) EXPORT HELPERS
# ==============================================================================
def create_pdf_bytes(title: str, markdown_body: str) -> bytes:
    """Generate a clean, downloadable PDF using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SourceMindTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "SourceMindH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "SourceMindBody",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=14.5,
        spaceAfter=6,
    )

    story = [
        Paragraph(f"SourceMind AI — {title}", title_style),
        Paragraph(
            f"Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')}",
            styles["Italic"],
        ),
        Spacer(1, 14),
    ]

    for line in markdown_body.splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 6))
            continue

        # Escape XML characters for ReportLab Paragraph
        safe = (
            stripped.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        # Convert basic bold markdown **text** -> <b>text</b>
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)

        if safe.startswith("### "):
            story.append(Paragraph(safe[4:], h2_style))
        elif safe.startswith("## "):
            story.append(Paragraph(safe[3:], h2_style))
        elif safe.startswith("# "):
            story.append(Paragraph(safe[2:], h2_style))
        elif safe.startswith(("- ", "* ")):
            story.append(Paragraph(f"&bull; {safe[2:]}", body_style))
        else:
            story.append(Paragraph(safe, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def synthesize_audio_mp3(script_text: str) -> Optional[bytes]:
    """Convert podcast script or summary into spoken MP3 audio using gTTS."""
    try:
        from gtts import gTTS

        # Clean markdown symbols for natural speech
        clean_speech = re.sub(r"[#*`_>\[\]]", "", script_text)
        clean_speech = re.sub(r"\s+", " ", clean_speech).strip()
        # Limit to ~4500 chars so TTS completes quickly and reliably
        clean_speech = clean_speech[:4500]
        if not clean_speech:
            return None

        tts = gTTS(text=clean_speech, lang="en", slow=False)
        audio_buf = io.BytesIO()
        tts.write_to_fp(audio_buf)
        audio_buf.seek(0)
        return audio_buf.getvalue()
    except Exception:
        return None


def render_mermaid_diagram(mermaid_code: str) -> None:
    """Render an interactive Mermaid.js diagram directly inside Streamlit."""
    clean_code = re.sub(r"^```(?:mermaid)?\s*", "", mermaid_code.strip())
    clean_code = re.sub(r"\s*```$", "", clean_code).strip()
    html = f"""
    <div style="background:#ffffff; padding:16px; border-radius:10px; overflow-x:auto;">
      <pre class="mermaid">
{clean_code}
      </pre>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
    </script>
    """
    st.components.v1.html(html, height=460, scrolling=True)


# ==============================================================================
# STUDIO PROMPT TEMPLATES
# ==============================================================================
STUDIO_PROMPTS = {
    "Document Summary": (
        "Create a comprehensive, well-structured executive summary of the provided sources. "
        "Include: (1) High-level overview, (2) Key themes and arguments with inline citations "
        "[Source Name, Location], and (3) Critical takeaways."
    ),
    "Detailed Study Guide": (
        "Build a thorough academic study guide from the sources. Include: "
        "(1) Core Concepts & Definitions, (2) Detailed Topic Breakdown, "
        "(3) Key Formulas/Frameworks/Facts, and (4) Self-Review Checklist. Cite sources."
    ),
    "Important Questions & Answers": (
        "Generate 10 high-value exam and comprehension questions with detailed, accurate answers "
        "grounded strictly in the provided sources. Include citations for every answer."
    ),
    "Mind Map (Mermaid Syntax)": (
        "Generate a clean, valid Mermaid.js `mindmap` diagram summarizing the hierarchy of topics "
        "across the sources. Output ONLY valid Mermaid syntax starting with `mindmap` and `  root((Main Topic))`. "
        "Keep node labels concise (2-5 words) and avoid special characters like parentheses or quotes inside node text."
    ),
    "Podcast-Style Discussion Script": (
        "Write an engaging, natural two-host educational podcast script ('Alex' and 'Sam') discussing "
        "the core insights, surprising facts, and practical implications of the uploaded sources. "
        "Keep dialogue lively, accurate, and grounded in the documents."
    ),
    "Presentation Outline": (
        "Create a 10-slide presentation outline based on the sources. For each slide, provide: "
        "Slide Title, 3-4 concise bullet points, Visual/Chart suggestion, and Speaker Notes."
    ),
    "Research Report": (
        "Write a formal analytical research report synthesizing the uploaded sources. Include: "
        "Abstract, Introduction, Methodology/Source Scope, Findings & Analysis (with citations), "
        "Limitations/Gaps, and Conclusion."
    ),
    "Compare Multiple Documents": (
        "Compare and contrast the uploaded sources systematically. Create a Markdown comparison table "
        "highlighting: Main Thesis/Focus, Key Evidence, Agreements, Contradictions/Differences, and Unique Contributions."
    ),
}


# ==============================================================================
# INITIALIZE SESSION STATE & DATABASE
# ==============================================================================
init_db()

if "studio_output" not in st.session_state:
    st.session_state.studio_output = ""
if "studio_title" not in st.session_state:
    st.session_state.studio_title = ""
if "flashcards" not in st.session_state:
    st.session_state.flashcards = []
if "fc_index" not in st.session_state:
    st.session_state.fc_index = 0
if "fc_flipped" not in st.session_state:
    st.session_state.fc_flipped = False
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = []
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None


# ==============================================================================
# SIDEBAR: API CONFIGURATION & PERSISTENT SOURCE LIBRARY
# ==============================================================================
with st.sidebar:
    st.title("🧠 SourceMind AI")
    st.caption("NotebookLM-Inspired Research & Study Assistant")

    default_key = os.environ.get("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        placeholder="AIzaSy...",
        help="Get a free API key from Google AI Studio (aistudio.google.com).",
    )

    selected_model = st.selectbox(
        "Gemini Model",
        options=AVAILABLE_MODELS,
        index=0,
        help="gemini-3.5-flash offers 1M token context, fast speed, and strong reasoning.",
    )

    st.divider()

    # Persistent Source Library Display
    sources = db_get_sources()
    st.subheader(f"📚 Source Library ({len(sources)})")

    active_source_ids: List[int] = []
    if not sources:
        st.info("No sources uploaded yet. Add files, web links, or YouTube videos in the **Sources** tab.")
    else:
        select_all = st.checkbox("Select All Sources for AI Context", value=True)
        for src in sources:
            col_chk, col_del = st.columns([0.82, 0.18])
            with col_chk:
                checked = st.checkbox(
                    f"**{src['name']}**\n\n`{src['source_type']}` · {src['chunk_count']} chunks",
                    value=select_all,
                    key=f"src_chk_{src['id']}",
                )
                if checked:
                    active_source_ids.append(src["id"])
            with col_del:
                if st.button("🗑️", key=f"del_src_{src['id']}", help=f"Remove {src['name']}"):
                    db_delete_source(src["id"])
                    st.rerun()

        st.divider()
        if st.button("🧹 Clear Entire Workspace", type="secondary", use_container_width=True):
            db_clear_workspace()
            st.session_state.studio_output = ""
            st.session_state.flashcards = []
            st.session_state.quiz_questions = []
            st.session_state.audio_bytes = None
            st.rerun()


# ==============================================================================
# MAIN WORKSPACE TABS
# ==============================================================================
tab_sources, tab_chat, tab_studio, tab_flashcards, tab_quiz = st.tabs(
    [
        "📂 1. Add Sources",
        "💬 2. Chat With Sources",
        "✨ 3. Studio & Export",
        "🗂️ 4. Flashcards",
        "📝 5. Interactive Quiz",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: SOURCE INGESTION (FILES, WEBSITES, YOUTUBE)
# ------------------------------------------------------------------------------
with tab_sources:
    st.header("Import Knowledge Sources")
    st.write(
        "Upload documents, scrape web articles, or extract timestamped YouTube transcripts. "
        "All sources are stored persistently in SQLite."
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Supported formats: PDF, DOCX, TXT, MD, CSV",
            type=["pdf", "docx", "txt", "md", "csv"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Process Uploaded Files", type="primary"):
            progress_bar = st.progress(0)
            for idx, up_file in enumerate(uploaded_files):
                status_box = st.status(f"Processing **{up_file.name}**...", expanded=True)
                try:
                    raw_bytes = up_file.read()
                    if not raw_bytes:
                        raise ValueError("File is 0 bytes (empty).")

                    ext = up_file.name.rsplit(".", 1)[-1].lower()
                    if ext == "pdf":
                        chunks, meta = extract_pdf(raw_bytes)
                        stype = "PDF"
                    elif ext == "docx":
                        chunks, meta = extract_docx(raw_bytes)
                        stype = "DOCX"
                    elif ext == "txt":
                        chunks, meta = extract_plain_text(raw_bytes, label="Text File")
                        stype = "TXT"
                    elif ext == "md":
                        chunks, meta = extract_plain_text(raw_bytes, label="Markdown")
                        stype = "Markdown"
                    elif ext == "csv":
                        chunks, meta = extract_csv(raw_bytes)
                        stype = "CSV"
                    else:
                        raise ValueError(f"Unsupported file type: .{ext}")

                    db_add_source(up_file.name, stype, chunks, metadata=meta)
                    status_box.update(
                        label=f"✅ Indexed **{up_file.name}** ({meta}, {len(chunks)} chunks)",
                        state="complete",
                    )
                except Exception as exc:
                    status_box.update(
                        label=f"❌ Failed **{up_file.name}**: {exc}",
                        state="error",
                    )
                progress_bar.progress((idx + 1) / len(uploaded_files))
            st.success("File batch finished! Check the sidebar Source Library.")

    with col_right:
        st.subheader("🌐 Import Website URL")
        web_url = st.text_input(
            "Article or Documentation URL",
            placeholder="https://en.wikipedia.org/wiki/Artificial_intelligence",
        )
        if st.button("Import Webpage"):
            if not web_url.strip():
                st.warning("Please enter a website URL first.")
            else:
                with st.spinner("Fetching and extracting webpage content..."):
                    try:
                        title, chunks, meta = extract_website(web_url)
                        db_add_source(title, "Website", chunks, metadata=meta)
                        st.success(f"✅ Added **{title}** ({len(chunks)} chunks)")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"❌ Website import error: {exc}")

        st.divider()

        st.subheader("🎥 Import YouTube Transcript")
        st.info(
            "**Note:** SourceMind AI extracts available YouTube **captions/transcripts with timestamps**. "
            "It does **not** visually analyze raw video frames or audio streams without captions."
        )
        yt_url = st.text_input(
            "YouTube Video URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        if st.button("Extract YouTube Transcript"):
            if not yt_url.strip():
                st.warning("Please enter a YouTube video URL.")
            else:
                with st.spinner("Retrieving YouTube captions..."):
                    try:
                        title, chunks, meta = extract_youtube_transcript(yt_url)
                        db_add_source(title, "YouTube", chunks, metadata=meta)
                        st.success(f"✅ Imported **{title}** ({len(chunks)} timestamped blocks)")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"❌ {exc}")

        with st.expander("📋 Manual Transcript Paste Fallback (If YouTube Blocks Auto-Fetch)"):
            manual_yt_title = st.text_input(
                "Video Title", placeholder="e.g., CS50 Lecture 1 - C"
            )
            manual_yt_text = st.text_area(
                "Paste Transcript Here (timestamps like [02:15] are automatically preserved)",
                height=140,
            )
            if st.button("Save Manual Transcript"):
                try:
                    title, chunks, meta = process_manual_transcript(
                        manual_yt_title, manual_yt_text
                    )
                    db_add_source(title, "YouTube (Manual)", chunks, metadata=meta)
                    st.success(f"✅ Saved **{title}** ({len(chunks)} chunks)")
                    st.rerun()
                except Exception as exc:
                    st.error(f"❌ {exc}")

    # Overview Table of Current Library
    if sources:
        st.divider()
        st.subheader("Current Persistent Library Overview")
        df_sources = pd.DataFrame(sources)[
            ["id", "name", "source_type", "metadata", "chunk_count", "created_at"]
        ]
        df_sources.columns = ["ID", "Source Name", "Type", "Details", "Chunks", "Added At"]
        st.dataframe(df_sources, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# TAB 2: NOTEBOOKLM-STYLE CHAT WITH SOURCES
# ------------------------------------------------------------------------------
with tab_chat:
    col_chat_hdr, col_chat_clr = st.columns([0.82, 0.18])
    with col_chat_hdr:
        st.header("Chat With Your Sources")
        st.caption(
            f"Active sources selected in sidebar: **{len(active_source_ids)}** | "
            "Answers cite exact source names, page numbers, or timestamps."
        )
    with col_chat_clr:
        if st.button("Clear Chat", use_container_width=True):
            db_clear_chat_history()
            st.rerun()

    # Display persisted chat history
    history = db_get_chat_history()
    if not history:
        st.info(
            "Ask any question about your uploaded documents, compare arguments across sources, "
            "or request explanations grounded in your library."
        )

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question grounded in your selected sources...")
    if user_query:
        if not active_source_ids:
            st.warning("Please upload and select at least one source in the sidebar first.")
        elif not api_key.strip():
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            db_save_message("user", user_query)
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching sources & generating cited answer..."):
                    try:
                        candidate_chunks = db_get_all_chunks(active_source_ids)
                        top_chunks = retrieve_relevant_chunks(
                            user_query, candidate_chunks, top_k=10
                        )
                        context_str = build_context_block(top_chunks)

                        system_prompt = (
                            "You are SourceMind AI, a rigorous research assistant modeled after Google NotebookLM. "
                            "Answer the user's question strictly using the provided SOURCE EXCERPTS. "
                            "Always include inline citations formatted as **[Source Name, Location]** "
                            "(e.g., **[Lecture1.pdf, Page 4]** or **[YouTube (abc), Timestamp 03:10–04:40]**). "
                            "If the answer cannot be found in the sources, state that clearly rather than guessing."
                        )
                        full_prompt = (
                            f"SOURCE EXCERPTS:\n{context_str}\n\n"
                            f"USER QUESTION:\n{user_query}"
                        )
                        reply = generate_gemini_text(
                            api_key=api_key,
                            model_name=selected_model,
                            prompt=full_prompt,
                            system_instruction=system_prompt,
                            temperature=0.2,
                        )
                        st.markdown(reply)
                        db_save_message("assistant", reply)

                        with st.expander("🔍 View Retrieved Source Passages Used"):
                            for ch in top_chunks:
                                st.markdown(
                                    f"**{ch['source_name']}** (`{ch['location_label']}`)\n\n"
                                    f"> {ch['content'][:450]}..."
                                )
                    except Exception as exc:
                        st.error(f"Error generating response: {exc}")


# ------------------------------------------------------------------------------
# TAB 3: STUDIO TOOLS, MIND MAPS, AUDIO OVERVIEW & EXPORTS
# ------------------------------------------------------------------------------
with tab_studio:
    st.header("AI Research & Study Studio")
    st.write(
        "Transform your selected sources into study guides, mind maps, podcast scripts, "
        "comparison matrices, and downloadable reports."
    )

    col_tool, col_focus = st.columns([0.5, 0.5])
    with col_tool:
        studio_choice = st.selectbox(
            "Select Studio Deliverable",
            options=list(STUDIO_PROMPTS.keys()),
        )
    with col_focus:
        custom_focus = st.text_input(
            "Optional Focus Topic / Custom Instructions",
            placeholder="e.g., Focus on Chapter 3 algorithms or compare methodology sections",
        )

    if st.button("🚀 Generate Studio Output", type="primary"):
        if not active_source_ids:
            st.warning("Select at least one source in the sidebar first.")
        elif not api_key.strip():
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner(f"Generating {studio_choice} with {selected_model}..."):
                try:
                    all_chunks = db_get_all_chunks(active_source_ids)
                    query_hint = custom_focus.strip() or studio_choice
                    selected_chunks = retrieve_relevant_chunks(
                        query_hint, all_chunks, top_k=14
                    )
                    context_str = build_context_block(selected_chunks, max_chars=36000)

                    instruction = STUDIO_PROMPTS[studio_choice]
                    if custom_focus.strip():
                        instruction += f"\n\nAdditional User Focus: {custom_focus.strip()}"

                    sys_msg = (
                        "You are SourceMind AI Studio. Produce clean, well-formatted Markdown "
                        "strictly grounded in the provided sources with clear source citations."
                    )
                    output = generate_gemini_text(
                        api_key=api_key,
                        model_name=selected_model,
                        prompt=f"SOURCES:\n{context_str}\n\nTASK:\n{instruction}",
                        system_instruction=sys_msg,
                        temperature=0.35,
                    )
                    st.session_state.studio_title = studio_choice
                    st.session_state.studio_output = output
                    st.session_state.audio_bytes = None
                except Exception as exc:
                    st.error(f"Studio generation error: {exc}")

    # Render generated Studio artifact
    if st.session_state.studio_output:
        st.divider()
        st.subheader(f"📄 {st.session_state.studio_title}")

        # Special Visual Renderer for Mermaid Mind Maps
        if "Mind Map" in st.session_state.studio_title:
            st.markdown("#### Interactive Visual Mind Map")
            render_mermaid_diagram(st.session_state.studio_output)
            with st.expander("View Raw Mermaid Syntax"):
                st.code(st.session_state.studio_output, language="mermaid")
        else:
            st.markdown(st.session_state.studio_output)

        # Export & Audio Overview Bar
        st.divider()
        st.subheader("📤 Export & Audio Learning")
        exp_col1, exp_col2, exp_col3 = st.columns(3)

        with exp_col1:
            st.download_button(
                label="⬇️ Download Markdown (.md)",
                data=st.session_state.studio_output.encode("utf-8"),
                file_name=f"sourcemind_{st.session_state.studio_title.lower().replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with exp_col2:
            pdf_data = create_pdf_bytes(
                st.session_state.studio_title, st.session_state.studio_output
            )
            st.download_button(
                label="⬇️ Download PDF Report (.pdf)",
                data=pdf_data,
                file_name=f"sourcemind_{st.session_state.studio_title.lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with exp_col3:
            if st.button("🎧 Generate Audio Overview (MP3)", use_container_width=True):
                with st.spinner("Synthesizing spoken audio overview..."):
                    audio_mp3 = synthesize_audio_mp3(st.session_state.studio_output)
                    if audio_mp3:
                        st.session_state.audio_bytes = audio_mp3
                    else:
                        st.warning(
                            "Audio generation unavailable (check internet access or gTTS installation)."
                        )

        if st.session_state.audio_bytes:
            st.audio(st.session_state.audio_bytes, format="audio/mp3")
            st.download_button(
                label="⬇️ Download Audio Overview (.mp3)",
                data=st.session_state.audio_bytes,
                file_name="sourcemind_audio_overview.mp3",
                mime="audio/mpeg",
            )


# ------------------------------------------------------------------------------
# TAB 4: INTERACTIVE FLASHCARD DECK
# ------------------------------------------------------------------------------
with tab_flashcards:
    st.header("🗂️ Active Recall Flashcards")
    st.write("Generate interactive study flashcards directly from your uploaded materials.")

    fc_col1, fc_col2 = st.columns([0.3, 0.7])
    with fc_col1:
        num_cards = st.slider("Number of Flashcards", min_value=4, max_value=20, value=8)
    with fc_col2:
        fc_topic = st.text_input(
            "Topic Filter (Optional)",
            placeholder="Leave blank to cover all selected sources",
        )

    if st.button("✨ Generate Flashcards", type="primary"):
        if not active_source_ids:
            st.warning("Please select at least one source in the sidebar.")
        elif not api_key.strip():
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Creating flashcards from sources..."):
                try:
                    chunks = db_get_all_chunks(active_source_ids)
                    picked = retrieve_relevant_chunks(
                        fc_topic.strip() or "key concepts definitions facts", chunks, top_k=12
                    )
                    ctx = build_context_block(picked)
                    prompt = (
                        f"Generate {num_cards} study flashcards from the following sources.\n"
                        f"Return a JSON array of objects, where each object has keys:\n"
                        f'- "front": concise question, term, or concept\n'
                        f'- "back": clear, accurate answer grounded in the text\n'
                        f'- "citation": source name and page/timestamp\n\n'
                        f"SOURCES:\n{ctx}"
                    )
                    cards = generate_gemini_json(
                        api_key=api_key,
                        model_name=selected_model,
                        prompt=prompt,
                        system_instruction="You output strictly valid JSON arrays of flashcards.",
                    )
                    if isinstance(cards, list) and len(cards) > 0:
                        st.session_state.flashcards = cards
                        st.session_state.fc_index = 0
                        st.session_state.fc_flipped = False
                    else:
                        st.error("Model returned an empty flashcard set. Try again.")
                except Exception as exc:
                    st.error(f"Flashcard generation error: {exc}")

    if st.session_state.flashcards:
        cards = st.session_state.flashcards
        idx = st.session_state.fc_index % len(cards)
        card = cards[idx]

        st.divider()
        st.caption(f"Card **{idx + 1}** of **{len(cards)}** · Source: `{card.get('citation', 'N/A')}`")

        side_label = "ANSWER / BACK" if st.session_state.fc_flipped else "QUESTION / FRONT"
        card_text = card.get("back", "") if st.session_state.fc_flipped else card.get("front", "")

        st.markdown(
            f"""
            <div class="flashcard-box">
                <div class="badge">{side_label}</div>
                <div style="font-size: 20px; font-weight: 500; color: #f8fafc;">
                    {card_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav1, nav2, nav3 = st.columns([1, 1, 1])
        with nav1:
            if st.button("⬅️ Previous", use_container_width=True):
                st.session_state.fc_index = (idx - 1) % len(cards)
                st.session_state.fc_flipped = False
                st.rerun()
        with nav2:
            if st.button("🔄 Flip Card", type="primary", use_container_width=True):
                st.session_state.fc_flipped = not st.session_state.fc_flipped
                st.rerun()
        with nav3:
            if st.button("Next ➡️", use_container_width=True):
                st.session_state.fc_index = (idx + 1) % len(cards)
                st.session_state.fc_flipped = False
                st.rerun()

        # Export Flashcards as CSV
        fc_df = pd.DataFrame(cards)
        st.download_button(
            "⬇️ Export Flashcards (.csv)",
            data=fc_df.to_csv(index=False).encode("utf-8"),
            file_name="sourcemind_flashcards.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# TAB 5: INTERACTIVE MCQ QUIZ ENGINE
# ------------------------------------------------------------------------------
with tab_quiz:
    st.header("📝 Interactive MCQ Quiz")
    st.write("Test your understanding with auto-graded multiple-choice questions and explanations.")

    qz_col1, qz_col2 = st.columns([0.3, 0.7])
    with qz_col1:
        num_q = st.slider("Number of Questions", min_value=3, max_value=15, value=5)
    with qz_col2:
        qz_topic = st.text_input(
            "Quiz Focus Topic (Optional)",
            placeholder="e.g., Network layers, Chapter 2, or leave blank for general quiz",
        )

    if st.button("🎯 Generate MCQ Quiz", type="primary"):
        if not active_source_ids:
            st.warning("Please select at least one source in the sidebar.")
        elif not api_key.strip():
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Building quiz from your sources..."):
                try:
                    chunks = db_get_all_chunks(active_source_ids)
                    picked = retrieve_relevant_chunks(
                        qz_topic.strip() or "important concepts facts processes", chunks, top_k=12
                    )
                    ctx = build_context_block(picked)
                    prompt = (
                        f"Create {num_q} multiple-choice questions based strictly on the sources below.\n"
                        f"Return a JSON array of objects, each with:\n"
                        f'- "question": string\n'
                        f'- "options": array of exactly 4 distinct answer strings\n'
                        f'- "answer_index": integer (0, 1, 2, or 3) indicating the correct option\n'
                        f'- "explanation": string explaining why the answer is correct with source citation\n\n'
                        f"SOURCES:\n{ctx}"
                    )
                    quiz_data = generate_gemini_json(
                        api_key=api_key,
                        model_name=selected_model,
                        prompt=prompt,
                        system_instruction="You output strictly valid JSON arrays of multiple-choice questions.",
                    )
                    if isinstance(quiz_data, list) and len(quiz_data) > 0:
                        st.session_state.quiz_questions = quiz_data
                        st.session_state.quiz_submitted = False
                    else:
                        st.error("Could not generate valid quiz questions. Try again.")
                except Exception as exc:
                    st.error(f"Quiz generation error: {exc}")

    if st.session_state.quiz_questions:
        st.divider()
        with st.form("mcq_quiz_form"):
            user_answers: Dict[int, Optional[int]] = {}
            for q_idx, q_item in enumerate(st.session_state.quiz_questions):
                st.markdown(f"**Q{q_idx + 1}. {q_item.get('question', '')}**")
                options = q_item.get("options", [])
                choice = st.radio(
                    f"Select answer for Q{q_idx + 1}",
                    options=range(len(options)),
                    format_func=lambda i, opts=options: opts[i],
                    index=None,
                    key=f"quiz_q_{q_idx}",
                    label_visibility="collapsed",
                )
                user_answers[q_idx] = choice
                st.write("")

            submitted = st.form_submit_button("✅ Submit Quiz & Grade", type="primary")
            if submitted:
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            total = len(st.session_state.quiz_questions)
            for q_idx, q_item in enumerate(st.session_state.quiz_questions):
                chosen = st.session_state.get(f"quiz_q_{q_idx}")
                correct_idx = int(q_item.get("answer_index", 0))
                options = q_item.get("options", [])
                correct_text = options[correct_idx] if 0 <= correct_idx < len(options) else ""

                if chosen == correct_idx:
                    score += 1
                    st.success(f"**Q{q_idx + 1}: Correct!** ({correct_text})")
                else:
                    chosen_text = (
                        options[chosen]
                        if chosen is not None and 0 <= chosen < len(options)
                        else "No answer selected"
                    )
                    st.error(
                        f"**Q{q_idx + 1}: Incorrect.** You selected: *{chosen_text}* | "
                        f"Correct answer: **{correct_text}**"
                    )
                st.caption(f"💡 Explanation: {q_item.get('explanation', '')}")

            pct = round((score / total) * 100)
            st.metric("Final Score", f"{score} / {total} ({pct}%)")
