# 🧠 SourceMind AI

**SourceMind AI** is a NotebookLM-inspired AI research and study workspace built with **Python**, **Streamlit**, **Google Gemini (`google-genai` SDK)**, **SQLite**, and **Scikit-learn**. Students and researchers can upload documents, scrape articles, import timestamped YouTube transcripts, chat with cited sources, generate interactive mind maps, flashcards, auto-graded MCQ quizzes, PDF reports, and spoken audio overviews.

---

## ✨ Features

- **Multi-Format Source Ingestion:**
  - **Documents:** PDF (`pypdf`), Word (`.docx` via `python-docx`), Plain Text (`.txt`), Markdown (`.md`), and tabular `.csv` files.
  - **Websites:** Extracts clean article text from public URLs (`requests` + `BeautifulSoup`).
  - **YouTube Videos:** Extracts available captions/transcripts with preserved timestamps (`youtube-transcript-api`) plus a **manual transcript paste fallback** when YouTube restricts cloud/Colab IPs. *(Note: Extracts text transcripts only; does not visually analyze video frames.)*
- **Persistent SQLite Source Library:** Stores documents, chunks, page/timestamp metadata, and chat history locally in `sourcemind_library.db`. Select/deselect individual sources, delete single items, or clear the entire workspace.
- **TF-IDF + Cosine Similarity Retrieval:** Uses `scikit-learn` to rank and retrieve the most relevant source chunks for every prompt.
- **NotebookLM-Style Cited Chat:** Answers questions strictly from your selected sources with inline `[Source Name, Page/Timestamp]` citations.
- **AI Study Studio:**
  - Document Summary, Detailed Study Guide, Important Q&A, Research Report, Presentation Outline, Podcast Discussion Script, and Multi-Document Comparison Table.
  - **Visual Mind Maps:** Generates and renders interactive **Mermaid.js** diagrams directly in the browser.
  - **Active Recall Flashcards:** Flip-card interface with CSV export.
  - **Interactive MCQ Quiz:** Auto-graded multiple-choice quizzes with explanations.
  - **Exports & Audio Learning:** Download any Studio artifact as **Markdown (`.md`)**, **PDF (`.pdf` via ReportLab)**, or listen to a synthesized **MP3 Audio Overview (`gTTS`)**.

---

## 🤖 Why `gemini-3.5-flash`?

SourceMind AI uses **`gemini-3.5-flash`** via the official `google-genai` Python SDK because:
1. **1M-Token Context Window & 64K+ Output Limit:** Handles large multi-document contexts and long study guides without truncation.
2. **Low Latency & Cost Efficiency:** Ideal for interactive student workflows (chat, flashcards, quizzes) on free or low-cost Gemini API keys.
3. **Native Structured JSON Output:** Ensures reliable parsing for interactive flashcards and multiple-choice quizzes.

*(You can also switch to `gemini-3.5-flash-lite` or `gemini-4-hydrogen` in the app's sidebar.)*

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/sourcemind-ai.git
   cd sourcemind-ai
