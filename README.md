# EduVideoQA: A RAG-Based Personalized Lecture Assistant for Interactive Learning

Upload a lecture once → transcribe → index → chat with timestamped, lecture-grounded answers,
plus summary, revision notes and MCQs.

## Run in Colab (T4)
Use `EduVideoQA_Colab.ipynb` (4 cells) or: `pip install -r requirements.txt` then `python app.py`.

## Stack
Whisper-small (HF pipeline) · all-MiniLM-L6-v2 (384-d) · FAISS IndexFlatL2 · Qwen2.5-1.5B-Instruct (fp16) · Gradio 5.

## Currently implemented
- Audio extraction (FFmpeg stream, constant memory) → Whisper with segment timestamps
- ~100-word chunks built from whole segments, 1-segment overlap, each keeps start/end
- Normalised embeddings + exact L2 search (ranking identical to cosine), top-4 chunks
- Grounded prompt, refusal sentence, similarity floor, timestamps added by code (not by the LLM)
- Follow-ups: LLM rewrites the question to a standalone one using the last 2 exchanges
- "Ask at timestamp" (15:30, "minute 12"): returns chunks within ±45 s
- Broad questions ("main concept?") use 6 evenly spaced chunks
- Summary / revision notes / MCQs via windowed map-reduce; results cached
- Experimental visual mode: frames near retrieved timestamps are described on demand by
  llava-onevision-0.5b and added to the context (frames are NOT indexed)

## Future enhancement (not implemented)
Frame/OCR indexing, clickable timestamps that seek the player, reranking, multilingual lectures,
persistence across restarts, fine-tuning, multi-user scaling.

## Limitations
A 1.5B model can still make mistakes or misread context; grounding lowers, not eliminates,
hallucination. MCQ answer keys must be checked. Timestamps are chunk-level (roughly 30–60 s).
Whisper-small can mis-hear technical terms. Sessions live in memory only.
