"""EduVideoQA - Gradio UI. Run: python app.py   (or import app; app.demo.launch() in Colab)."""
import json
import os
import traceback
import uuid

import gradio as gr

import edu_tools
import qa
import rag
import transcription
import video_processor as vp
from llm import load_llm
from utils import word_count

SESSIONS = {}           # session id -> rag.Session (heavy objects stay server-side)
MAX_MINUTES = 180
EXAMPLES = ["What is the main concept discussed?", "Explain that in simple terms.",
            "What was explained around 05:00?", "Give me an example mentioned in the lecture."]


def process(video, progress=gr.Progress()):
    try:
        vp.check_ffmpeg()
        vp.validate(video)
        dur = vp.get_duration(video)
        if dur is not None and dur < 5:
            raise vp.VideoError("The video is too short (under 5 seconds).")
        if dur is not None and dur > MAX_MINUTES * 60:
            raise vp.VideoError(f"Video is longer than {MAX_MINUTES} minutes; please trim it.")
        if not vp.has_audio(video):
            raise vp.VideoError("This video has no audio track, so it cannot be transcribed.")
        sid = uuid.uuid4().hex[:8]
        work = os.path.join("data", sid)
        os.makedirs(work, exist_ok=True)

        progress(0.05, desc="Extracting audio...")
        wav = vp.extract_audio(video, os.path.join(work, "audio.wav"))
        progress(0.15, desc="Transcribing with Whisper (longest step)...")
        segs = transcription.transcribe(wav, dur)
        os.remove(wav)
        if sum(word_count(x["text"]) for x in segs) < 20:
            raise vp.VideoError("Almost no speech was detected, so there is nothing to build a lecture index from.")

        progress(0.75, desc="Chunking and embedding...")
        chunks = rag.build_chunks(segs)
        index = rag.build_index(chunks)
        with open(os.path.join(work, "transcript.json"), "w") as f:
            json.dump({"segments": segs, "chunks": chunks}, f, indent=1)

        progress(0.9, desc="Loading language model...")
        load_llm()
        SESSIONS[sid] = rag.Session(sid, video, dur, segs, chunks, index)
        msg = "✅ Lecture ready. You can now ask questions."
        status = f"{msg}\n{len(segs)} transcript segments → {len(chunks)} chunks indexed."
        return status, sid, [{"role": "assistant", "content": msg}]
    except (vp.VideoError, RuntimeError) as e:
        return f"❌ {e}", None, []
    except Exception as e:
        traceback.print_exc()
        return f"❌ Unexpected error: {e}", None, []


def _need_session(chat, sid):
    if sid not in SESSIONS:
        chat = (chat or []) + [{"role": "assistant", "content": "Please upload a lecture and click **Process Lecture** first."}]
        return None, chat
    return SESSIONS[sid], chat or []


def respond(question, chat, sid, use_visual):
    s, chat = _need_session(chat, sid)
    if s is None:
        return "", chat
    if not (question or "").strip():
        return "", chat + [{"role": "assistant", "content": "Please type a question first."}]
    try:
        ans = qa.answer_question(s, question, use_visual)
    except Exception as e:
        traceback.print_exc()
        ans = f"⚠️ Could not answer: {e}"
    return "", chat + [{"role": "user", "content": question}, {"role": "assistant", "content": ans}]


def run_tool(label, fn, chat, sid):
    s, chat = _need_session(chat, sid)
    if s is None:
        return chat
    try:
        out = fn(s)
    except Exception as e:
        traceback.print_exc()
        out = f"⚠️ Could not generate this: {e}"
    return chat + [{"role": "user", "content": label}, {"role": "assistant", "content": out}]


with gr.Blocks(title="EduVideoQA") as demo:
    gr.Markdown("# 🎓 EduVideoQA\n### Chat with Your Lecture — a RAG-based personalized lecture assistant")
    sid = gr.State(None)
    with gr.Row():
        with gr.Column(scale=2):
            video = gr.Video(label="Lecture video (upload once)", sources=["upload"])
            process_btn = gr.Button("Process Lecture", variant="primary")
            status = gr.Textbox(label="Status", interactive=False, lines=3)
            use_visual = gr.Checkbox(label="Also use video frames (experimental, slower)", value=False)
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(type="messages", height=460, label="Lecture chat")
            with gr.Row():
                q = gr.Textbox(placeholder="Ask a question about the lecture...", show_label=False, scale=6)
                send = gr.Button("Send", variant="primary", scale=1)
            gr.Examples(EXAMPLES, inputs=q, label="Example questions")
            with gr.Row():
                sum_btn = gr.Button("Generate Summary")
                notes_btn = gr.Button("Revision Notes")
                mcq_btn = gr.Button("Generate MCQs")
                n_mcq = gr.Slider(5, 10, value=5, step=1, label="# MCQs")

    process_btn.click(process, [video], [status, sid, chatbot])
    send.click(respond, [q, chatbot, sid, use_visual], [q, chatbot])
    q.submit(respond, [q, chatbot, sid, use_visual], [q, chatbot])
    sum_btn.click(lambda c, i: run_tool("Generate summary", edu_tools.summary, c, i), [chatbot, sid], chatbot)
    notes_btn.click(lambda c, i: run_tool("Revision notes", edu_tools.notes, c, i), [chatbot, sid], chatbot)
    mcq_btn.click(lambda c, i, n: run_tool(f"Generate {int(n)} MCQs", lambda s: edu_tools.mcqs(s, int(n)), c, i),
                  [chatbot, sid, n_mcq], chatbot)

if __name__ == "__main__":
    demo.queue().launch(share=os.environ.get("SHARE") == "1")
