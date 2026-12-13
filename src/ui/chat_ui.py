import html
import uuid

import gradio as gr

from src.services.chat_service import send_message

COLORS = {"idle": "#6b7280", "processing": "#2563eb", "success": "#16a34a",
          "waiting": "#d97706", "error": "#dc2626"}


def status_html(kind: str, text: str) -> str:
    color = COLORS.get(kind, COLORS["idle"])
    return (f'<div style="padding:6px 10px;border-left:4px solid {color};">'
            f"{html.escape(text)}</div>")


def build_app(graph) -> gr.Blocks:
    def respond(message, history, thread_id):
        message = (message or "").strip()
        history = history or []
        if not message:
            yield history, "", status_html("idle", "Type a message to start.")
            return

        # show the user's message immediately
        history = history + [{"role": "user", "content": message}]
        yield history, "", status_html("processing", "⏳ Processing...")

        reply = send_message(graph, thread_id, message)
        history = history + [{"role": "assistant", "content": reply.text}]
        if reply.status == "success":
            status = status_html("success", f"✅ Done in {reply.seconds:.1f}s")
        elif reply.status == "waiting":
            status = status_html("waiting", "⏸ Waiting for your input")
        else:
            status = status_html("error", "❌ Something went wrong. Please try again.")
        yield history, "", status

    def new_conversation():
        return [], "", str(uuid.uuid4()), status_html("idle", "New conversation started.")

    with gr.Blocks(title="Music Store Support") as demo:
        gr.Markdown(
            "# 🎵 Music Store Support\n"
            "Ask about our catalog any time. For invoices and purchases, "
            "I'll ask you to verify with your Customer ID, email, or phone number.")
        thread_id = gr.State(value=None)
        chatbot = gr.Chatbot(type="messages", height=450, label="Support chat", allow_tags=False)
        status = gr.HTML(status_html("idle", "Ready."))
        with gr.Row():
            msg = gr.Textbox(placeholder="Type your message...", scale=8,
                             show_label=False, container=False)
            send_btn = gr.Button("Send", variant="primary", scale=1)
        new_btn = gr.Button("New conversation")

        # every browser session gets its own thread id
        demo.load(lambda: str(uuid.uuid4()), None, thread_id)

        send_btn.click(respond, [msg, chatbot, thread_id], [chatbot, msg, status])
        msg.submit(respond, [msg, chatbot, thread_id], [chatbot, msg, status])
        new_btn.click(new_conversation, None, [chatbot, msg, thread_id, status])

    demo.queue(default_concurrency_limit=4)
    return demo