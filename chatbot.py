import os
import time
import datetime
import gradio as gr
import anthropic

SYSTEM_PROMPT = """You are a helpful, friendly AI assistant.
Answer questions clearly and concisely.
If you don't know something, say so honestly."""

SEP = "─" * 44


def respond(user_message: str, history: list[dict], log: str, api_key: str):
    """Core function: sends message to Claude, streams reply, updates activity log."""
    if not user_message.strip():
        yield "", history, log
        return

    if not api_key.strip():
        yield "", history, "⚠️  Please enter your Anthropic API key above before chatting.\n" + log
        return

    client = anthropic.Anthropic(api_key=api_key.strip())

    start_time = time.time()
    ts = datetime.datetime.now().strftime("%H:%M:%S")

    # Build the full message list to send to Claude (history + new message)
    # Gradio 6 may return Message objects or dicts — handle both, skip empty content
    messages = []
    for t in history:
        role = t["role"] if isinstance(t, dict) else getattr(t, "role", "")
        content = t["content"] if isinstance(t, dict) else getattr(t, "content", "")
        if role and content and str(content).strip():
            messages.append({"role": role, "content": str(content)})
    messages.append({"role": "user", "content": user_message})

    new_entry = (
        f"{SEP}\n"
        f"⏰ {ts}  |  📤 REQUEST SENT\n"
        f"  Model      : claude-opus-4-7\n"
        f"  Context    : {len(messages)} message(s) in this call\n"
        f"  Your input : {user_message[:60]}{'...' if len(user_message) > 60 else ''}\n"
        f"  Streaming  : enabled\n"
    )
    log = new_entry + log

    # Append user message + empty assistant placeholder to chat history
    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": ""},
    ]
    yield "", history, log

    # ── Stream response from Claude ─────────────────────────────────────────
    response_text = ""
    final_message = None

    try:
        with client.messages.stream(
            model="claude-opus-4-7",
            max_tokens=4096,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=messages,
        ) as stream:
            streaming_note = "⏳ Streaming... (words arriving live)\n"
            yield "", history, streaming_note + log

            for text_chunk in stream.text_stream:
                response_text += text_chunk
                history[-1] = {"role": "assistant", "content": response_text}
                yield "", history, streaming_note + log

            final_message = stream.get_final_message()

    except anthropic.AuthenticationError:
        error_note = "❌ Invalid API key — please check and re-enter it above.\n"
        history[-1] = {"role": "assistant", "content": "⚠️ Authentication failed. Please check your API key."}
        yield "", history, error_note + log
        return
    except Exception as e:
        error_note = f"❌ Error: {e}\n"
        history[-1] = {"role": "assistant", "content": f"⚠️ Something went wrong: {e}"}
        yield "", history, error_note + log
        return

    # ── Log: show what came back ─────────────────────────────────────────────
    elapsed = time.time() - start_time
    usage = final_message.usage
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0

    done_entry = (
        f"✅ RESPONSE COMPLETE  ({elapsed:.2f}s)\n"
        f"  Input tokens   : {usage.input_tokens}  (what you + history sent)\n"
        f"  Output tokens  : {usage.output_tokens}  (what Claude replied)\n"
    )

    if cache_read:
        saved_usd = cache_read * 0.0000045
        done_entry += f"  Cache HIT  🎯  : {cache_read} tokens read from cache  (~${saved_usd:.5f} saved)\n"
    if cache_write:
        done_entry += f"  Cache WRITE    : {cache_write} tokens stored for next call\n"
    if not cache_read and not cache_write:
        done_entry += f"  Cache          : no activity this call\n"

    done_entry += f"  Stop reason    : {final_message.stop_reason}\n"

    log = done_entry + log
    yield "", history, log


def create_ui() -> gr.Blocks:
    initial_log = (
        "Waiting for your first message...\n\n"
        "This panel will show:\n"
        "  • Exactly what gets sent to Claude\n"
        "  • Live streaming status\n"
        "  • Token counts (input / output)\n"
        "  • Cache hits (money saved!)\n"
        "  • Response time\n"
        "  • Why Claude stopped\n"
        "\nNewest events appear at the top.\n"
    )

    with gr.Blocks(title="Claude Chatbot") as demo:
        gr.Markdown("# 🤖 Claude Chatbot  —  with Live Activity Log")

        # ── API Key input at the top ────────────────────────────────────────
        with gr.Row():
            api_key_input = gr.Textbox(
                value=os.environ.get("ANTHROPIC_API_KEY", ""),
                placeholder="Paste your Anthropic API key here  (sk-ant-...)",
                label="🔑 Anthropic API Key",
                type="password",
                scale=1,
            )

        with gr.Row(equal_height=False):
            # ── LEFT: Chat ─────────────────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 💬 Chat")
                chatbot = gr.Chatbot(
                    height=460,
                    show_label=False,
                    avatar_images=(None, "https://www.anthropic.com/favicon.ico"),
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Type your message and press Enter…",
                        show_label=False,
                        scale=9,
                        autofocus=True,
                        lines=1,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_chat_btn = gr.Button("🗑️  Clear Chat", variant="secondary", size="sm")

            # ── RIGHT: Activity Log ────────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 🔍 What's Happening Behind the Scenes")
                activity_log = gr.Textbox(
                    value=initial_log,
                    lines=25,
                    max_lines=25,
                    interactive=False,
                    show_label=False,
                    container=True,
                    autoscroll=False,
                )
                clear_log_btn = gr.Button("🗑️  Clear Log", variant="secondary", size="sm")

        # ── Wire events ────────────────────────────────────────────────────
        msg.submit(
            respond,
            inputs=[msg, chatbot, activity_log, api_key_input],
            outputs=[msg, chatbot, activity_log],
        )
        send_btn.click(
            respond,
            inputs=[msg, chatbot, activity_log, api_key_input],
            outputs=[msg, chatbot, activity_log],
        )
        clear_chat_btn.click(
            lambda: ([], ""),
            outputs=[chatbot, msg],
        )
        clear_log_btn.click(
            lambda: "Log cleared. Send a message to start logging again.\n",
            outputs=[activity_log],
        )

    return demo


if __name__ == "__main__":
    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(),
        share=False,
        show_error=True,
    )
