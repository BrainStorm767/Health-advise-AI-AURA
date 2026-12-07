import os
import sys
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# Run from the folder containing app.py and newfile.py so wiki_health_lm.pkl is found
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import newfile as ai_module

if not hasattr(ai_module, "get_response"):
    raise AttributeError("'newfile.py' does not have a 'get_response' function")

# Preload the model once at startup (downloads Wikipedia articles on first run)
if hasattr(ai_module, "load_model"):
    ai_module.load_model()

# Keep conversation memory for follow-up questions
chat_memory = ai_module.new_memory() if hasattr(ai_module, "new_memory") else None
bot_name = "AURA"
bot_subtitle = "Automated User-Health & Recovery Assistant"

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{{ bot_name }} — {{ bot_subtitle }}</title>
  <style>
    :root {
      --bg-color: #e2e8f0;
      --card-bg: #ffffff;
      --chat-bg: #f1f5f9;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: #eff6ff;
      --text-main: #1e293b;
      --text-muted: #64748b;
      --border: #e2e8f0;
      --ai-bubble: #ffffff;
      --user-bubble: #2563eb;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg-color);
      color: var(--text-main);
      height: 100dvh;
      display: flex;
      justify-content: center;
      align-items: center;
    }

    .chat-wrapper {
      width: 100%;
      max-width: 820px;
      height: 100dvh;
      background: var(--card-bg);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    @media (min-width: 640px) {
      .chat-wrapper {
        height: 92dvh;
        max-height: 860px;
        border-radius: 22px;
        border: 1px solid #cbd5e1;
        box-shadow: 0 20px 50px rgba(15, 23, 42, 0.1);
      }
    }

    .header {
      padding: 16px 22px;
      background: #ffffff;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .avatar-main {
      width: 42px;
      height: 42px;
      border-radius: 14px;
      background: var(--accent);
      color: #ffffff;
      font-weight: 700;
      font-size: 1.1rem;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .brand-text h1 {
      font-size: 1.08rem;
      font-weight: 700;
      letter-spacing: 0.02em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .project-badge {
      font-size: 0.7rem;
      font-weight: 600;
      background: var(--accent-soft);
      color: var(--accent);
      padding: 3px 8px;
      border-radius: 999px;
    }

    .brand-text p {
      font-size: 0.8rem;
      color: var(--text-muted);
      margin-top: 2px;
    }

    .clear-btn {
      background: #f8fafc;
      color: var(--text-muted);
      border: 1px solid var(--border);
      padding: 7px 14px;
      border-radius: 10px;
      font-size: 0.83rem;
      font-weight: 600;
      cursor: pointer;
      flex-shrink: 0;
    }

    .clear-btn:hover {
      background: #e2e8f0;
      color: var(--text-main);
    }

    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 22px 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      background: var(--chat-bg);
    }

    .msg-row {
      display: flex;
      align-items: flex-end;
      gap: 10px;
    }

    .msg-row.user {
      flex-direction: row-reverse;
    }

    .msg-avatar {
      width: 30px;
      height: 30px;
      border-radius: 10px;
      font-size: 0.75rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .msg-row.ai .msg-avatar {
      background: var(--accent);
      color: #ffffff;
    }

    .msg-row.user .msg-avatar {
      background: #cbd5e1;
      color: #1e293b;
    }

    .msg-content {
      max-width: 78%;
      display: flex;
      flex-direction: column;
    }

    .msg-row.user .msg-content {
      align-items: flex-end;
    }

    .bubble {
      padding: 12px 16px;
      border-radius: 18px;
      line-height: 1.52;
      font-size: 0.94rem;
      white-space: pre-wrap;
      word-wrap: break-word;
    }

    .msg-row.ai .bubble {
      background: var(--ai-bubble);
      color: var(--text-main);
      border: 1px solid var(--border);
      border-bottom-left-radius: 5px;
    }

    .msg-row.user .bubble {
      background: var(--user-bubble);
      color: #ffffff;
      border-bottom-right-radius: 5px;
    }

    .msg-row.error .bubble {
      background: #fef2f2;
      color: #b91c1c;
      border: 1px solid #fecaca;
      border-bottom-left-radius: 5px;
    }

    .msg-row.typing .bubble {
      color: var(--text-muted);
      font-style: italic;
    }

    .footer {
      background: #ffffff;
      border-top: 1px solid var(--border);
      padding: 12px 16px;
    }

    .input-bar {
      display: flex;
      gap: 10px;
      align-items: flex-end;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 16px;
      padding: 6px 6px 6px 14px;
    }

    .input-bar:focus-within {
      border-color: var(--accent);
      background: #ffffff;
    }

    .input-bar textarea {
      flex: 1;
      resize: none;
      border: none;
      background: transparent;
      color: var(--text-main);
      padding: 8px 0;
      font-family: inherit;
      font-size: 0.95rem;
      max-height: 110px;
      outline: none;
      line-height: 1.4;
    }

    .send-btn {
      background: var(--accent);
      color: #ffffff;
      border: none;
      border-radius: 12px;
      padding: 10px 18px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
    }

    .send-btn:hover { background: var(--accent-hover); }
    .send-btn:disabled { background: #cbd5e1; cursor: not-allowed; }
  </style>
</head>
<body>
  <div class="chat-wrapper">
    <div class="header">
      <div class="brand">
        <div class="avatar-main">A</div>
        <div class="brand-text">
          <h1>{{ bot_name }} <span class="project-badge">School AI Project</span></h1>
          <p>{{ bot_subtitle }}</p>
        </div>
      </div>
      <button class="clear-btn" id="clearBtn">New Chat</button>
    </div>

    <div class="messages" id="messages"></div>

    <div class="footer">
      <form class="input-bar" id="chatForm">
        <textarea id="userInput" rows="1" placeholder="Ask AURA a question..." required></textarea>
        <button class="send-btn" id="sendBtn" type="submit">Send</button>
      </form>
    </div>
  </div>

  <script>
    const BOT_NAME = {{ bot_name | tojson }};
    const BOT_SUBTITLE = {{ bot_subtitle | tojson }};
    const messagesEl = document.getElementById("messages");
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearBtn");

    function appendMessage(text, role) {
      const row = document.createElement("div");
      row.className = "msg-row " + role;

      const avatar = document.createElement("div");
      avatar.className = "msg-avatar";
      avatar.textContent = role === "user" ? "You" : "A";

      const content = document.createElement("div");
      content.className = "msg-content";

      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = text;

      content.appendChild(bubble);
      row.appendChild(avatar);
      row.appendChild(content);

      messagesEl.appendChild(row);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return row;
    }

    function showWelcome() {
      messagesEl.innerHTML = "";
      appendMessage(
        `Hi there! I'm ${BOT_NAME}, your ${BOT_SUBTITLE}. Ask me a first-aid or health question below.`,
        "ai"
      );
    }

    function appendTyping() {
      const row = document.createElement("div");
      row.className = "msg-row ai typing";

      const avatar = document.createElement("div");
      avatar.className = "msg-avatar";
      avatar.textContent = "A";

      const content = document.createElement("div");
      content.className = "msg-content";

      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = "AURA is typing...";

      content.appendChild(bubble);
      row.appendChild(avatar);
      row.appendChild(content);
      messagesEl.appendChild(row);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return row;
    }

    async function sendMessage() {
      const text = userInput.value.trim();
      if (!text) return;

      appendMessage(text, "user");
      userInput.value = "";
      userInput.style.height = "auto";
      userInput.disabled = true;
      sendBtn.disabled = true;

      const typingRow = appendTyping();

      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text })
        });
        const data = await res.json();
        typingRow.remove();

        if (!res.ok) {
          appendMessage("Error: " + (data.error || "Something went wrong."), "error");
        } else {
          appendMessage(data.reply, "ai");
        }
      } catch (err) {
        typingRow.remove();
        appendMessage("Connection error: " + err.message, "error");
      } finally {
        userInput.disabled = false;
        sendBtn.disabled = false;
        userInput.focus();
      }
    }

    userInput.addEventListener("input", () => {
      userInput.style.height = "auto";
      userInput.style.height = Math.min(userInput.scrollHeight, 110) + "px";
    });

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    userInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    clearBtn.addEventListener("click", async () => {
      await fetch("/clear", { method: "POST" });
      showWelcome();
    });

    showWelcome();
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML_PAGE, bot_name=bot_name, bot_subtitle=bot_subtitle)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message", "")).strip()

    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        if chat_memory is not None:
            result = ai_module.get_response(user_message, memory=chat_memory)
        else:
            result = ai_module.get_response(user_message)

        if isinstance(result, dict):
            reply = result.get("answer") or result.get("text") or "I couldn't generate a response."
        else:
            reply = str(result)

        return jsonify({"reply": reply})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/clear", methods=["POST"])
def clear():
    global chat_memory
    if hasattr(ai_module, "new_memory"):
        chat_memory = ai_module.new_memory()
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
