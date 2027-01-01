import { useEffect, useRef, useState } from "react";
import { streamChat } from "../api/sse.js";
import { applyEvent, newAssistantMessage } from "../lib/chatState.js";
import AnswerView from "./AnswerView.jsx";
import ToolTrace from "./ToolTrace.jsx";

const EXAMPLES = {
  fallout76: [
    "What are the biggest complaints in the latest patch?",
    "Did Burning Springs hurt the game? What got worse?",
    "What do players say about server disconnects?",
  ],
  nomanssky: [
    "Did the Forsaken update improve reception?",
    "What are players complaining about most?",
    "What do players say about multiplayer?",
  ],
  cyberpunk2077: [
    "How has sentiment changed across patches?",
    "What complaints grew after patch 2.5?",
    "What do players say about crashes?",
  ],
};

function AssistantMessage({ msg, onCite }) {
  const writing = msg.status === "streaming" && !msg.answer;
  return (
    <div className="msg assistant">
      <ToolTrace tools={msg.tools} />
      {msg.answer ? (
        <AnswerView text={msg.answer} citations={msg.citations} onCite={onCite} />
      ) : msg.streamText ? (
        <>
          <p className="streaming">{msg.streamText}</p>
          {msg.verifying && (
            <p className="thinking">Checking each citation against its review…</p>
          )}
        </>
      ) : writing ? (
        <p className="thinking">{msg.tools.length ? "Reading the results…" : "Thinking…"}</p>
      ) : null}
      {msg.status === "error" && <p className="msg-error">{msg.error}</p>}
      {msg.status === "stopped" && <p className="msg-note">Stopped.</p>}
      {msg.usage && (
        <p className="usage">
          {(msg.usage.latency_ms / 1000).toFixed(1)} s · {msg.usage.steps} steps ·{" "}
          {msg.usage.prompt_tokens + msg.usage.completion_tokens} tokens · {msg.model}
        </p>
      )}
    </div>
  );
}

export default function ChatPanel({ game, gameName, onCite }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const abortRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  const updateLast = (fn) =>
    setMessages((ms) => [...ms.slice(0, -1), fn(ms[ms.length - 1])]);

  async function ask(question) {
    const q = question.trim();
    if (q.length < 3 || busy) return;
    setInput("");
    setBusy(true);
    const controller = new AbortController();
    abortRef.current = controller;
    setMessages((ms) => [...ms, { role: "user", text: q }, newAssistantMessage(q)]);
    try {
      await streamChat({
        question: q,
        game,
        signal: controller.signal,
        onEvent: (ev) => updateLast((m) => applyEvent(m, ev)),
      });
      updateLast((m) => (m.status === "streaming" ? { ...m, status: "done" } : m));
    } catch (err) {
      if (err.name === "AbortError") updateLast((m) => ({ ...m, status: "stopped" }));
      else updateLast((m) => ({ ...m, status: "error", error: err.message }));
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  return (
    <section className="chat" aria-label="Chat with the analyst">
      <div className="messages" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty">
            <p>
              Ask about player feedback for <strong>{gameName || "these games"}</strong>. Every
              claim links to the reviews behind it.
            </p>
            <div className="examples">
              {(EXAMPLES[game] || []).map((q) => (
                <button key={q} type="button" className="example" onClick={() => ask(q)}>
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="msg user">
              {m.text}
            </div>
          ) : (
            <AssistantMessage key={i} msg={m} onCite={onCite} />
          ),
        )}
        <div ref={endRef} />
      </div>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              ask(input);
            }
          }}
          placeholder="Ask about complaints, patches, sentiment…"
          maxLength={1000}
          rows={2}
          aria-label="Your question"
        />
        {busy ? (
          <button type="button" className="secondary" onClick={() => abortRef.current?.abort()}>
            Stop
          </button>
        ) : (
          <button type="submit" disabled={input.trim().length < 3}>
            Ask
          </button>
        )}
      </form>
    </section>
  );
}
