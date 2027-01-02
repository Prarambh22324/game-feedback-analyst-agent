// Reducer that folds the agent's SSE events into one assistant message. Kept pure so the
// event protocol can be unit-tested without a browser or a backend.

export function newAssistantMessage(question) {
  return {
    role: "assistant",
    question,
    status: "streaming", // streaming | done | error | stopped
    runId: null,
    model: null,
    tools: [], // {callId, step, tool, args, status: running|ok|error, latencyMs, error, summary}
    streamText: "", // tokens of the current step, shown while the answer is being written
    answer: null, // final, citation-checked answer
    citations: null,
    verifying: false, // the citation verifier is checking the answer
    usage: null,
    error: null,
  };
}

export function applyEvent(msg, ev) {
  switch (ev.type) {
    case "run_started":
      return { ...msg, runId: ev.run_id, model: ev.model };
    case "token":
      return { ...msg, streamText: msg.streamText + ev.text };
    case "tool_call_start":
      return {
        ...msg,
        streamText: "", // text before a tool call is the model thinking aloud, not the answer
        tools: [
          ...msg.tools,
          { callId: ev.call_id, step: ev.step, tool: ev.tool, args: ev.args, status: "running" },
        ],
      };
    case "tool_call_end":
      return {
        ...msg,
        tools: msg.tools.map((t) =>
          t.callId === ev.call_id
            ? {
                ...t,
                status: ev.error ? "error" : "ok",
                latencyMs: ev.latency_ms,
                error: ev.error,
                summary: ev.summary,
              }
            : t,
        ),
      };
    case "verify_start":
      return { ...msg, verifying: true };
    case "final":
      return {
        ...msg,
        verifying: false,
        answer: ev.answer,
        citations: ev.citations,
        usage: ev.usage,
        cached: ev.cached ?? null,
        streamText: "",
      };
    case "error":
      return { ...msg, status: "error", error: ev.message };
    case "done":
      return msg.status === "streaming" ? { ...msg, status: "done" } : msg;
    default:
      return msg; // unknown event types are ignored, so the backend can add new ones
  }
}
