import { describe, expect, it } from "vitest";
import { applyEvent, newAssistantMessage } from "../lib/chatState.js";

const run = (events) => events.reduce(applyEvent, newAssistantMessage("q"));

describe("chat event reducer", () => {
  it("builds a message from a full run", () => {
    const m = run([
      { type: "run_started", run_id: "r1", model: "qwen3:8b" },
      { type: "token", step: 1, text: "Let me check. " },
      { type: "tool_call_start", step: 1, call_id: "c1", tool: "search_reviews", args: { query: "x" } },
      { type: "tool_call_end", step: 1, call_id: "c1", latency_ms: 80, error: null,
        summary: { review_ids: [1, 2] } },
      { type: "token", step: 2, text: "Players " },
      { type: "token", step: 2, text: "complain [#1]." },
      { type: "final", answer: "Players complain [#1].", citations: { kept: [1], removed: [] },
        usage: { steps: 2 } },
      { type: "done" },
    ]);
    expect(m.status).toBe("done");
    expect(m.runId).toBe("r1");
    expect(m.tools).toEqual([
      { callId: "c1", step: 1, tool: "search_reviews", args: { query: "x" }, status: "ok",
        latencyMs: 80, error: null, summary: { review_ids: [1, 2] } },
    ]);
    expect(m.answer).toBe("Players complain [#1].");
    expect(m.streamText).toBe("");
  });

  it("drops text streamed before a tool call and keeps errors", () => {
    let m = run([
      { type: "token", text: "thinking aloud" },
      { type: "tool_call_start", call_id: "c1", tool: "t", args: {} },
    ]);
    expect(m.streamText).toBe("");
    m = applyEvent(m, { type: "tool_call_end", call_id: "c1", error: "bad args" });
    expect(m.tools[0].status).toBe("error");
    m = applyEvent(applyEvent(m, { type: "error", message: "model down" }), { type: "done" });
    expect(m.status).toBe("error");
    expect(m.error).toBe("model down");
  });

  it("ignores unknown event types", () => {
    const m = newAssistantMessage("q");
    expect(applyEvent(m, { type: "citation_check", id: 1 })).toBe(m);
  });

  it("shows the verifier running, then clears it with the final answer", () => {
    let m = applyEvent(newAssistantMessage("q"), { type: "verify_start", citations: 3 });
    expect(m.verifying).toBe(true);
    m = applyEvent(m, {
      type: "final",
      answer: "A [#1].",
      citations: { kept: [1], removed: [], verification: { checked: 2, supported: 1 } },
      usage: {},
    });
    expect(m.verifying).toBe(false);
    expect(m.citations.verification.supported).toBe(1);
  });
});
