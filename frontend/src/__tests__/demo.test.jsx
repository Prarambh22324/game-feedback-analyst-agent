import { render } from "@testing-library/react";
import { beforeAll, describe, expect, it } from "vitest";
import ChatPanel from "../components/ChatPanel.jsx";
import { applyEvent, newAssistantMessage } from "../lib/chatState.js";

const examples = [
  { id: "a", game: "g1", question: "What broke in the latest patch?", cached: true },
  { id: "b", game: "g1", question: "What do players say about servers?", cached: false },
];

describe("public demo", () => {
  beforeAll(() => {
    Element.prototype.scrollIntoView ??= () => {}; // not implemented by jsdom
  });

  it("shows the backend's examples, marks cached ones, and the live quota", () => {
    const demo = { demo_mode: true, live_questions_left: 3, live_per_hour: 5, budget_ok: true, examples };
    const { getAllByRole, container } = render(
      <ChatPanel game="g1" gameName="Game One" onCite={() => {}} examples={examples} demo={demo} />,
    );
    const buttons = getAllByRole("button").filter((b) => b.classList.contains("example"));
    expect(buttons.map((b) => b.textContent)).toEqual([
      "What broke in the latest patch? · instant",
      "What do players say about servers?",
    ]);
    expect(container.querySelector(".demo-note").textContent).toContain("3 of 5 live questions left");
  });

  it("says when the budget is used up, and shows nothing extra outside demo mode", () => {
    const spent = { demo_mode: true, live_questions_left: 5, live_per_hour: 5, budget_ok: false, examples };
    const a = render(<ChatPanel game="g1" onCite={() => {}} examples={examples} demo={spent} />);
    expect(a.container.querySelector(".demo-note").textContent).toContain("only cached answers");
    a.unmount();
    const b = render(<ChatPanel game="g1" onCite={() => {}} examples={examples} demo={{ demo_mode: false }} />);
    expect(b.container.querySelector(".demo-note")).toBeNull();
    expect(b.container.querySelector(".instant")).toBeNull();
  });

  it("keeps the cached marker from the final event", () => {
    const m = applyEvent(newAssistantMessage("q"), {
      type: "final",
      answer: "A.",
      citations: { kept: [] },
      usage: { steps: 1, prompt_tokens: 1, completion_tokens: 1, latency_ms: 5 },
      cached: { model: "qwen3:8b", created_at: "2027-01-02T10:00:00+00:00" },
    });
    expect(m.cached.model).toBe("qwen3:8b");
    const live = applyEvent(newAssistantMessage("q"), { type: "final", answer: "B.", citations: {}, usage: {} });
    expect(live.cached).toBeNull();
  });
});
