import { fireEvent, render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import AnswerView from "../components/AnswerView.jsx";
import { parseAnswer } from "../lib/answer.js";

describe("answer rendering", () => {
  it("parses lists, headings, bold and citations", () => {
    const blocks = parseAnswer("### Top issues\n- **Servers** drop [#11][#12]\n- Crashes [#13]\n\nDone.");
    expect(blocks.map((b) => b.type)).toEqual(["heading", "list", "paragraph"]);
    expect(blocks[1].items[0]).toEqual([
      { type: "bold", text: "Servers" },
      { type: "text", text: " drop " },
      { type: "cite", id: 11 },
      { type: "cite", id: 12 },
    ]);
  });

  it("parses single-asterisk italics without breaking bold", () => {
    const blocks = parseAnswer("Sentiment in *Cyberpunk 2077* is **stable**.");
    expect(blocks[0].parts.map((p) => p.type)).toEqual(["text", "italic", "text", "bold", "text"]);
  });

  it("numbers citations by first use and opens the review on click", () => {
    const onCite = vi.fn();
    const { getAllByRole } = render(
      <AnswerView text="A [#500]. B [#300][#500]." citations={{ kept: [500, 300], removed: [] }}
        onCite={onCite} />,
    );
    const chips = getAllByRole("button", { name: /^Source/ });
    expect(chips.map((c) => c.textContent)).toEqual(["1", "2", "1"]);
    fireEvent.click(chips[1]);
    expect(onCite).toHaveBeenCalledWith(300);
  });

  it("renders HTML in model output as inert text (injection echoed from a review)", () => {
    const evil = 'Players said <img src=x onerror="alert(1)"> and <script>alert(2)</script> [#7]';
    const { container } = render(<AnswerView text={evil} citations={null} onCite={() => {}} />);
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toContain("<script>alert(2)</script>");
  });

  it("explains removed citations and uncited sentences", () => {
    const { getByText } = render(
      <AnswerView text="Players hate it."
        citations={{ kept: [], removed: [9], uncited_sentences: ["Players hate it."] }}
        onCite={() => {}} />,
    );
    expect(getByText("1 invalid citation removed · 1 sentence without a citation")).toBeTruthy();
  });

  it("reports verifier results: counts, removed citations and unsupported sentences", () => {
    const citations = {
      kept: [1],
      removed: [],
      uncited_sentences: [],
      verification: {
        checked: 3,
        supported: 1,
        removed: [
          { review_id: 2, claim: "Players report disconnects." },
          { review_id: 3, claim: "Players love the stash." },
        ],
        unsupported_claims: ["Players love the stash."],
        unverified: 0,
        error: null,
      },
    };
    const { container } = render(
      <AnswerView text="Players report disconnects [#1]. Players love the stash." citations={citations}
        onCite={() => {}} />,
    );
    const text = container.textContent;
    expect(text).toContain("1 of 3 citations verified");
    expect(text).toContain("2 removed as unsupported");
    expect(text).toContain("#2: “Players report disconnects.”");
    expect(text).toContain("treat them as unverified");
  });

  it("says plainly when the citation check could not run", () => {
    const citations = {
      kept: [1],
      removed: [],
      verification: { checked: 1, supported: 0, removed: [], unsupported_claims: [],
        unverified: 1, error: "verifier unavailable (TimeoutError)" },
    };
    const { container } = render(<AnswerView text="A [#1]." citations={citations} onCite={() => {}} />);
    expect(container.textContent).toContain("Citations not verified");
    expect(container.textContent).toContain("could not run");
  });
});

