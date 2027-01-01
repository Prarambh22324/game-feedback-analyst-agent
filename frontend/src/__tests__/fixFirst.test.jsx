import { fireEvent, render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import FixFirstPanel from "../components/FixFirstPanel.jsx";

const game = { slug: "g1", name: "Game One", patches: [{ version: "1.0", reviews: 40 }, { version: "1.1", reviews: 40 }] };

const topic = (id, rank, parts, extra = {}) => ({
  cluster_id: id,
  rank,
  label: `label ${id}`,
  top_terms: [`term${id}`, "b", "c"],
  score: parts ? parts.reach + parts.severity + parts.trend : null,
  components: parts,
  reviews_in_slice: 20,
  share_of_all_reviews_pct: 5,
  thumbs_down_pct: 90,
  change_pp: 4,
  p_value: 0.01,
  significant: true,
  top3_probability: 0.9,
  excluded_reason: null,
  example_ids: [111, 222],
  ...extra,
});

const body = {
  game: "g1",
  patch: "1.1",
  previous_patch: "1.0",
  total_reviews: 400,
  total_complaints: 120,
  weights: { reach: 0.5, severity: 0.3, trend: 0.2 },
  low_sample: false,
  topics: [
    topic(1, 1, { reach: 50, severity: 27, trend: 20 }),
    topic(2, 2, { reach: 40, severity: 20, trend: 0 }, { significant: false, top3_probability: 0.4 }),
    topic(3, null, null, { reviews_in_slice: 3, top3_probability: null, excluded_reason: "only 3" }),
  ],
  notes: [],
};

afterEach(() => vi.restoreAllMocks());

describe("fix-first panel", () => {
  it("ranks topics with a breakdown, flags a close top 3 and opens examples", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(body), { status: 200 }),
    );
    const onCite = vi.fn();
    const { findAllByRole, getByText, getAllByText, container } = render(
      <FixFirstPanel game={game} onCite={onCite} />,
    );
    const items = (await findAllByRole("listitem")).filter((li) => li.classList.contains("ff-row"));
    expect(items).toHaveLength(2); // the unranked small topic is only in the table
    expect(items[0].textContent).toContain("term1 / b / c");
    expect(items[0].querySelectorAll(".ff-seg")).toHaveLength(3);
    expect(items[1].querySelectorAll(".ff-seg")).toHaveLength(2); // no trend segment
    expect(getByText(/top 3 is close/)).toBeTruthy();
    expect(getAllByText(/not significant/)).toHaveLength(1);
    fireEvent.mouseEnter(items[0]);
    expect(container.querySelector(".ff-tip").textContent).toContain("Severity: 27 of 30");
    fireEvent.click(items[0].querySelector(".cite-chip"));
    expect(onCite).toHaveBeenCalledWith(111);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/insights/fix-first?game=g1&patch=latest");
  });

  it("asks for another patch and shows errors", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify(body), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Unknown patch" }), { status: 404 }));
    const { findByText, container } = render(<FixFirstPanel game={game} onCite={() => {}} />);
    await findByText(/400 reviews/);
    fireEvent.change(container.querySelector("select"), { target: { value: "1.0" } });
    await findByText("Unknown patch");
    await waitFor(() => expect(fetchMock.mock.calls[1][0]).toContain("patch=1.0"));
  });
});
