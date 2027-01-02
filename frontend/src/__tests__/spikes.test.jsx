import { fireEvent, render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import SpikeAlerts from "../components/SpikeAlerts.jsx";

const game = { slug: "g1", name: "Game One", patches: [{ version: "1.0" }, { version: "1.1" }] };
const thresholds = { min_sample: 30, min_count: 10, min_ratio: 2, min_pp: 1, alpha: 0.05 };
const alert = (id, level, extra = {}) => ({
  cluster_id: id,
  label: `topic ${id}`,
  level,
  before_count: 5,
  after_count: 21,
  before_rate_pct: 12.5,
  after_rate_pct: 52.5,
  change_pp: 40,
  rate_ratio: 3.91,
  p_value: 0.001,
  missing: [],
  pct_recommended: 0,
  example_ids: [1001, 1002],
  ...extra,
});
const report = (extra) => ({
  game: "g1",
  patch: "1.1",
  released: "2025-03-01",
  previous_patch: "1.0",
  status: "ok",
  reviews_before: 40,
  reviews_after: 40,
  counted_until: null,
  topics_checked: 2,
  spikes: 1,
  alerts: [alert(1, "spike"), alert(2, "watch", { missing: ["count: 6 of 10 topic reviews"] })],
  reception: { before_pct_recommended: 75, after_pct_recommended: 37.5, change_pp: -37.5, p_value: 0.001, alert: true },
  thresholds,
  notes: [],
  ...extra,
});
const history = [
  { patch: "1.1", status: "ok", reviews: 40, spikes: 1, watches: 1, top_spike: "topic 1", reception_alert: true },
  { patch: "1.0", status: "first_patch", reviews: 0, spikes: 0, watches: 0, top_spike: null, reception_alert: false },
];

function mockFetch(body) {
  return vi.spyOn(globalThis, "fetch").mockImplementation((url) =>
    Promise.resolve(new Response(JSON.stringify(url.includes("/history") ? history : body), { status: 200 })),
  );
}

afterEach(() => vi.restoreAllMocks());

describe("spike alerts", () => {
  it("labels spikes and watches in text, not colour alone, and opens examples", async () => {
    mockFetch(report());
    const onCite = vi.fn();
    const { findAllByRole, container, getByText } = render(<SpikeAlerts game={game} onCite={onCite} />);
    const rows = (await findAllByRole("listitem")).filter((li) => li.classList.contains("spike-row"));
    expect(rows.map((r) => r.querySelector(".status-badge").textContent)).toEqual(["▲Spike", "◔Watch"]);
    expect(rows[1].textContent).toContain("Not yet: count: 6 of 10");
    expect(container.querySelector(".reception-alert").textContent).toMatch(/^▼Alert % recommended fell from 75% to 37.5%/);
    expect(getByText(/can be a bug, or/)).toBeTruthy();
    fireEvent.click(rows[0].querySelector(".cite-chip"));
    expect(onCite).toHaveBeenCalledWith(1001);
    expect(container.querySelectorAll(".ff-table tbody tr")).toHaveLength(2);
  });

  it("says when it is still collecting data and has no alerts", async () => {
    mockFetch(
      report({ status: "collecting", reviews_after: 12, spikes: 0, alerts: [], reception: null, notes: ["Collecting data: ..."] }),
    );
    const { findByText, container } = render(<SpikeAlerts game={game} onCite={() => {}} />);
    await findByText(/12 of 30 reviews needed/);
    expect(container.querySelector("progress").getAttribute("value")).toBe("12");
    expect(container.textContent).toContain("No spikes or rising topics");
  });
});
