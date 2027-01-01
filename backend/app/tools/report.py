"""Tool 5: PDF patch-impact report.

The report is assembled from the other tools' structured outputs (patch comparison,
sentiment by patch), so every number in it comes from SQL, not from the LLM. The agent may
pass a short written summary; it is printed in its own clearly labelled section.

Safety: review text and the summary go through reportlab's Paragraph, which parses an XML-like
markup. Both are XML-escaped first, so a review cannot inject markup (links, fonts, images)
into the PDF. Glyphs the embedded font lacks (emoji, CJK) are replaced with '?'.

This is the one tool that writes: its own PDF file and one row in `reports`. It never
modifies review data.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field
from sqlalchemy import text

from app.tools.base import ReviewOut, ToolContext, ToolResult, resolve_game, truncate
from app.tools.patch_compare import CompareInput, CompareResult, compare_patches
from app.tools.sentiment import SentimentInput, SentimentResult, analyze_sentiment

FONT, FONT_BOLD = "Vera", "VeraBd"


class ReportInput(BaseModel):
    game: str = Field(..., description="Game slug or name.")
    patch_after: str = Field("latest", description="Newer patch (version, name or 'latest').")
    patch_before: str | None = Field(None, description="Older patch; default: the one before.")
    summary: str | None = Field(
        None,
        max_length=4000,
        description="Optional. Only from tool results already seen; cite reviews as [#id].",
    )


class ReportResult(ToolResult):
    report_id: str
    game: str
    patch_before: str
    patch_after: str
    download_url: str
    pages: int


# ---------------------------------------------------------------- fonts and text safety


@lru_cache
def _fonts() -> frozenset[int]:
    """Register the bundled Vera fonts once; return the code points the font can draw."""
    import reportlab
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    d = Path(reportlab.__file__).parent / "fonts"
    regular = TTFont(FONT, str(d / "Vera.ttf"))
    pdfmetrics.registerFont(regular)
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(d / "VeraBd.ttf")))
    return frozenset(regular.face.charToGlyph)


def safe(s: str) -> str:
    """Plain text -> Paragraph-safe markup: drop undrawable glyphs, then XML-escape."""
    drawable = _fonts()
    s = "".join(c if (ord(c) in drawable or c in "\n\t") else "?" for c in s)
    return escape(s).replace("\n", "<br/>")


# ---------------------------------------------------------------- PDF layout


def _pct(v: float) -> str:
    return f"{v:.1f}%"


def _p(v: float | None) -> str:
    if v is None:
        return "n/a"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _sig(v: bool | None) -> str:
    return {True: "yes", False: "no", None: "not testable"}[v]


def build_pdf(
    path: Path,
    game_name: str,
    cmp: CompareResult,
    by_patch: SentimentResult,
    summary: str | None,
    generated: datetime,
) -> int:
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    _fonts()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=FONT, fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.grey)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName=FONT_BOLD, fontSize=16, leading=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName=FONT_BOLD, fontSize=12)
    quote = ParagraphStyle("q", parent=body, leftIndent=8, textColor=colors.HexColor("#333333"))

    def table(rows, widths, header=True):
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        style = [
            ("FONT", (0, 0), (-1, -1), FONT, 8),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ]
        if header:
            style += [
                ("FONT", (0, 0), (-1, 0), FONT_BOLD, 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
            ]
        t.setStyle(TableStyle(style))
        return t

    b, a = cmp.before, cmp.after
    story = [
        Paragraph(safe(f"{game_name}: patch impact report"), h1),
        Paragraph(safe(f"{b.patch} ({b.released})  ->  {a.patch} ({a.released})"), body),
        Paragraph(
            safe(
                f"Generated {generated:%Y-%m-%d %H:%M} UTC from English Steam reviews. "
                f"{b.reviews} reviews before, {a.reviews} after."
            ),
            small,
        ),
        Spacer(1, 6 * mm),
        Paragraph("Headline metrics", h2),
    ]
    rows = [["Metric", "Before", "After", "Change", "p-value", "Significant"]]
    for m in cmp.metrics:
        fmt = _pct if m.metric.startswith("pct") else (lambda v: f"{v:+.3f}")
        change = f"{m.change:+.1f} pp" if m.metric.startswith("pct") else f"{m.change:+.3f}"
        rows.append(
            [
                m.metric.replace("_", " "),
                fmt(m.before),
                fmt(m.after),
                change,
                _p(m.p_value),
                _sig(m.significant),
            ]
        )
    story += [
        table(rows, [38 * mm, 32 * mm, 32 * mm, 24 * mm, 20 * mm, 24 * mm]),
        Spacer(1, 5 * mm),
    ]

    # Sentiment by patch: bar chart (after/before highlighted) + table
    groups = by_patch.groups
    if groups:
        d = Drawing(170 * mm, 62 * mm)
        ch = VerticalBarChart()
        ch.x, ch.y, ch.width, ch.height = 12 * mm, 14 * mm, 150 * mm, 42 * mm
        ch.data = [[g.avg_sentiment for g in groups]]
        ch.valueAxis.valueMin, ch.valueAxis.valueMax = -1, 1
        ch.valueAxis.labels.fontName = FONT
        ch.valueAxis.labels.fontSize = 7
        ch.categoryAxis.categoryNames = [_short(g.group) for g in groups]
        ch.categoryAxis.labelAxisMode = "low"  # labels under the chart, clear of negative bars
        ch.categoryAxis.labels.fontName = FONT
        ch.categoryAxis.labels.fontSize = 6
        ch.categoryAxis.labels.angle = 30
        ch.categoryAxis.labels.boxAnchor = "ne"
        ch.bars[0].fillColor = colors.HexColor("#9bb7d4")
        for i, g in enumerate(groups):
            if g.group in (a.patch, b.patch):
                ch.bars[(0, i)].fillColor = colors.HexColor(
                    "#1f4e79" if g.group == a.patch else "#5b8db8"
                )
        d.add(ch)
        d.add(
            String(
                12 * mm, 58 * mm, "Average sentiment by patch (-1 to 1)", fontName=FONT, fontSize=8
            )
        )
        story += [Paragraph("Sentiment across all patches", h2), d]
        rows = [["Patch", "Reviews", "% recommended", "Avg sentiment", "% negative"]]
        rows += [
            [
                g.group[:40],
                str(g.reviews),
                _pct(g.pct_recommended),
                f"{g.avg_sentiment:+.3f}",
                _pct(g.pct_negative),
            ]
            for g in groups
        ]
        story += [table(rows, [62 * mm, 22 * mm, 30 * mm, 28 * mm, 24 * mm]), Spacer(1, 5 * mm)]

    def shift_rows(shifts):
        rows = [["Complaint topic", "Before", "After", "Change", "p (BH)", "Signif.", "% rec."]]
        for s in shifts:
            rows.append(
                [
                    Paragraph(safe(s.label), body),
                    _pct(s.before_rate_pct),
                    _pct(s.after_rate_pct),
                    f"{s.change_pp:+.2f} pp",
                    _p(s.p_value),
                    _sig(s.significant),
                    _pct(s.pct_recommended),
                ]
            )
        return rows

    widths = [56 * mm, 18 * mm, 18 * mm, 22 * mm, 17 * mm, 21 * mm, 16 * mm]
    explain = Paragraph(
        "Before/After: share of all reviews in each patch that fall in the topic. % rec.: share "
        "of the topic's reviews that still recommend the game; a high value means negative "
        "wording rather than a real complaint.",
        small,
    )
    if cmp.rising_complaints and not any(x.significant for x in cmp.rising_complaints):
        explain = Paragraph(
            explain.text + " None of the increases below is statistically significant after "
            "correction; treat them as noise unless they persist.",
            small,
        )
    if cmp.rising_complaints:
        story += [
            KeepTogether(
                [
                    Paragraph("Complaint topics that grew", h2),
                    explain,
                    table(shift_rows(cmp.rising_complaints), widths),
                ]
            ),
            Spacer(1, 4 * mm),
        ]
    if cmp.falling_complaints:
        story += [
            KeepTogether(
                [
                    Paragraph("Complaint topics that shrank", h2),
                    table(shift_rows(cmp.falling_complaints), widths),
                ]
            ),
            Spacer(1, 4 * mm),
        ]

    if cmp.reviews:
        story.append(Paragraph("Evidence from the newer patch", h2))
        by_id = {r.review_id: r for r in cmp.reviews}
        topic = ParagraphStyle("t", parent=body, fontName=FONT_BOLD, spaceBefore=4)
        for s in cmp.rising_complaints:
            quoted = [by_id[i] for i in s.example_ids if i in by_id]
            if not quoted:
                continue
            story.append(Paragraph(safe(f"Topic: {s.label}"), topic))
            for r in quoted:
                story.append(
                    KeepTogether(
                        [
                            Paragraph(safe(_review_head(r)), small),
                            Paragraph(safe(truncate(r.text, 400)), quote),
                            Spacer(1, 2 * mm),
                        ]
                    )
                )

    if summary:
        story += [
            Paragraph("Agent summary", h2),
            Paragraph(
                "Written by the LLM agent from the data above. Review IDs in "
                "[#id] refer to the reviews in this report and in the app.",
                small,
            ),
            Paragraph(safe(summary), body),
        ]

    story += [
        Spacer(1, 6 * mm),
        Paragraph("Method and limits", h2),
        Paragraph(
            safe(
                "Reviews are assigned to the latest patch released on or before their "
                "last-edit date, using hand-maintained release dates. Sentiment is a model "
                "estimate from a local RoBERTa classifier (score = P(positive) - P(negative)), "
                "not a human label. Complaint topics are k-means clusters over review "
                "embeddings of negative or not-recommended reviews; "
                "a review belongs to one topic only. p-values come from two-proportion z-tests; "
                "topic p-values are Benjamini-Hochberg adjusted. Steam reviews are self-selected "
                "and not a random sample of players."
            ),
            small,
        ),
    ]

    pages = {"n": 0}

    def on_page(canvas, doc):
        pages["n"] = doc.page
        canvas.setFont(FONT, 7)
        canvas.setFillColor(colors.grey)
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"page {doc.page}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    SimpleDocTemplate(
        str(tmp),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"{game_name} patch impact report",
    ).build(story, onFirstPage=on_page, onLaterPages=on_page)
    tmp.replace(path)
    return pages["n"]


def _short(version: str) -> str:
    """'Burning Springs (S23)' -> 'Burning Springs'; keeps chart labels short."""
    return version.split(" (")[0][:16]


def _review_head(r: ReviewOut) -> str:
    rec = "recommended" if r.recommended else "not recommended"
    hours = f", {r.playtime_h:g} h played" if r.playtime_h is not None else ""
    return f"[#{r.review_id}]  {r.date.isoformat()}, {rec}{hours}"


# ---------------------------------------------------------------- the tool


async def generate_report(
    ctx: ToolContext, args: ReportInput, run_id: uuid.UUID | None = None
) -> ReportResult:
    cmp = await compare_patches(
        ctx,
        CompareInput(game=args.game, patch_after=args.patch_after, patch_before=args.patch_before),
    )
    by_patch = await analyze_sentiment(
        ctx, SentimentInput(game=args.game, group_by="patch", examples=0)
    )
    async with ctx.session() as session:
        game = await resolve_game(session, args.game)

    report_id = uuid.uuid4()
    out_dir = ctx.reports_dir or ctx.settings.reports_dir
    path = out_dir / f"{report_id}.pdf"
    now = datetime.now(UTC)
    pages = await asyncio.to_thread(build_pdf, path, game.name, cmp, by_patch, args.summary, now)

    async with ctx.session() as session, session.begin():
        ids = (
            await session.execute(
                text("SELECT version, id FROM patches WHERE game_id = :g AND version IN (:b, :a)"),
                {"g": game.id, "b": cmp.before.patch, "a": cmp.after.patch},
            )
        ).all()
        pid = dict(ids)
        await session.execute(
            text("""
              INSERT INTO reports (id, run_id, game_id, patch_from, patch_to, file_path, created_at)
              VALUES (:id, :run, :g, :pf, :pt, :path, :t)
            """),
            {
                "id": report_id,
                "run": run_id,
                "g": game.id,
                "pf": pid.get(cmp.before.patch),
                "pt": pid.get(cmp.after.patch),
                "path": str(path),
                "t": now,
            },
        )

    return ReportResult(
        report_id=str(report_id),
        game=game.slug,
        patch_before=cmp.before.patch,
        patch_after=cmp.after.patch,
        download_url=f"/api/reports/{report_id}/download",
        pages=pages,
        reviews=cmp.reviews,
        notes=["The PDF quotes the reviews listed here; cite them as [#id] if you mention them."],
    )
