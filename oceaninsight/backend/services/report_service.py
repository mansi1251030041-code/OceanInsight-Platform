"""PDF research report generation (ReportLab).

The layout follows a marine-research report: navy section bands, metadata
strip, detection summary with representative crops, unknown observations
with historical similarity, comparison with the previous sample, trend chart,
model transparency and scientific limitations.  Every number is read from the
database; nothing is fabricated.
"""
from __future__ import annotations

import datetime as dt
import json

from PIL import Image as PILImage
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from backend import state
from backend.config import get_settings
from backend.models import Report, Sample, UnknownObservation
from backend.services import storage
from backend.services.ids import new_report_id
from backend.services.seed import class_order, color_for
from backend.services.serializers import comparison, organism_table, sample_detail

NAVY = colors.HexColor("#0b2a5b")
BLUE = colors.HexColor("#1f5fbf")
LIGHT = colors.HexColor("#eef3fb")
LINE = colors.HexColor("#c9d6ea")
INK = colors.HexColor("#1b2233")
MUTED = colors.HexColor("#5b6982")
AMBER_BG = colors.HexColor("#fff4d6"); AMBER = colors.HexColor("#8a5a00")
GREEN_BG = colors.HexColor("#e6f7ec"); GREEN = colors.HexColor("#1d6b3a")
RED_BG = colors.HexColor("#fdecec"); RED = colors.HexColor("#9b1c1c")

PAGE_W, PAGE_H = A4
MARGIN = 14 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def _styles():
    ss = getSampleStyleSheet()
    return {
        "body": ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12, textColor=INK),
        "small": ParagraphStyle("small", parent=ss["BodyText"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=MUTED),
        "label": ParagraphStyle("label", fontName="Helvetica", fontSize=7, leading=9, textColor=BLUE),
        "value": ParagraphStyle("value", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=INK),
        "h_white": ParagraphStyle("hw", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=colors.white),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=NAVY),
        "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=9.5, leading=12, textColor=BLUE),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK),
        "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=INK),
        "center": ParagraphStyle("center", fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK, alignment=TA_CENTER),
        "banner": ParagraphStyle("banner", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=AMBER, alignment=TA_LEFT),
    }


def _section(title: str, st) -> Table:
    t = Table([[Paragraph(title, st["h_white"])]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 6),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def _grid(rows, col_widths, header=True, zebra=True, align_center_cols=()):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafd")))
    for c in align_center_cols:
        style.append(("ALIGN", (c, 0), (c, -1), "CENTER"))
    t.setStyle(TableStyle(style))
    return t


def _img(path_rel: str | None, max_w: float, max_h: float):
    if not path_rel:
        return Paragraph("—", _styles()["center"])
    p = storage.to_absolute(path_rel)
    if not p.exists():
        return Paragraph("(image missing)", _styles()["small"])
    try:
        with PILImage.open(p) as im:
            w, h = im.size
    except Exception:  # noqa: BLE001
        return Paragraph("(unreadable)", _styles()["small"])
    scale = min(max_w / w, max_h / h, 1.0) if w and h else 1.0
    return Image(str(p), width=w * scale, height=h * scale)


#: (manifest key, printed name, kind) for the metrics table of section 9
METRIC_ROWS = [
    ("accuracy", "Accuracy", "pct"), ("balanced_accuracy", "Balanced accuracy (mean recall per class)", "pct"),
    ("macro_precision", "Precision, macro average", "pct"), ("macro_recall", "Recall, macro average", "pct"),
    ("macro_f1", "F1, macro average", "pct"), ("weighted_f1", "F1, weighted by class size", "pct"),
    ("precision", "Precision", "pct"), ("recall", "Recall", "pct"), ("f1", "F1", "pct"),
    ("mAP50", "mAP@50", "pct"), ("mAP50_95", "mAP@50:95", "pct"),
    ("inference_ms_per_image", "Inference time per image", "ms"), ("test_images", "Test images", "int"),
]


def _model_label(model: dict) -> str:
    """Human-readable model description for the metadata strip.

    Without a trained model the internal name is a slug like
    ``demo:classical-cv+morphology-heuristic``; the exact same information is
    said in words so it does not wrap mid-token in a narrow table cell.
    """
    if model.get("mode") == "ACTIVE":
        kind = "trained classifier" if model.get("classification_source") == "cnn_classifier" else "trained model"
        return f"{model.get('name')} v{model.get('version')} ({kind})"
    source = model.get("classification_source") or ""
    if source == "unknown_only":
        return "Classical detection, no labelling"
    return "Classical detection + morphology heuristic"


def _pie(table_rows: list[dict]) -> Drawing:
    """Composition pie with a colour key. Returns None-equivalent empty drawing
    for a single category, where a pie is a filled circle that says nothing."""
    d = Drawing(150, 130)
    pie = Pie()
    pie.x, pie.y, pie.width, pie.height = 5, 15, 100, 100
    pie.data = [r["count"] for r in table_rows] or [1]
    pie.labels = None
    pie.slices.strokeWidth = 0.5
    pie.slices.strokeColor = colors.white
    for i, r in enumerate(table_rows):
        pie.slices[i].fillColor = colors.HexColor(r["color"])
    d.add(pie)
    # colour key, so the slices are readable without cross-referencing the table
    y = 108
    for r in table_rows[:6]:
        d.add(Rect(112, y, 6, 6, fillColor=colors.HexColor(r["color"]), strokeColor=None))
        d.add(String(122, y, f'{r["organism"]} {r["percentage"]}%', fontName="Helvetica", fontSize=6,
                     fillColor=colors.HexColor("#333333")))
        y -= 11
    return d


def _pie_is_useful(table_rows: list[dict]) -> bool:
    return len([r for r in table_rows if r["count"]]) >= 2


def _trend(samples: list[Sample]) -> Drawing:
    d = Drawing(CONTENT_W, 150)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 40, 30, CONTENT_W - 60, 100
    totals: dict[str, int] = {}
    for s in samples:
        for det in s.detections:
            totals[det.label] = totals.get(det.label, 0) + 1
    order = class_order()
    # the six most frequent labels of these samples, drawn in the platform's class order
    classes = sorted(sorted(totals, key=lambda c: -totals[c])[:6], key=lambda c: (order.index(c) if c in order else 999, c))
    if not classes:
        classes = ["Unknown"]
    data = []
    for c in classes:
        pts = []
        for i, s in enumerate(samples):
            pts.append((i, sum(1 for det in s.detections if det.label == c)))
        data.append(pts)
    lp.data = data
    for i, c in enumerate(classes):
        lp.lines[i].strokeColor = colors.HexColor(color_for(c))
        lp.lines[i].strokeWidth = 1.2
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = 0, max(1, len(samples) - 1)
    lp.xValueAxis.valueSteps = list(range(len(samples)))
    lp.xValueAxis.labelTextFormat = lambda v: samples[int(v)].created_at.strftime("%d %b") if 0 <= int(v) < len(samples) else ""
    lp.xValueAxis.labels.fontSize = 6.5
    lp.yValueAxis.labels.fontSize = 6.5
    lp.yValueAxis.valueMin = 0
    d.add(lp)
    leg = Legend()
    leg.x, leg.y = 40, 145
    leg.fontSize = 6.5
    leg.alignment = "right"
    leg.columnMaximum = 1
    leg.colorNamePairs = [(colors.HexColor(color_for(c)), c) for c in classes]
    d.add(leg)
    d.add(String(0, 140, "Count", fontSize=6.5, fillColor=MUTED))
    return d


def _footer_factory(report_id: str, generated: str):
    def _draw(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE); canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 12 * mm, PAGE_W - MARGIN, 12 * mm)
        canvas.setFont("Helvetica", 7); canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 8 * mm, f"OceanInsight · AI-Powered Marine Microorganism Analysis Platform · {report_id} · generated {generated}")
        canvas.drawRightString(PAGE_W - MARGIN, 8 * mm, f"Page {doc.page}")
        canvas.setFont("Helvetica-Oblique", 6.5)
        canvas.drawString(MARGIN, 5 * mm, "Automatically generated. Expert verification is required for any scientific or operational decision.")
        canvas.restoreState()
    return _draw


def build_report(db: Session, sample: Sample) -> Report:
    s = get_settings()
    st = _styles()
    detail = sample_detail(db, sample)
    now = dt.datetime.now(dt.timezone.utc)
    report_id = new_report_id(now)
    out_path = s.report_path / f"{report_id}_{sample.sample_id}.pdf"
    demo = detail["model"]["mode"] != "ACTIVE"
    generated = now.strftime("%d %b %Y %H:%M UTC")

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=12 * mm, bottomMargin=16 * mm, title=f"OceanInsight report {report_id}",
                            author="OceanInsight", subject=f"Sample {sample.sample_id}")
    story = []

    # ---- header ---------------------------------------------------------
    head_left = [Paragraph("OCEANINSIGHT — AI MARINE MICROORGANISM ANALYSIS REPORT", st["title"]),
                 Paragraph("Intelligent microscopy · Detection · Identification · Counting · Unknown-organism tracking", st["subtitle"])]
    head_right = Table([[Paragraph("Report ID", st["label"])], [Paragraph(report_id, st["value"])],
                        [Paragraph("Sample ID", st["label"])], [Paragraph(sample.sample_id, st["value"])]],
                       colWidths=[42 * mm])
    head_right.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, BLUE), ("LEFTPADDING", (0, 0), (-1, -1), 6),
                                    ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    header = Table([[head_left, head_right]], colWidths=[CONTENT_W - 46 * mm, 46 * mm])
    header.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, 0), 0)]))
    story += [header, Spacer(1, 4)]

    # ---- engine statement --------------------------------------------------
    # A plain statement of how the sample was analysed. It is information, not
    # an alarm, so it is set as a neutral note; the wording itself is unchanged.
    if demo:
        text = ("<b>Analysis engine:</b> classical detection + morphology heuristic (no trained marine model registered). "
                "Morphology-heuristic labels are provisional engineering outputs and are not validated taxonomic predictions.")
        bg, edge, fg = LIGHT, LINE, INK
    elif detail["model"].get("classification_source") == "cnn_classifier":
        text = (f"<b>Analysis engine:</b> classical detection + trained classifier {detail['model']['name']} "
                f"v{detail['model']['version']} (dataset {detail['model']['dataset_version'] or 'n/a'}). "
                "The classifier chooses among the classes it was trained on; an organism of any other kind is "
                "forced into one of them unless its confidence is below the threshold.")
        bg, edge, fg = GREEN_BG, GREEN, GREEN
    else:
        text = (f"<b>Analysis engine:</b> trained model {detail['model']['name']} v{detail['model']['version']} "
                f"(dataset {detail['model']['dataset_version'] or 'n/a'}).")
        bg, edge, fg = GREEN_BG, GREEN, GREEN
    banner = Table([[Paragraph(text, ParagraphStyle("b", parent=st["banner"], fontName="Helvetica", textColor=fg))]], colWidths=[CONTENT_W])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, edge),
                                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 4),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story += [banner, Spacer(1, 6)]

    # ---- metadata strip ----------------------------------------------------
    created = sample.created_at
    collected = sample.collected_at or sample.created_at
    def kv(label, value):
        return [Paragraph(label, st["label"]), Paragraph(str(value if value not in (None, "") else "—"), st["value"])]
    meta = Table([
        [kv("Date", collected.strftime("%d %B %Y")), kv("Location", sample.location_name),
         kv("Image source", sample.image_source)],
        [kv("Time", collected.strftime("%H:%M")), kv("Sample type", sample.sample_type),
         kv("Analysed by", _model_label(detail["model"]))],
        [kv("Analysed at", created.strftime("%d %b %Y %H:%M")), kv("Coordinates",
             f"{sample.latitude:.4f}, {sample.longitude:.4f}" if sample.latitude is not None and sample.longitude is not None else None),
         kv("Analyst", detail.get("analyst"))],
    ], colWidths=[CONTENT_W / 3] * 3)
    meta.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LINEAFTER", (0, 0), (1, -1), 0.4, LINE),
                              ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [meta, Spacer(1, 8)]

    # ---- 1. detection summary ----------------------------------------------
    table = detail["organism_table"]
    story.append(_section("1. ORGANISM DETECTION SUMMARY", st))
    rep = {}
    for d in sorted(detail["detections"], key=lambda x: -x["confidence"]):
        rep.setdefault(d["label"], d)
    rows = [[Paragraph("Organism", st["cellb"]), Paragraph("Count", st["cellb"]), Paragraph("Percentage", st["cellb"]),
             Paragraph("Avg confidence", st["cellb"]), Paragraph("Source", st["cellb"]), Paragraph("Representative crop", st["cellb"])]]
    for r in table:
        d = rep.get(r["organism"], {})
        crop = next((det.crop_path for det in sample.detections if det.id == d.get("id")), None)
        rows.append([Paragraph(f"<font color='{r['color']}'>■</font> {r['organism']}", st["cell"]),
                     Paragraph(str(r["count"]), st["center"]), Paragraph(f"{r['percentage']:.1f}%", st["center"]),
                     Paragraph(f"{r['avg_confidence'] * 100:.1f}%", st["center"]),
                     Paragraph("heuristic" if demo else "model", st["center"]), _img(crop, 26 * mm, 18 * mm)])
    rows.append([Paragraph("Total", st["cellb"]), Paragraph(str(detail["counts"]["total"]), st["cellb"]),
                 Paragraph("100%", st["center"]),
                 Paragraph(f"{(detail['counts']['mean_confidence'] or 0) * 100:.1f}%", st["center"]), "", ""])
    left = _grid(rows, [40 * mm, 16 * mm, 22 * mm, 26 * mm, 18 * mm, 30 * mm], align_center_cols=(1, 2, 3, 4))
    summary_cards = Table([
        [Paragraph("Total organisms", st["label"]), Paragraph("Identified", st["label"]), Paragraph("Unknown", st["label"]), Paragraph("Flagged", st["label"])],
        [Paragraph(str(detail["counts"]["total"]), st["value"]), Paragraph(str(detail["counts"]["identified"]), st["value"]),
         Paragraph(str(detail["counts"]["unknown"]), st["value"]), Paragraph(str(detail["counts"]["flagged"]), st["value"])],
    ], colWidths=[CONTENT_W / 4] * 4)
    summary_cards.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.3, LINE),
                                       ("BACKGROUND", (0, 0), (-1, 0), LIGHT)]))
    story += [summary_cards, Spacer(1, 4), left, Spacer(1, 4)]
    if table and _pie_is_useful(table):
        pie_block = Table([[_pie(table), Paragraph(
            "Distribution of detections by label. Percentages are counts of detected objects, not biomass. " +
            ("Labels are provisional morphology-heuristic outputs." if demo else ""), st["small"])]], colWidths=[55 * mm, CONTENT_W - 55 * mm])
        pie_block.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(pie_block)
    elif table:
        story.append(Paragraph(
            f"All {detail['counts']['total']} detections fall into a single category "
            f"({table[0]['organism']}); no composition chart is shown.", st["small"]))
    story.append(Spacer(1, 8))

    # ---- 2. images ----------------------------------------------------------
    orig = next((i for i in sample.images if i.kind == "original"), None)
    ana = next((i for i in sample.images if i.kind == "analyzed"), None)
    half = CONTENT_W / 2 - 4
    img_tbl = Table([[Paragraph("Original image", st["label"]), Paragraph("Analysed image (overlay)", st["label"])],
                     [_img(orig.file_path if orig else None, half, 70 * mm), _img(ana.file_path if ana else None, half, 70 * mm)]],
                    colWidths=[CONTENT_W / 2] * 2)
    img_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    # the heading must never be orphaned from the images it introduces
    story.append(KeepTogether([_section("2. MICROSCOPE IMAGES", st), img_tbl]))
    story.append(Spacer(1, 8))

    # ---- 3. flagged / review -------------------------------------------------
    story.append(_section("3. FLAGGED / REQUIRES REVIEW", st))
    flagged = [d for d in detail["detections"] if d["requires_review"]]
    if flagged:
        reasons: dict[str, int] = {}
        for d in flagged:
            for r in d["review_reasons"]:
                reasons[r] = reasons.get(r, 0) + 1
        rows = [[Paragraph("Reason", st["cellb"]), Paragraph("Detections", st["cellb"])]]
        rows += [[Paragraph(r, st["cell"]), Paragraph(str(n), st["center"])] for r, n in sorted(reasons.items(), key=lambda x: -x[1])]
        story.append(_grid(rows, [CONTENT_W - 30 * mm, 30 * mm], align_center_cols=(1,)))
        story.append(Paragraph("No organism is labelled harmful. Flags indicate where expert review or laboratory "
                               "verification is needed before interpretation.", st["small"]))
    else:
        story.append(Paragraph("No detections require review.", st["body"]))
    story.append(Spacer(1, 8))

    # ---- 4. unknown observations ---------------------------------------------
    # ---- 3A. image quality, domain compatibility, knowledge boundary -------
    story.append(_section("3A. IMAGE QUALITY, DOMAIN COMPATIBILITY & KNOWLEDGE BOUNDARY", st))
    quality = detail.get("image_quality")
    if quality:
        qrows = [[Paragraph("Measure", st["cellb"]), Paragraph("Score", st["cellb"]), Paragraph("Raw", st["cellb"])]]
        raw = quality.get("raw", {})
        raw_map = {"sharpness": f"edge acutance {raw.get('edge_acutance', raw.get('laplacian_variance'))}",
                   "contrast": f"content range {raw.get('content_range', raw.get('rms_contrast'))}",
                   "illumination": f"mean {raw.get('mean_intensity')}, uniformity {raw.get('background_uniformity')}",
                   "noise": f"MAD {raw.get('noise_mad')}", "resolution": f"{raw.get('width')}×{raw.get('height')} px"}
        for k, v in quality["scores"].items():
            if v is None:      # a measure that does not apply to this image (ai/quality.py, ``not_rated``)
                why = (quality.get("not_rated") or {}).get(k, "not rated")
                qrows.append([Paragraph(k.capitalize(), st["cell"]), Paragraph("n/a", st["center"]),
                              Paragraph(f"{raw_map.get(k, '')}; {why}", st["cell"])])
                continue
            qrows.append([Paragraph(k.capitalize(), st["cell"]), Paragraph(f"{v * 100:.0f}%", st["center"]),
                          Paragraph(raw_map.get(k, ""), st["cell"])])
        story.append(_grid(qrows, [40 * mm, 20 * mm, CONTENT_W - 60 * mm], align_center_cols=(1,)))
        story.append(Paragraph(f"Quality grade: <b>{quality['grade']}</b>. "
                               + ("Issues: " + "; ".join(quality["issues"]) + "." if quality["issues"] else "No issues detected."),
                               st["small"]))
    else:
        story.append(Paragraph("Image quality was not assessed for this sample.", st["small"]))
    ds = detail.get("domain_shift")
    if ds and ds.get("band"):
        story.append(Paragraph(f"Domain compatibility against the <b>{ds['reference']}</b> reference "
                               f"({ds['reference_count']} samples): shift indicator <b>{ds['band']}</b>, "
                               f"compatibility {ds['compatibility'] * 100:.0f}%. {ds['recommendation']}", st["small"]))
    elif ds:
        story.append(Paragraph(ds.get("recommendation", "No domain reference available."), st["small"]))
    boundary = detail.get("boundary") or {}
    if boundary:
        from ai.novelty import STATUS_LABELS as names
        brow = [[Paragraph(names.get(k, k), st["cellb"]) for k in names if k in boundary],
                [Paragraph(str(boundary[k]), st["center"]) for k in names if k in boundary]]
        if brow[0]:
            story.append(Spacer(1, 4))
            story.append(_grid(brow, [CONTENT_W / len(brow[0])] * len(brow[0]), align_center_cols=tuple(range(len(brow[0])))))
        story.append(Paragraph(
            "Knowledge-boundary status combines classification confidence, prediction margin, similarity to the "
            "<b>verified reference library</b> and observation-space density (see docs/NOVELTY_DETECTION.md). "
            "Unverified AI predictions never act as reference material. 'Visual novelty' and 'potential "
            "out-of-distribution' describe image features, not taxonomy.", st["small"]))
    story.append(Spacer(1, 8))

    story.append(_section("4. UNKNOWN ORGANISM OBSERVATIONS & HISTORICAL SIMILARITY", st))
    unknowns = detail["unknown_observations"]
    if not unknowns:
        story.append(Paragraph("No unknown organisms were recorded for this sample.", st["body"]))
    for u in unknowns[:8]:
        crop_path = next((o.crop_path for o in sample.unknown_observations if o.id == u["id"]), None)
        info = [
            Paragraph(f"<b>Unknown observation #{u['id']}</b> — status: <b>{u['recurrence_status']}</b>", st["cell"]),
            Paragraph(f"Classification confidence: {u['confidence_pct']:.1f}% (below threshold {sample.confidence_threshold * 100:.0f}%)", st["cell"]),
            Paragraph(f"Best historical visual similarity: {u['best_similarity_pct'] if u['best_similarity_pct'] is not None else '—'}%"
                      f" · matches above threshold ({(sample.similarity_threshold or 0) * 100:.0f}%): {u['match_count']}", st["cell"]),
            Paragraph(f"First / last matching observation: {u['first_observed'][:10] if u['first_observed'] else '—'} / "
                      f"{u['last_observed'][:10] if u['last_observed'] else '—'} · locations: {', '.join(u['locations']) or '—'}", st["cell"]),
            Paragraph(u["wording"] + ". Visual similarity is not proof of biological identity.", st["small"]),
        ]
        block = [Table([[_img(crop_path, 28 * mm, 28 * mm), info]], colWidths=[32 * mm, CONTENT_W - 32 * mm],
                       style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                                         ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffdf3"))]))]
        if u["matches"]:
            mrows = [[Paragraph("Rank", st["cellb"]), Paragraph("Similarity", st["cellb"]), Paragraph("Date", st["cellb"]),
                      Paragraph("Sample", st["cellb"]), Paragraph("Location", st["cellb"]), Paragraph("Crop", st["cellb"])]]
            for m in u["matches"][:5]:
                mobs = db.get(UnknownObservation, m["observation_id"]) if m["observation_id"] else None
                mp = mobs.crop_path if mobs else None
                mrows.append([Paragraph(str(m["rank"]), st["center"]),
                              Paragraph(f"{m['similarity_pct']:.1f}%{' ✔' if m['above_threshold'] else ''}", st["center"]),
                              Paragraph(m["observed_at"][:10] if m["observed_at"] else "—", st["center"]),
                              Paragraph(m["sample_id"] or "—", st["center"]), Paragraph(m["location"] or "—", st["cell"]),
                              _img(mp, 16 * mm, 14 * mm)])
            block.append(_grid(mrows, [14 * mm, 24 * mm, 24 * mm, 34 * mm, CONTENT_W - 116 * mm, 20 * mm], align_center_cols=(0, 1, 2, 3)))
        block.append(Spacer(1, 5))
        story.append(KeepTogether(block))
    if len(unknowns) > 8:
        story.append(Paragraph(f"{len(unknowns) - 8} further unknown observation(s) are available in the platform database.", st["small"]))
    story.append(Spacer(1, 8))

    # ---- 5. assessment ---------------------------------------------------------
    story.append(_section("5. SAMPLE ASSESSMENT", st))
    a = detail.get("assessment") or {}
    story.append(Paragraph(f"<b>{a.get('headline', 'Assessment requires additional environmental parameters.')}</b>", st["body"]))
    for o in a.get("observations", []):
        story.append(Paragraph(f"• [{o['severity']}] {o['text']}", st["cell"]))
    for c in a.get("environmental_conclusions", []):
        story.append(Paragraph(f"• [{c['severity']}] {c['text']} (rule {c['id']}, validated by {c.get('validated_by') or 'n/a'})", st["cell"]))
    if a.get("environmental_missing"):
        story.append(Paragraph("Missing environmental parameters: " + ", ".join(a["environmental_missing"]), st["small"]))
    story.append(Paragraph(a.get("disclaimer", ""), st["small"]))
    story.append(Spacer(1, 8))

    # ---- 6. comparison -------------------------------------------------------
    cmp_ = comparison(db, sample)
    if cmp_:
        story.append(_section("6. COMPARISON WITH PREVIOUS SAMPLE", st))
        story.append(Paragraph(f"Previous sample {cmp_['previous_sample_id']} ({cmp_['previous_date'][:10]}, "
                               f"{cmp_['previous_location'] or 'location not recorded'}"
                               f"{'' if cmp_['same_location'] else ' — different location'}).", st["small"]))
        rows = [[Paragraph(h, st["cellb"]) for h in ("Organism", "Previous", "Current", "Change", "Change %", "Trend")]]
        for r in cmp_["rows"]:
            ch = f"{r['change']:+d}"
            pct = "New observation" if r["new_observation"] else (f"{r['change_pct']:+.1f}%" if r["change_pct"] is not None else "—")
            arrow = {"up": "▲", "down": "▼", "flat": "—"}[r["trend"]]
            rows.append([Paragraph(f"<font color='{r['color']}'>■</font> {r['organism']}", st["cell"]), Paragraph(str(r["previous"]), st["center"]),
                         Paragraph(str(r["current"]), st["center"]), Paragraph(ch, st["center"]), Paragraph(pct, st["center"]),
                         Paragraph(arrow, st["center"])])
        story.append(_grid(rows, [50 * mm, 24 * mm, 24 * mm, 24 * mm, 32 * mm, CONTENT_W - 154 * mm], align_center_cols=(1, 2, 3, 4, 5)))
        story.append(Spacer(1, 8))

    # ---- 7. trend --------------------------------------------------------------
    hist = (db.query(Sample).filter(Sample.status == "completed", Sample.created_at <= sample.created_at)
            .order_by(Sample.created_at.desc()).limit(8).all())[::-1]
    if len(hist) >= 2:
        story.append(_section(f"7. HISTORICAL TREND (LAST {len(hist)} SAMPLES)", st))
        story.append(_trend(hist))
        story.append(Spacer(1, 6))

    # ---- 8. metadata -----------------------------------------------------------
    story.append(_section("8. SAMPLE METADATA", st))
    env = detail.get("environmental") or {}
    rows = [[Paragraph("Parameter", st["cellb"]), Paragraph("Value", st["cellb"]), Paragraph("Parameter", st["cellb"]), Paragraph("Value", st["cellb"])]]
    items = [("Temperature (°C)", env.get("temperature_c")), ("pH", env.get("ph")), ("Salinity (ppt)", env.get("salinity_ppt")),
             ("Dissolved oxygen (mg/L)", env.get("dissolved_oxygen_mgl")), ("Turbidity (NTU)", env.get("turbidity_ntu")),
             ("Depth (m)", env.get("depth_m")), ("Original file", detail["images"]["original_filename"]),
             ("Image size", f"{detail['images']['width']}×{detail['images']['height']} px"),
             ("SHA-256", (detail["images"]["checksum_sha256"] or "")[:24] + "…"), ("Notes", sample.notes)]
    for i in range(0, len(items), 2):
        a1, a2 = items[i], items[i + 1] if i + 1 < len(items) else ("", None)
        rows.append([Paragraph(a1[0], st["cell"]), Paragraph(str(a1[1]) if a1[1] not in (None, "") else "not recorded", st["cell"]),
                     Paragraph(a2[0], st["cell"]), Paragraph(str(a2[1]) if a2[1] not in (None, "") else ("not recorded" if a2[0] else ""), st["cell"])])
    story += [_grid(rows, [CONTENT_W / 4] * 4), Spacer(1, 8)]

    # ---- 9. model & processing ---------------------------------------------------
    story.append(_section("9. MODEL, DATASET & PROCESSING", st))
    m = detail["model"]
    stages = ", ".join(f"{x['stage']} {x['ms']:.0f} ms" for x in detail["stages"] if x.get("ms") is not None)
    rows = [[Paragraph("Item", st["cellb"]), Paragraph("Value", st["cellb"])],
            [Paragraph("Mode", st["cell"]), Paragraph(m["mode"], st["cell"])],
            [Paragraph("Model", st["cell"]), Paragraph(f"{m['name']} (version {m['version']})", st["cell"])],
            [Paragraph("Dataset version", st["cell"]), Paragraph(m["dataset_version"] or "none (no trained model)", st["cell"])],
            [Paragraph("Classification source", st["cell"]), Paragraph(m["classification_source"] or "—", st["cell"])],
            [Paragraph("Embedding / feature version", st["cell"]), Paragraph(m["feature_version"] or "—", st["cell"])],
            [Paragraph("Confidence threshold", st["cell"]), Paragraph(f"{sample.confidence_threshold * 100:.0f}%", st["cell"])],
            [Paragraph("Similarity threshold", st["cell"]), Paragraph(f"{(sample.similarity_threshold or 0) * 100:.0f}%", st["cell"])],
            [Paragraph("Processing time", st["cell"]), Paragraph(f"{sample.processing_time_ms} ms total ({stages})", st["cell"])]]
    if m.get("classification_source") == "cnn_classifier":
        rows.insert(5, [Paragraph("Frame reading", st["cell"]), Paragraph(
            "whole image read as one organism" if detail.get("frame_mode") == "single"
            else "organisms located first, then each one classified", st["cell"])])
    story.append(_grid(rows, [50 * mm, CONTENT_W - 50 * mm]))
    # Metrics belong to one model version. They are printed only when the model that is
    # registered now is the one that analysed this sample.
    manager = state.model_manager
    same_model = (not demo and manager.is_active and manager.model_name == m["name"] and manager.model_version == m["version"])
    metrics = manager.metrics() if same_model else None
    if metrics:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"Evaluation metrics, measured on {metrics.get('test_images', 'the')} held-out '{metrics.get('split', 'test')}' images "
            "(from manifest.json, written by the evaluation script; never estimated):", st["small"]))
        mrows = [[Paragraph("Metric", st["cellb"]), Paragraph("Value", st["cellb"])]]
        for key, name, kind in METRIC_ROWS:
            v = metrics.get(key)
            if v is None:
                continue
            shown = f"{v * 100:.2f}%" if kind == "pct" else f"{v:.1f} ms" if kind == "ms" else str(v)
            mrows.append([Paragraph(name, st["cell"]), Paragraph(shown, st["cell"])])
        story.append(_grid(mrows, [70 * mm, CONTENT_W - 70 * mm]))
        if m.get("classification_source") == "cnn_classifier":
            story.append(Paragraph(
                "These figures describe images like the ones the classifier was trained on (same instrument, same classes). "
                "They do not describe images from another instrument or organisms outside the trained classes.", st["small"]))
    elif not demo:
        story.append(Paragraph("Evaluation metrics are not shown: the model registered now is not the one that analysed "
                               "this sample. Metrics are never estimated.", st["small"]))
    else:
        story.append(Paragraph("No evaluation metrics: no trained marine model is registered. Metrics are never estimated.", st["small"]))
    story.append(Spacer(1, 8))

    # ---- 9A. human verification ----------------------------------------------------
    story.append(_section("9A. HUMAN VERIFICATION", st))
    reviewed = [d for d in detail["detections"] if d.get("verification_state", "UNVERIFIED") != "UNVERIFIED"]
    if reviewed:
        vrows = [[Paragraph("#", st["cellb"]), Paragraph("AI label", st["cellb"]), Paragraph("Confidence", st["cellb"]),
                  Paragraph("Verification", st["cellb"]), Paragraph("Verified label", st["cellb"])]]
        for d in reviewed:
            vrows.append([Paragraph(str(d["index"] + 1), st["center"]), Paragraph(d["label"], st["cell"]),
                          Paragraph(f"{d['confidence_pct']}%", st["center"]), Paragraph(d["verification_state"].replace("_", " ").title(), st["center"]),
                          Paragraph(d.get("verified_label") or "—", st["cell"])])
        story.append(_grid(vrows, [12 * mm, 40 * mm, 24 * mm, 30 * mm, CONTENT_W - 106 * mm], align_center_cols=(0, 2, 3)))
        story.append(Paragraph(
            f"{len(reviewed)} of {len(detail['detections'])} detections have been reviewed. "
            f"{detail.get('verified_count', 0)} are human- or expert-verified and act as reference material; "
            f"{detail.get('rejected_count', 0)} were rejected. Verified labels are stored separately from AI "
            "predictions and never overwrite them. Only verified observations influence the knowledge boundary.", st["small"]))
    else:
        story.append(Paragraph("No detection in this sample has been reviewed yet. Every label below is an "
                               "unverified AI inference, not a human-verified identification.", st["small"]))
    story.append(Spacer(1, 8))

    # ---- 10. limitations ---------------------------------------------------------
    story.append(_section("10. SCIENTIFIC LIMITATIONS", st))
    lim = [
        "Counts refer to detected objects in a single microscope frame; they are not concentrations and have not been corrected for sampling volume, dilution, or overlapping organisms.",
        "Confidence values express model (or heuristic) certainty about a label, not biological certainty.",
        "Visual similarity between unknown observations is computed from image features and does not establish that two observations are the same taxon.",
        "No organism is declared harmful; cyanobacteria-like labels require laboratory verification.",
        "Environmental conclusions are produced only by enabled, validated rules with the required measurements present.",
    ]
    lim.append("Knowledge-boundary, novelty and domain-shift indicators are computed from image features and similarity to "
               "human-verified reference observations; they flag where evidence is weak and are not identifications.")
    lim.append("Visual novelty is not a new species. Recurrence of a visual pattern is a fact about this collection; "
               "establishing a new taxon requires independent morphological and genetic verification.")
    if demo:
        lim.insert(0, "No trained marine microorganism model was used. Morphology-heuristic labels are provisional engineering "
                      "outputs and are not validated taxonomic predictions.")
    elif m.get("classification_source") == "cnn_classifier":
        lim.insert(0, "Labels come from an image classifier that knows a fixed list of classes. It cannot answer 'none of these': "
                      "an organism outside the list, debris or a bubble receives the most similar trained class. Its measured "
                      "accuracy applies to images of the kind it was trained on and is expected to be lower on other instruments.")
    for t in lim:
        story.append(Paragraph("• " + t, st["cell"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph("End of report.", st["small"]))

    footer = _footer_factory(report_id, generated)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    rel = storage.to_relative(out_path)
    report = Report(report_id=report_id, sample_pk=sample.id, file_path=rel, format="pdf",
                    file_size=out_path.stat().st_size, model_mode=m["mode"], model_version=m["version"])
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def report_dict(r: Report) -> dict:
    return {"report_id": r.report_id, "sample_id": r.sample.sample_id if r.sample else None,
            "generated_at": r.generated_at.isoformat(), "file_size": r.file_size, "format": r.format,
            "model_mode": r.model_mode, "model_version": r.model_version,
            "download_url": f"/api/reports/{r.report_id}/download", "view_url": f"/api/reports/{r.report_id}/view"}
