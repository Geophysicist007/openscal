"""One-page PDF report per test (module 5).

Layout, top to bottom: header with data-quality status; a written
summary; test conditions beside key results; one figure; QC findings;
recommendations. If the content does not fit one A4 page, fewer
findings and recommendations are shown (the full list is always in the
QC log file), never smaller text.
"""

import datetime as _dt
import io
import os
import re

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer)
from pypdf import PdfReader

from ..qc.flags import Severity
from .. import __version__
from ..plotting import style, BLUE, ORANGE, AQUA, INK, INK2
from .metrics import summarize
from .recommend import recommendations

_FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")

INK_C = colors.HexColor("#191919")
INK2_C = colors.HexColor("#666666")
GRID_C = colors.HexColor("#e7e7e7")
SEV_COLOR = {Severity.FAIL: colors.HexColor("#dc3c3d"), Severity.WARNING: colors.HexColor("#f18a59"),
             Severity.INFO: colors.HexColor("#257de0"), Severity.PASS: colors.HexColor("#0aac23")}
STATUS_COLOR = {Severity.FAIL: "#dc3c3d", Severity.WARNING: "#f18a59", Severity.INFO: "#0aac23",
                Severity.PASS: "#0aac23"}

BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=10.5, leading=13.5, textColor=INK_C)
SMALL = ParagraphStyle("small", fontName="DejaVu", fontSize=8.5, leading=10.5, textColor=INK_C)
SMALL_GREY = ParagraphStyle("smallg", parent=SMALL, textColor=INK2_C)
H2 = ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11, leading=14, textColor=INK_C, spaceBefore=5,
                    spaceAfter=3)
TITLE = ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=15, leading=18, textColor=INK_C)
BADGE = ParagraphStyle("badge", fontName="DejaVu-Bold", fontSize=10, leading=12, textColor=colors.white,
                       alignment=1)


def _esc(s):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("cm3", "cm³").replace("CO2", "CO<sub>2</sub>")
    s = re.sub(r"\b([Sk])_([a-z]+)\b", r"\1<sub>\2</sub>", s)
    return s


def _first_sentence(text, limit=210):
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + "…"
    return s


def _figure(qc, summary, info, width_mm=182, height_mm=66):
    style()
    d = qc.derived
    fig, axes = plt.subplots(1, 2, figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=True)
    if summary.test_type.startswith("Steady"):
        ax = axes[0]
        ax.plot(d.pv, d.dp, color=BLUE, lw=1.3)
        for st in d.stages[1:]:
            ax.axvline(d.pv[st.i0], color=INK2, lw=0.6, ls=":")
        ax.set(xlabel="PV injected", ylabel="ΔP (kPa)", title="Pressure drop by stage")
        ax = axes[1]
        kp = summary.kr_points
        if len(kp):
            ok = kp.QC == "ok"
            for col, color, lab in (("kr_w", BLUE, "$k_{rw}$"), ("kr_n", ORANGE, "$k_{rn}$")):
                ax.plot(kp.S_w[ok], kp[col][ok], "o", color=color, ms=6, label=lab)
                ax.plot(kp.S_w[~ok], kp[col][~ok], "o", mfc="none", mec=color, ms=6, mew=1.4)
            ax.set_yscale("log")
        ax.set(xlabel="S$_w$ (material balance)", ylabel="relative permeability",
               title="Darcy kr (open = QC caveat)")
        ax.legend(fontsize=7)
    else:
        ax = axes[0]
        st0 = d.stages[0]
        disp = d.cum_n_prod if st0.kind == "wetting" else d.cum_w_prod
        injp = d.cum_w_prod if st0.kind == "wetting" else d.cum_n_prod
        in_place = info.pore_volume_cc * ((1 - info.s_init) if st0.kind == "wetting" else info.s_init)
        dn = info.name_n if st0.kind == "wetting" else info.name_w
        ax.plot(d.pv, disp / in_place, color=BLUE, lw=1.6, label=f"{dn} recovery (fraction in place)")
        # outlet cut from volume increments summed over a few readings, so
        # the separator's reading resolution does not dominate
        k = 9
        dinj = np.convolve(np.diff(injp, prepend=0), np.ones(k), "same")
        dall = np.convolve(np.diff(d.cum_prod, prepend=0), np.ones(k), "same")
        cut = np.where(dall > 0, dinj / np.maximum(dall, 1e-12), np.nan)
        ax.plot(d.pv, np.clip(cut, 0, 1), color=ORANGE, lw=1.2, label="injected-fluid cut at outlet")
        for e in qc.events:
            if e.get("found") and not e.get("co_injection"):
                ax.axvline(e["pv"], color=INK2, lw=0.7, ls=":")
        for st in d.stages[1:]:
            ax.axvline(d.pv[st.i0], color=INK2, lw=0.6, ls="--")
        ax.set(xlabel="PV injected", ylabel="fraction", ylim=(0, 1.05), title="Production")
        ax.legend(fontsize=7, loc="lower right")
        qc.plot(ax_dp=axes[1], x="pv")
        axes[1].set(xlabel="PV injected", title="Pressure drop (shaded = QC flag)")
        if d.pv[-1] > 20:       # long multi-rate tests: early behaviour needs a log axis
            for ax in axes:
                ax.set_xscale("log")
                ax.set_xlim(0.02, 1.2 * d.pv[-1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close("all")
    buf.seek(0)
    return Image(buf, width=width_mm * mm, height=height_mm * mm)


def _conditions_table(info, summary, qc):
    c = info.core
    d = qc.derived
    rates = sorted(set(round(s.rate_ccmin, 3) for s in d.stages))
    rows = [["Core", f"{c.name}"],
            ["Length × diameter", f"{c.length_cm:g} × {c.diameter_cm:g} cm"],
            ["Porosity / permeability", f"{c.porosity:.3f} / {c.perm_md:g} mD"],
            ["Fluids (viscosity)", f"{info.name_w} {info.mu_w_cp:g} cP, {info.name_n} {info.mu_n_cp:g} cP"],
            ["Stages / rates", f"{len(d.stages)} / " + ", ".join(f"{r:.3g}" for r in rates) + " cm³/min"],
            ["Duration", f"{d.t[-1]:.0f} min, {d.pv[-1]:.2f} PV"]]
    return rows


def _two_col_table(rows, col_w, header):
    data = [[Paragraph(f"<b>{_esc(header)}</b>", SMALL), ""]]
    for r in rows:
        cells = [Paragraph(_esc(r[0]), SMALL_GREY), Paragraph(_esc(r[1]), SMALL)]
        data.append(cells)
    t = Table(data, colWidths=col_w)
    t.setStyle(TableStyle([("SPAN", (0, 0), (-1, 0)), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK_C),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.4, GRID_C), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
    return t


def _findings_table(qc, n_max):
    found = [f for f in qc.findings(Severity.INFO)]
    shown = found[:n_max]
    data = [[Paragraph("<b>Level</b>", SMALL), Paragraph("<b>Finding</b>", SMALL), Paragraph("<b>When</b>", SMALL)]]
    styles = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK_C), ("LINEBELOW", (0, 1), (-1, -1), 0.4, GRID_C),
              ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
              ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 2)]
    for i, f in enumerate(shown, start=1):
        sev = Paragraph(f"<font color='{SEV_COLOR[f.severity].hexval().replace('0x', '#')}'><b>"
                        f"{f.severity.name}</b></font>", SMALL)
        txt = Paragraph(f"<b>{_esc(f.title)}.</b> {_esc(_first_sentence(f.reason))}", SMALL)
        if f.t_start is None:
            when = "whole test"
        elif f.t_end is not None and f.t_end - f.t_start > 0.5:
            when = f"{f.t_start:.0f}–{f.t_end:.0f} min"
        else:
            when = f"{f.t_start:.0f} min"
        data.append([sev, txt, Paragraph(when, SMALL_GREY)])
    if not shown:
        data.append([Paragraph("PASS", SMALL), Paragraph("All checks passed.", SMALL), ""])
    t = Table(data, colWidths=[22 * mm, 137 * mm, 23 * mm], repeatRows=1)
    t.setStyle(TableStyle(styles))
    return t, len(found) - len(shown)


def _status_header(qc, summary):
    color = STATUS_COLOR[qc.worst]
    left = [Paragraph(f"Coreflood test report — {_esc(qc.name)}", TITLE),
            Paragraph(f"{_esc(summary.test_type)} · generated {_dt.date.today():%d %b %Y} · OpenSCAL "
                      f"{__version__}", SMALL_GREY)]
    badge = Table([[Paragraph(_esc(qc.status), BADGE)]], colWidths=[46 * mm])
    badge.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    t = Table([[left, badge]], colWidths=[136 * mm, 46 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("LINEBELOW", (0, 0), (-1, 0), 1.2, INK_C), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def _build(path, qc, info, summary, n_find, n_rec):
    story = [_status_header(qc, summary), Spacer(1, 4),
             Paragraph(_esc(summary.summary_text), BODY), Spacer(1, 4)]
    cond = _two_col_table(_conditions_table(info, summary, qc), [32 * mm, 57 * mm], "Test conditions")
    key = _two_col_table([(k, f"{v}" + (f"  [{n}]" if n else "")) for k, v, n in summary.key_results],
                         [40 * mm, 49 * mm], "Key results")
    side = Table([[cond, key]], colWidths=[91 * mm, 91 * mm])
    side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [side, Spacer(1, 4), _figure(qc, summary, info)]
    story.append(Paragraph("QC findings", H2))
    ftab, hidden = _findings_table(qc, n_find)
    story.append(ftab)
    if hidden:
        story.append(Paragraph(f"+{hidden} further note(s) in the QC log.", SMALL_GREY))
    story.append(Paragraph("Recommendations", H2))
    recs, more = recommendations(qc, max_items=n_rec)
    for i, r in enumerate(recs, start=1):
        story.append(Paragraph(f"{i}. {_esc(r)}", BODY))
    foot = ("Saturations by material balance. Relative permeabilities by Darcy's law, not corrected for "
            f"capillary end effects. Full QC log: {_esc(qc.name)}_qc.csv.")
    story += [Spacer(1, 4), Paragraph(foot, SMALL_GREY)]
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=12 * mm, bottomMargin=10 * mm,
                            title=f"Coreflood test report - {qc.name}", author="OpenSCAL")
    doc.build(story)
    return len(PdfReader(path).pages)


def write_report(path, qc, info, max_findings=7, max_recs=4):
    """Write a one-page PDF. Returns the TestSummary used."""
    summary = summarize(qc, info)
    n_find, n_rec = max_findings, max_recs
    while True:
        pages = _build(path, qc, info, summary, n_find, n_rec)
        if pages == 1 or (n_find <= 2 and n_rec <= 2):
            break
        if n_find > 3:
            n_find -= 1
        else:
            n_rec -= 1
    return summary
