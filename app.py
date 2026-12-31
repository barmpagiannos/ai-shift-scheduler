import io
import json
import os
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template, request, send_file
from google import genai
from google.genai import errors as genai_errors
from ortools.sat.python import cp_model
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# --- ΦΟΡΤΩΣΗ API KEY ΑΠΟ ΤΟ .ENV ---
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Προσοχή: Το GEMINI_API_KEY δεν βρέθηκε! Έλεγξε το αρχείο .env")

app = Flask(__name__)

# --- ΡΥΘΜΙΣΗ GEMINI API ---
client = genai.Client(api_key=api_key)

# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = """
Είσαι ένας μεταφραστής περιορισμών χρονοπρογραμματισμού. 
Ο χρήστης θα σου δώσει ένα κείμενο στα ελληνικά ή στα αγγλικά. Πρέπει να εξάγεις ΜΟΝΟ ένα έγκυρο JSON αρχείο (χωρίς markdown, χωρίς επεξηγήσεις) με την εξής αυστηρή δομή:
{
  "metadata": {"num_days": 7, "num_shifts": 3, "nurses_per_shift": 2},
  "employees": [{"id": 0, "name": "Γιώργος"}, ...],
  "hard_constraints": {
    "max_shifts_per_day": 1, 
    "max_shifts_per_week": 5,
    "individual_constraints": [
      {"employee_id": 0, "forbidden_days": [2, 3], "max_weekly_shifts": 3}
    ]
  }
}
ΣΗΜΑΝΤΙΚΟ: Οι ημέρες (forbidden_days) ξεκινάνε από το 0. Η Δευτέρα/Ημέρα 1 είναι το 0, η Τρίτη το 1, η Τετάρτη το 2, κλπ. Το Σαββατοκύριακο (Σάββατο-Κυριακή) είναι το [5, 6].
Βρες πόσοι είναι οι υπάλληλοι, ονόμασέ τους και βγάλε τα νούμερα από το κείμενο. Επίστρεψε ΑΥΣΤΗΡΑ ΚΑΙ ΜΟΝΟ το JSON.
"""

SHIFT_DEFINITIONS = [
    {"index": 0, "key": "morning", "label": "Morning", "short": "AM", "time": "07:00 – 15:00"},
    {"index": 1, "key": "afternoon", "label": "Afternoon", "short": "PM", "time": "15:00 – 23:00"},
    {"index": 2, "key": "night", "label": "Night", "short": "NT", "time": "23:00 – 07:00"},
]

WEEKDAY_LABELS = [
    ("Monday", "Mon"),
    ("Tuesday", "Tue"),
    ("Wednesday", "Wed"),
    ("Thursday", "Thu"),
    ("Friday", "Fri"),
    ("Saturday", "Sat"),
    ("Sunday", "Sun"),
]


def _get_initials(name):
    parts = [p for p in str(name).strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _get_shift_meta(s):
    if s < len(SHIFT_DEFINITIONS):
        return SHIFT_DEFINITIONS[s]
    return {
        "index": s,
        "key": f"shift_{s + 1}",
        "label": f"Shift {s + 1}",
        "short": f"S{s + 1}",
        "time": "",
    }


def solve_with_ortools(data):
    num_days = data["metadata"].get("num_days", 7)
    num_shifts = data["metadata"].get("num_shifts", 3)
    nurses_per_shift = data["metadata"].get("nurses_per_shift", 2)
    employees = data.get("employees", [])
    num_nurses = len(employees)

    if num_nurses == 0:
        return None, None, None, "No employees were found in the input text."

    nurse_names = {i: emp["name"] for i, emp in enumerate(employees)}
    id_to_index = {emp.get("id", i): i for i, emp in enumerate(employees)}

    model = cp_model.CpModel()
    shifts = {}

    for n in range(num_nurses):
        for d in range(num_days):
            for s in range(num_shifts):
                shifts[(n, d, s)] = model.NewBoolVar(f"shift_n{n}_d{d}_s{s}")

    # 1. Κάλυψη ανά βάρδια
    for d in range(num_days):
        for s in range(num_shifts):
            model.Add(sum(shifts[(n, d, s)] for n in range(num_nurses)) == nurses_per_shift)

    # 2. Το πολύ μία βάρδια την ημέρα
    max_daily = data.get("hard_constraints", {}).get("max_shifts_per_day", 1)
    for n in range(num_nurses):
        for d in range(num_days):
            model.Add(sum(shifts[(n, d, s)] for s in range(num_shifts)) <= max_daily)

    # 3. Μέγιστες βάρδιες την εβδομάδα
    max_weekly = data.get("hard_constraints", {}).get("max_shifts_per_week", 5)
    for n in range(num_nurses):
        model.Add(
            sum(shifts[(n, d, s)] for d in range(num_days) for s in range(num_shifts))
            <= max_weekly
        )

    # 4. Κανόνας Κόπωσης: Όχι Πρωί μετά από Νύχτα
    if num_shifts >= 3:
        for n in range(num_nurses):
            for d in range(num_days - 1):
                model.Add(shifts[(n, d, 2)] + shifts[(n, d + 1, 0)] <= 1)

    # 5. DYNAMIC INJECTION: Ειδικοί Περιορισμοί ανά Υπάλληλο
    individual_rules = data.get("hard_constraints", {}).get("individual_constraints", [])
    for rule in individual_rules:
        raw_emp_id = rule.get("employee_id")
        if raw_emp_id not in id_to_index:
            continue
        emp_idx = id_to_index[raw_emp_id]

        if "forbidden_days" in rule and rule["forbidden_days"]:
            for day in rule["forbidden_days"]:
                if isinstance(day, int) and 0 <= day < num_days:
                    for s in range(num_shifts):
                        model.Add(shifts[(emp_idx, day, s)] == 0)

        if "max_weekly_shifts" in rule and rule["max_weekly_shifts"] is not None:
            custom_max = rule["max_weekly_shifts"]
            model.Add(
                sum(shifts[(emp_idx, d, s)] for d in range(num_days) for s in range(num_shifts))
                <= custom_max
            )

    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        shift_metas = [_get_shift_meta(s) for s in range(num_shifts)]
        days_meta = []
        for d in range(num_days):
            if d < len(WEEKDAY_LABELS):
                full_name, short_name = WEEKDAY_LABELS[d]
            else:
                full_name, short_name = f"Day {d + 1}", f"D{d + 1}"
            days_meta.append(
                {
                    "index": d,
                    "name": full_name,
                    "short": short_name,
                    "is_weekend": (d % 7) in (5, 6),
                }
            )

        # --- TABLE 1: SHIFT COVERAGE (DAY x SHIFT) ---
        schedule_data = []
        schedule_rows = []
        for d_info in days_meta:
            d = d_info["index"]
            day_record = {"Day": d_info["name"]}
            shift_cells = []
            for s_meta in shift_metas:
                s = s_meta["index"]
                working = [
                    {
                        "id": n,
                        "name": nurse_names[n],
                        "initials": _get_initials(nurse_names[n]),
                        "color_index": n % 8,
                    }
                    for n in range(num_nurses)
                    if solver.Value(shifts[(n, d, s)])
                ]
                day_record[s_meta["label"]] = ", ".join(w["name"] for w in working)
                shift_cells.append(
                    {
                        "key": s_meta["key"],
                        "label": s_meta["label"],
                        "employees": working,
                    }
                )
            schedule_data.append(day_record)
            schedule_rows.append(
                {
                    "day": d_info["name"],
                    "day_short": d_info["short"],
                    "is_weekend": d_info["is_weekend"],
                    "shifts": shift_cells,
                }
            )

        df_schedule = pd.DataFrame(schedule_data)

        # --- TABLE 2: EMPLOYEE ROSTER (EMPLOYEE x DAY) & FAIRNESS STATS ---
        stats_data = []
        roster_rows = []
        totals = []

        for n in range(num_nurses):
            morning_count = (
                sum(1 for d in range(num_days) if solver.Value(shifts[(n, d, 0)]))
                if num_shifts >= 1
                else 0
            )
            afternoon_count = (
                sum(1 for d in range(num_days) if solver.Value(shifts[(n, d, 1)]))
                if num_shifts >= 2
                else 0
            )
            night_count = (
                sum(1 for d in range(num_days) if solver.Value(shifts[(n, d, 2)]))
                if num_shifts >= 3
                else 0
            )
            total_count = sum(
                1
                for d in range(num_days)
                for s in range(num_shifts)
                if solver.Value(shifts[(n, d, s)])
            )
            totals.append(total_count)

            day_assignments = []
            for d_info in days_meta:
                d = d_info["index"]
                assigned_shifts = []
                for s_meta in shift_metas:
                    if solver.Value(shifts[(n, d, s_meta["index"])]):
                        assigned_shifts.append(
                            {
                                "key": s_meta["key"],
                                "label": s_meta["label"],
                                "short": s_meta["short"],
                                "time": s_meta["time"],
                            }
                        )
                day_assignments.append(
                    {
                        "day": d_info["name"],
                        "is_weekend": d_info["is_weekend"],
                        "shifts": assigned_shifts,
                    }
                )

            denom = total_count if total_count > 0 else 1
            roster_rows.append(
                {
                    "id": n,
                    "name": nurse_names[n],
                    "initials": _get_initials(nurse_names[n]),
                    "color_index": n % 8,
                    "days": day_assignments,
                    "total": total_count,
                    "morning": morning_count,
                    "afternoon": afternoon_count,
                    "night": night_count,
                    "morning_pct": round((morning_count / denom) * 100, 1),
                    "afternoon_pct": round((afternoon_count / denom) * 100, 1),
                    "night_pct": round((night_count / denom) * 100, 1),
                }
            )

            stats_data.append(
                {
                    "Employee": nurse_names[n],
                    "Total Shifts": total_count,
                    "Morning": morning_count,
                    "Afternoon": afternoon_count,
                    "Night": night_count,
                }
            )

        df_stats = pd.DataFrame(stats_data)

        total_assigned = sum(totals)
        min_shifts = min(totals) if totals else 0
        max_shifts = max(totals) if totals else 0
        payload = {
            "days": days_meta,
            "shifts": shift_metas,
            "schedule_rows": schedule_rows,
            "roster_rows": roster_rows,
            "summary": {
                "total_employees": num_nurses,
                "num_days": num_days,
                "num_shifts": num_shifts,
                "staff_per_shift": nurses_per_shift,
                "total_shifts_assigned": total_assigned,
                "avg_shifts": round(total_assigned / num_nurses, 1) if num_nurses else 0,
                "min_shifts": min_shifts,
                "max_shifts": max_shifts,
                "fairness_spread": max_shifts - min_shifts,
            },
        }

        return df_schedule, df_stats, payload, None
    else:
        return (
            None,
            None,
            None,
            "No mathematically feasible schedule exists for these rules. Try reducing requested days off, increasing the maximum shifts per week, or adding more employees.",
        )


# --- REPORTLAB UNICODE FONT & PDF GENERATOR ---
_PDF_FONTS_REGISTERED = None


def _register_pdf_fonts():
    """Register a Unicode TrueType font (supports Greek + Latin) if available."""
    global _PDF_FONTS_REGISTERED
    if _PDF_FONTS_REGISTERED is not None:
        return _PDF_FONTS_REGISTERED

    font_candidates = [
        # Windows
        (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\calibrib.ttf"),
        # Linux
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]

    for regular_path, bold_path in font_candidates:
        if os.path.exists(regular_path):
            try:
                pdfmetrics.registerFont(TTFont("AppSans", regular_path))
                if os.path.exists(bold_path):
                    pdfmetrics.registerFont(TTFont("AppSans-Bold", bold_path))
                    _PDF_FONTS_REGISTERED = ("AppSans", "AppSans-Bold")
                else:
                    _PDF_FONTS_REGISTERED = ("AppSans", "AppSans")
                return _PDF_FONTS_REGISTERED
            except Exception:
                continue

    _PDF_FONTS_REGISTERED = ("Helvetica", "Helvetica-Bold")
    return _PDF_FONTS_REGISTERED


class _NumberedCanvas(pdf_canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, page_count):
        font_reg, _ = _register_pdf_fonts()
        self.saveState()
        self.setFont(font_reg, 8)
        self.setFillColor(colors.HexColor("#64748b"))
        page_w = landscape(A4)[0]
        self.drawRightString(page_w - 14 * mm, 8 * mm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def build_schedule_pdf(payload):
    font_reg, font_bold = _register_pdf_fonts()
    buffer = io.BytesIO()
    page_w, page_h = landscape(A4)
    margin = 14 * mm
    usable_w = page_w - 2 * margin

    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=margin,
        rightMargin=margin,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title="AI Shift Schedule",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=6,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=cell_style,
        fontName=font_bold,
    )
    cell_center = ParagraphStyle(
        "CellCenter",
        parent=cell_style,
        alignment=TA_CENTER,
    )
    header_cell_style = ParagraphStyle(
        "HeaderCell",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        alignment=TA_LEFT,
    )
    header_center_style = ParagraphStyle(
        "HeaderCenter",
        parent=header_cell_style,
        alignment=TA_CENTER,
    )

    elements = []

    # --- HEADER BANNER ---
    summary = payload.get("summary", {})
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    header_table = Table(
        [
            [
                Paragraph("AI Shift Schedule", title_style),
                Paragraph(
                    f"Generated: {generated_at}",
                    ParagraphStyle("GenDate", parent=subtitle_style, alignment=TA_RIGHT),
                ),
            ],
            [
                Paragraph(
                    f"Team: <b>{summary.get('total_employees', 0)} employees</b>   •   "
                    f"Horizon: <b>{summary.get('num_days', 0)} days</b>   •   "
                    f"Shifts/Day: <b>{summary.get('num_shifts', 0)}</b>   •   "
                    f"Staff/Shift: <b>{summary.get('staff_per_shift', 0)}</b>   •   "
                    f"Total Assignments: <b>{summary.get('total_shifts_assigned', 0)}</b>   •   "
                    f"Range: <b>{summary.get('min_shifts', 0)}–{summary.get('max_shifts', 0)} shifts/person</b>",
                    subtitle_style,
                ),
                "",
            ],
        ],
        colWidths=[usable_w * 0.75, usable_w * 0.25],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("SPAN", (0, 1), (1, 1)),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                ("LINEBELOW", (0, 1), (-1, 1), 1.2, colors.HexColor("#cbd5e1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 5 * mm))

    # Shift color palette for Roster cells
    shift_pdf_colors = {
        "morning": (colors.HexColor("#fef3c7"), colors.HexColor("#92400e")),
        "afternoon": (colors.HexColor("#e0f2fe"), colors.HexColor("#075985")),
        "night": (colors.HexColor("#e0e7ff"), colors.HexColor("#3730a3")),
    }

    # --- SECTION 1: EMPLOYEE ROSTER (EMPLOYEE x DAY) ---
    days_meta = payload.get("days", [])
    roster_rows = payload.get("roster_rows", [])
    num_days = len(days_meta)

    if roster_rows and num_days > 0:
        elements.append(Paragraph("Employee Roster (Employee × Day)", section_style))

        name_col_w = 40 * mm
        total_col_w = 18 * mm
        day_col_w = (usable_w - name_col_w - total_col_w) / num_days
        roster_col_widths = [name_col_w] + [day_col_w] * num_days + [total_col_w]

        roster_table_data = [
            [Paragraph("Employee", header_cell_style)]
            + [Paragraph(d["name"], header_center_style) for d in days_meta]
            + [Paragraph("Total", header_center_style)]
        ]

        roster_style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]

        for row_idx, emp in enumerate(roster_rows, start=1):
            row_cells = [Paragraph(emp["name"], cell_bold)]
            if row_idx % 2 == 0:
                roster_style_cmds.append(("BACKGROUND", (0, row_idx), (0, row_idx), colors.HexColor("#f8fafc")))
                roster_style_cmds.append(("BACKGROUND", (-1, row_idx), (-1, row_idx), colors.HexColor("#f8fafc")))

            for col_idx, day_cell in enumerate(emp["days"], start=1):
                assigned = day_cell.get("shifts", [])
                if assigned:
                    label_text = " / ".join(s["label"] for s in assigned)
                    primary_key = assigned[0]["key"]
                    bg_c, fg_c = shift_pdf_colors.get(
                        primary_key, (colors.HexColor("#e2e8f0"), colors.HexColor("#1e293b"))
                    )
                    roster_style_cmds.append(("BACKGROUND", (col_idx, row_idx), (col_idx, row_idx), bg_c))
                    cell_p_style = ParagraphStyle(
                        f"ShiftCell_{primary_key}",
                        parent=cell_center,
                        fontName=font_bold,
                        fontSize=8,
                        textColor=fg_c,
                    )
                    row_cells.append(Paragraph(label_text, cell_p_style))
                else:
                    off_bg = colors.HexColor("#f1f5f9") if day_cell.get("is_weekend") else colors.white
                    roster_style_cmds.append(("BACKGROUND", (col_idx, row_idx), (col_idx, row_idx), off_bg))
                    off_style = ParagraphStyle(
                        "OffCell",
                        parent=cell_center,
                        fontSize=8,
                        textColor=colors.HexColor("#94a3b8"),
                    )
                    row_cells.append(Paragraph("Off", off_style))

            row_cells.append(Paragraph(str(emp["total"]), ParagraphStyle("Tot", parent=cell_center, fontName=font_bold)))
            roster_table_data.append(row_cells)

        roster_table = Table(roster_table_data, colWidths=roster_col_widths, repeatRows=1)
        roster_table.setStyle(TableStyle(roster_style_cmds))
        elements.append(roster_table)
        elements.append(PageBreak())

    # --- SECTION 2: SHIFT COVERAGE SCHEDULE (DAY x SHIFT) ---
    shifts_meta = payload.get("shifts", [])
    schedule_rows = payload.get("schedule_rows", [])
    if schedule_rows and shifts_meta:
        day_w = 38 * mm
        shift_w = (usable_w - day_w) / len(shifts_meta)
        sched_col_widths = [day_w] + [shift_w] * len(shifts_meta)

        sched_table_data = [
            [Paragraph("Day", header_cell_style)]
            + [
                Paragraph(
                    f"{s['label']}" + (f" ({s['time']})" if s.get("time") else ""),
                    header_cell_style,
                )
                for s in shifts_meta
            ]
        ]

        sched_style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]

        for r_idx, row in enumerate(schedule_rows, start=1):
            row_cells = [Paragraph(row["day"], cell_bold)]
            if row.get("is_weekend"):
                sched_style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#f8fafc")))
            elif r_idx % 2 == 0:
                sched_style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#fcfcfd")))

            for s_cell in row["shifts"]:
                names = ", ".join(e["name"] for e in s_cell["employees"]) or "—"
                row_cells.append(Paragraph(names, cell_style))
            sched_table_data.append(row_cells)

        sched_table = Table(sched_table_data, colWidths=sched_col_widths, repeatRows=1)
        sched_table.setStyle(TableStyle(sched_style_cmds))
        elements.append(
            KeepTogether(
                [
                    Paragraph("Shift Coverage Schedule (Day × Shift)", section_style),
                    sched_table,
                ]
            )
        )
        elements.append(Spacer(1, 7 * mm))

    # --- SECTION 3: STATISTICS & FAIRNESS ---
    if roster_rows:
        stat_headers = ["Employee", "Total Shifts", "Morning", "Afternoon", "Night"]
        stat_col_widths = [usable_w * 0.36, usable_w * 0.16, usable_w * 0.16, usable_w * 0.16, usable_w * 0.16]

        stat_table_data = [
            [Paragraph(stat_headers[0], header_cell_style)]
            + [Paragraph(h, header_center_style) for h in stat_headers[1:]]
        ]

        stat_style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]

        for r_idx, emp in enumerate(roster_rows, start=1):
            if r_idx % 2 == 0:
                stat_style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#f8fafc")))
            stat_table_data.append(
                [
                    Paragraph(emp["name"], cell_bold),
                    Paragraph(str(emp["total"]), ParagraphStyle("TotS", parent=cell_center, fontName=font_bold)),
                    Paragraph(str(emp["morning"]), cell_center),
                    Paragraph(str(emp["afternoon"]), cell_center),
                    Paragraph(str(emp["night"]), cell_center),
                ]
            )

        stat_table = Table(stat_table_data, colWidths=stat_col_widths, repeatRows=1)
        stat_table.setStyle(TableStyle(stat_style_cmds))
        elements.append(
            KeepTogether(
                [
                    Paragraph("Statistics & Fairness Breakdown", section_style),
                    stat_table,
                ]
            )
        )

    doc.build(elements, canvasmaker=_NumberedCanvas)
    buffer.seek(0)
    return buffer


# --- FLASK ROUTES ---
@app.route("/", methods=["GET", "POST"])
def index():
    user_input = ""
    if request.method == "POST":
        user_input = request.form.get("user_input", "").strip()

        try:
            prompt = SYSTEM_PROMPT + "\nΚείμενο χρήστη: " + user_input

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )

            json_text = response.text.strip()
            if json_text.startswith("```json"):
                json_text = json_text[7:-3].strip()
            elif json_text.startswith("```"):
                json_text = json_text[3:-3].strip()

            data = json.loads(json_text)

            # Αποθήκευση του JSON για έλεγχο
            with open("last_schedule_request.json", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)

            df_schedule, df_stats, payload, error = solve_with_ortools(data)

            if error:
                return render_template(
                    "index.html",
                    error_message=error,
                    error_type="warning",
                    error_title="Schedule not feasible",
                    user_input=user_input,
                )

            return render_template(
                "index.html",
                user_input=user_input,
                payload=payload,
                payload_json=json.dumps(payload, ensure_ascii=False),
            )

        except genai_errors.APIError as e:
            status_code = getattr(e, "code", None) or getattr(e, "status_code", None)
            err_text = str(e).lower()
            if status_code in (429, 503) or any(
                k in err_text for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests", "overloaded", "unavailable")
            ):
                app.logger.warning("API rate limit or high demand: %s", e)
                return render_template(
                    "index.html",
                    user_input=user_input,
                    error_type="warning",
                    error_title="Too many requests",
                    error_message="The AI service is currently busy or has reached its request limit. Please wait a moment and try again.",
                )
            app.logger.exception("API error while generating schedule")
            return render_template(
                "index.html",
                user_input=user_input,
                error_type="error",
                error_title="Service error",
                error_message="Could not reach the AI service right now. Please try again in a moment.",
            )
        except json.JSONDecodeError:
            return render_template(
                "index.html",
                user_input=user_input,
                error_type="warning",
                error_title="Could not understand request",
                error_message="The AI could not generate valid structured rules from your text. Please try describing the employees, shifts, and constraints more clearly.",
            )
        except Exception as e:
            err_text = str(e).lower()
            if any(k in err_text for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
                app.logger.warning("Rate limit error while generating schedule: %s", e)
                return render_template(
                    "index.html",
                    user_input=user_input,
                    error_type="warning",
                    error_title="Too many requests",
                    error_message="The AI service is currently busy or has reached its request limit. Please wait a moment and try again.",
                )
            app.logger.exception("Unexpected error while generating schedule")
            return render_template(
                "index.html",
                user_input=user_input,
                error_type="error",
                error_title="Something went wrong",
                error_message="An unexpected error occurred while generating the schedule. Please try again.",
            )

    return render_template("index.html", user_input=user_input)


@app.route("/export-pdf", methods=["POST"])
def export_pdf():
    raw_payload = request.form.get("payload_json", "")
    if not raw_payload:
        return "Missing schedule data for PDF export.", 400
    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError:
        return "Invalid schedule payload.", 400

    pdf_buffer = build_schedule_pdf(payload)
    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="Shift_Schedule.pdf",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
