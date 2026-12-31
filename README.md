# AI Shift Scheduler

A web application that turns plain-text operational requirements into conflict-free, mathematically valid shift schedules.

By combining **Natural Language Processing (NLP)** via a Large Language Model (Google Gemini) with **Operations Research** via **Google OR-Tools (CP-SAT)**, managers and employers can describe their staffing needs in everyday language and receive an optimized schedule—or a clear warning if no mathematically feasible schedule exists.

---

## How It Works

Instead of asking an LLM to guess a schedule directly (which often leads to constraint violations), the application splits the problem into a reliable **two-stage pipeline**:

```text
Plain-Text Rules (English / Greek)
        │
        ▼
[1. NLP / Information Extraction — Google Gemini]
   Parses employees, days, shift structure & constraints into strict JSON
        │
        ▼
[2. Operations Research Solver — Google OR-Tools CP-SAT]
   Models hard constraints mathematically & computes a valid schedule
        │
        ▼
Interactive Web Roster + Fairness Stats + Vector PDF Export
```

1. **Natural Language Understanding (LLM / NLP):**
   The employer enters their operational requirements in plain text—such as the team list, number of days, shifts per day, staff needed per shift, time-off requests, and weekly shift caps. Google Gemini extracts these unstructured rules into a strict JSON schema.
2. **Mathematical Optimization (Google OR-Tools):**
   The structured JSON is passed to `solve_with_ortools()`, which builds a Constraint Programming (CP-SAT) model enforcing:
   - Exact staffing coverage per shift
   - Maximum shifts per day and per week
   - Fatigue protection (no Morning shift immediately after a Night shift)
   - Individual employee constraints (days off and custom weekly shift caps)

   If a valid schedule exists, the solver returns it along with workload fairness statistics. If the rules are mathematically impossible to satisfy, the app displays a clear feasibility warning.

---

## Key Features

- **Natural Language Input (English & Greek):** Describe scheduling needs in plain text, or test immediately with built-in one-click presets.
- **Modern Scheduling Views:** Switch between an **Employee Roster Grid** (Employee × Day with color-coded shift pills) and a **Shift Coverage Matrix** (Day × Shift with employee chips).
- **Live Filtering:** Filter by employee name or highlight specific shift types (Morning, Afternoon, Night) in real time.
- **Fairness & Workload Analytics:** Summary KPI cards and a per-employee breakdown with visual shift-mix distribution bars.
- **Print-Ready Vector PDF Export:** Server-side A4 Landscape PDF generation via ReportLab with full Unicode (Latin & Greek) support, including Roster, Shift Coverage, and Fairness tables without clipped margins or split rows.
- **Graceful Warnings:** Friendly banners when a schedule is mathematically infeasible or when the AI API experiences high traffic / rate limits.

---

## Tech Stack

- **Backend:** Python, Flask
- **NLP / LLM:** Google Gemini API (`google-genai`)
- **Operations Research:** Google OR-Tools (`cp_model` / CP-SAT)
- **Data & PDF Export:** Pandas, ReportLab
- **Frontend:** HTML5, CSS3, Vanilla JavaScript

---

## Project Structure

```text
ai-shift-scheduler/
├── app.py                  # Flask server, Gemini NLP parsing, OR-Tools solver & ReportLab PDF export
├── templates/
│   └── index.html          # Modern scheduling UI (Roster Grid, Shift Coverage, Fairness Stats)
├── static/
│   └── favicon.svg         # App icon
├── requirements.txt        # Python dependencies
├── .env                    # Local environment variables (not committed)
└── README.md
```

---

## Quick Demo Prompt

Paste the following into the app (or click the built-in preset):

> I have 10 employees: George, Mary, Nicolas, James, Matthew, Olivia, Charlotte, Mark, Sophia, and Evelyn. I need a 7-day schedule with 3 shifts per day: morning, afternoon, and night. Each shift must have exactly 2 employees. Please apply the following constraints. George cannot work on Monday. Mary cannot work at all on Thursday. Evelyn cannot work on Sunday.

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-shift-scheduler.git
   cd ai-shift-scheduler
   ```

2. **Create and activate a virtual environment** *(recommended)*
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Run the application**
   ```bash
   python app.py
   ```
   Open your browser at `http://localhost:5000`.

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
