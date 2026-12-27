"""
Universal AI-Assisted RCA Engine — v2
=====================================
Takes any business dataset (CSV, or Excel with openpyxl installed) and answers:
"My KPI suddenly changed — what drove it?"

Pipeline:
  1. Load data and auto-detect the date column, the KPI column and dimensions
  2. Detect whether the KPI really moved (baseline vs current period,
     with a statistical check, not just a raw % change)
  2b. Detect the DOMAIN of the dataset (aviation, retail, healthcare...)
      from its columns and values, so the human-in-the-loop questions
      are always asked in that domain's language — an airline dataset
      is never asked about stock or shelves (Aman's rule, 9 Dec 2026)
  3. Ask the analyst for business context (human-in-the-loop)
  3b. CROSS-CHECK that context against the data — the engine does not
      blindly trust the human: a claim the data can test is tested, a
      claim it cannot test is labelled human-only and ranked below
      every data-backed finding (Aman's rule, 9 Dec 2026)
  4. Find the drivers: which segments explain the change
     (contribution analysis — each segment's share of the total change)
  5. Check numeric drivers for correlation shifts
  6. Rank root-cause hypotheses and write a report with recommended actions

Run it:
  python rca_engine.py                           -> asks for a file path
  python rca_engine.py your_data.csv             -> runs on that file
  python rca_engine.py --demo                    -> runs on built-in demo data

Outputs (written next to this script):
  rca_report.md      — the full RCA report
  rca_drivers.csv    — the ranked driver table
"""

import sys
import numpy as np
import pandas as pd


class RCAEngine:
    """Root Cause Analysis engine for a single KPI in a tabular dataset."""

    # ------------------------------------------------------------------ setup
    def __init__(self, change_threshold_pct=5.0, z_threshold=1.0):
        self.df = None
        self.currency = None          # set by detect_currency() when evidence exists
        self.question_weight_map = {}    # set by question_weights() before asking
        self.domain = "generic"       # set properly by detect_domain()
        self.date_col = None
        self.kpi_col = None
        self.dimension_cols = []      # text / low-cardinality columns to slice by
        self.numeric_cols = []        # other numeric columns (possible drivers)
        self.context = {}             # business context from the analyst
        self.validations = []         # results of cross-checking that context against the data
        self.anomaly = {}             # anomaly verdict details
        self.drivers = None           # ranked driver table (DataFrame)
        self.correlations = None      # correlation table (DataFrame)
        self.hypotheses = []          # ranked hypotheses with actions
        self.change_threshold_pct = change_threshold_pct
        self.z_threshold = z_threshold

    # ------------------------------------------------------- currency check
    CURRENCY_BY_CODE = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£",
                        "QAR": "QAR ", "AED": "AED ", "SAR": "SAR "}
    CURRENCY_NAME_HINTS = {"qatar": "QAR", "india": "INR", "indian": "INR",
                           "uae": "AED", "emirates": "AED", "dubai": "AED"}

    def detect_currency(self, file_path=""):
        """Detect the currency the KPI is measured in — but only from
        evidence, never by guessing (Aman's point, 9 Dec 2026: the report
        should depict the currency). Sources, in order: a currency column
        in the data itself, a currency code inside a column name
        (revenue_inr, sales_usd), then the dataset's own name. If none of
        them say, the report states plainly that the currency is not in
        the data and shows bare numbers."""
        # 1. A currency column in the data.
        for col in self.df.columns:
            if "curr" in str(col).lower():
                vals = self.df[col].dropna().astype(str).str.upper()
                if len(vals):
                    code = vals.mode().iloc[0].strip()
                    if code in self.CURRENCY_BY_CODE:
                        self.currency = {"code": code, "source": f"the '{col}' column"}
                        return self.currency
        # 2. A currency code inside a column name.
        for col in self.df.columns:
            name = str(col).lower()
            for code in self.CURRENCY_BY_CODE:
                if code.lower() in name:
                    self.currency = {"code": code, "source": f"the column name '{col}'"}
                    return self.currency
        # 3. The dataset's own name.
        fname = str(file_path).lower()
        for hint, code in self.CURRENCY_NAME_HINTS.items():
            if hint in fname:
                self.currency = {"code": code, "source": f"the dataset name '{file_path}'"}
                return self.currency
        self.currency = None
        return None

    def money(self, value):
        """Format a KPI money figure with the detected currency symbol."""
        if self.currency:
            return f"{self.CURRENCY_BY_CODE[self.currency['code']]}{value:,.2f}"
        return f"{value:,.2f}"

    # ------------------------------------------------------------- 1. loading
    def load_data(self, file_path):
        if str(file_path).lower().endswith((".xlsx", ".xls")):
            self.df = pd.read_excel(file_path)
        else:
            self.df = pd.read_csv(file_path)
        self.df = self.df.dropna(how="all")  # drop fully-empty rows
        print(f"\nLoaded {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df

    # -------------------------------------------------- 2. column detection
    def detect_date_column(self):
        # First try: a column whose NAME looks like a date — but avoid false
        # friends like "update" or "candidate" (both contain the word "date").
        bad = ("update", "candidate", "validate")
        for col in self.df.columns:
            name = str(col).lower()
            if any(b in name for b in bad):
                continue
            if any(k in name for k in ("date", "day", "time", "month")):
                try:
                    self.df[col] = pd.to_datetime(self.df[col])
                    self.date_col = col
                    break
                except (ValueError, TypeError):
                    continue
        # Second try: any column that actually parses as dates.
        if self.date_col is None:
            for col in self.df.columns:
                if self.df[col].dtype == "object":
                    try:
                        parsed = pd.to_datetime(self.df[col])
                        if parsed.notna().mean() > 0.9:
                            self.df[col] = parsed
                            self.date_col = col
                            break
                    except (ValueError, TypeError):
                        continue
        if self.date_col is None:
            raise Exception("No date column found")
        print(f"Date column detected: {self.date_col}")

    def detect_kpi(self):
        numeric = self.df.select_dtypes(include=[np.number]).columns.tolist()
        keyword_scores = {
            "revenue": 100, "sales": 100, "profit": 90, "income": 90,
            "amount": 90, "orders": 80, "patients": 80, "visits": 80,
            "transactions": 80, "users": 70, "quantity": 60, "qty": 60,
        }
        scores = {}
        for col in numeric:
            if col == self.date_col:
                continue
            name = str(col).lower()
            score = sum(v for k, v in keyword_scores.items() if k in name)
            if "id" in name:
                score -= 100
            # A column where every value is unique AND the values climb in
            # perfect sequence is almost certainly an ID (order_id, txn_id).
            # A real KPI like revenue is also unique per row — every order
            # has a different amount — but it jumps up and down, so it must
            # NOT be penalised. (Bug found 9 Dec 2026 on 1,000-row
            # order-level data: revenue was penalised to 0 and quantity
            # won the KPI vote by default.)
            if (self.df[col].nunique() == len(self.df)
                    and self.df[col].is_monotonic_increasing):
                score -= 100
            scores[col] = score
        if not scores:
            raise Exception("No numeric KPI column found")
        best = max(scores, key=scores.get)
        if scores[best] <= 0:
            # No keyword matched: fall back to the numeric column with the
            # largest total, and say so honestly instead of guessing silently.
            best = max(scores, key=lambda c: self.df[c].sum())
            print(f"No KPI keyword matched — using largest numeric column: {best}")
        self.kpi_col = best
        print(f"KPI detected: {self.kpi_col}")

    def detect_dimensions(self):
        dims, nums = [], []
        for col in self.df.columns:
            if col in (self.date_col, self.kpi_col):
                continue
            if self.df[col].dtype == "object" or str(self.df[col].dtype) == "category":
                dims.append(col)
            elif pd.api.types.is_numeric_dtype(self.df[col]):
                # A numeric column whose name sounds like a measure (orders,
                # revenue...) is a driver candidate, never a dimension.
                measure_words = ("revenue", "sales", "profit", "income", "amount",
                                 "orders", "patients", "visits", "transactions",
                                 "users", "quantity", "qty")
                if any(w in str(col).lower() for w in measure_words):
                    nums.append(col)
                # A numeric column with few distinct values (e.g. store_id,
                # rating) behaves like a dimension; otherwise it is a
                # possible numeric driver for the correlation check.
                elif self.df[col].nunique() <= 20:
                    dims.append(col)
                else:
                    nums.append(col)
        self.dimension_cols = dims
        self.numeric_cols = nums
        print("Dimensions detected:", dims if dims else "none")
        print("Numeric driver columns:", nums if nums else "none")

    # ------------------------------------------------- 3. anomaly detection
    def split_periods(self, baseline_share=0.8):
        """Split by TIME (unique dates), not by row count, so a period with
        more rows per day cannot distort the comparison."""
        dates = np.sort(self.df[self.date_col].dt.normalize().unique())
        cut = max(1, int(len(dates) * baseline_share))
        cut_date = dates[cut - 1]
        baseline = self.df[self.df[self.date_col].dt.normalize() <= cut_date]
        current = self.df[self.df[self.date_col].dt.normalize() > cut_date]
        return baseline, current

    def detect_anomaly(self):
        baseline_df, current_df = self.split_periods()
        # Work on DAILY totals — the natural rhythm of a business KPI.
        daily_base = baseline_df.groupby(
            baseline_df[self.date_col].dt.normalize())[self.kpi_col].sum()
        daily_curr = current_df.groupby(
            current_df[self.date_col].dt.normalize())[self.kpi_col].sum()

        base_mean, base_std = daily_base.mean(), daily_base.std(ddof=1)
        curr_mean = daily_curr.mean()
        change_pct = (curr_mean - base_mean) / base_mean * 100 if base_mean else 0.0
        # z-score: how many baseline standard deviations the current mean sits
        # away from the baseline mean. Near 0 = normal noise; far = real move.
        z = (curr_mean - base_mean) / base_std if base_std and base_std > 0 else 0.0
        is_anomaly = abs(change_pct) >= self.change_threshold_pct and abs(z) >= self.z_threshold

        # Individual days in the current period beyond baseline mean +/- 2 SD.
        upper, lower = base_mean + 2 * base_std, base_mean - 2 * base_std
        odd_days = daily_curr[(daily_curr > upper) | (daily_curr < lower)]

        self.anomaly = {
            "baseline_mean": float(base_mean), "current_mean": float(curr_mean),
            # Period TOTALS as well as daily averages — an analyst reading
            # the report should see the full size of each period, not just
            # its per-day rate (Aman's point, 9 Dec 2026).
            "baseline_total": float(daily_base.sum()), "current_total": float(daily_curr.sum()),
            "overall_total": float(daily_base.sum() + daily_curr.sum()),
            "change_pct": float(change_pct), "z_score": float(z),
            "is_anomaly": bool(is_anomaly),
            "direction": "drop" if change_pct < 0 else "rise",
            "anomalous_days": len(odd_days),
            "baseline_days": len(daily_base), "current_days": len(daily_curr),
        }
        print("\nKPI ANALYSIS")
        print("-" * 40)
        print(f"Baseline daily average : {base_mean:,.2f}  ({len(daily_base)} days, total {daily_base.sum():,.2f})")
        print(f"Current  daily average : {curr_mean:,.2f}  ({len(daily_curr)} days, total {daily_curr.sum():,.2f})")
        print(f"Change                 : {change_pct:+.2f}%   (z-score {z:+.2f})")
        print(f"Verdict                : {'ANOMALY — worth investigating' if is_anomaly else 'Within normal range'}")
        return baseline_df, current_df

    # --------------------------------- 3b. domain detection (Aman's rule)
    # Aman, 9 Dec 2026: the human-in-the-loop questions must ALWAYS belong
    # to the domain of the dataset in front of the engine. A stock-out
    # question makes sense for a shop and none for an airline. So the
    # engine (1) detects the domain from the dataset's own columns and
    # values, (2) asks that domain's questions, and (3) runs a guard pass:
    # any question containing a concept foreign to the detected domain is
    # dropped and replaced with the domain-neutral version. The right
    # questions get asked no matter what dataset arrives.
    GENERIC_QUESTIONS = {
        "known_change": "Did the business DO anything around when the KPI moved that would NOT appear as a column in this data? (a campaign switched on or off, a price decision, a new product or app release, a policy change)",
        "external_event": "Did anything happen OUTSIDE the business in that period that no dataset would record? (holiday, festival, weather, competitor offer, news)",
        "data_issue": "Do you know of any problem behind the data itself? (app outage, tracking change, delayed data, migration)",
        "focus_segment": "Is there a segment you suspect most? (a region, channel, product — or leave blank)",
    }

    DOMAIN_PROFILES = {
        "aviation": {
            "keywords": ["flight", "route", "fare", "cabin", "airport", "passenger",
                         "airline", "airways", "destination", "origin", "sector"],
            # Concepts that must never appear in questions for this domain.
            "foreign_terms": ["stock", "inventory", "warehouse", "shelf", "patient", "doctor"],
            "questions": {
                "known_change": "Did the airline DO anything around when the KPI moved that would NOT appear as a column in this data? (a route launched or suspended, a schedule change, a fare sale or loyalty offer switched on or off, a new app or website release)",
                "external_event": "Did anything happen OUTSIDE the airline in that period that no dataset would record? (severe weather, an airport strike or closure, a competitor's fare sale, a major event ending, a visa or policy change)",
                "data_issue": "Do you know of any problem behind the data itself? (booking-system outage, app tracking change, delayed feeds from travel agents, a system migration)",
                "focus_segment": "Is there a segment you suspect most? (a route region, a booking channel, a cabin class — or leave blank)",
            },
        },
        "retail_ecommerce": {
            "keywords": ["product", "category", "store", "sku", "stock", "inventory",
                         "basket", "cart", "online", "orders"],
            "foreign_terms": ["flight", "cabin", "airport", "route region", "patient", "doctor"],
            "questions": {
                "known_change": "Did the business DO anything around when the KPI moved that would NOT appear as a column in this data? (a campaign switched on or off, a price or discount decision, a product launched or delisted, a warehouse or stock decision, a new app release)",
                "external_event": "Did anything happen OUTSIDE the business in that period that no dataset would record? (a festival or holiday, weather, a competitor's sale, a marketplace event)",
                "data_issue": "Do you know of any problem behind the data itself? (tracking change, app outage, delayed data, a system migration)",
                "focus_segment": "Is there a segment you suspect most? (a region, a channel, a category — or leave blank)",
            },
        },
        "healthcare": {
            "keywords": ["patient", "clinic", "appointment", "doctor", "treatment",
                         "therapy", "diagnosis", "visit", "hospital", "session"],
            "foreign_terms": ["flight", "cabin", "airport", "stock", "inventory", "shelf"],
            "questions": {
                "known_change": "Did the practice DO anything around when the KPI moved that would NOT appear as a column in this data? (a clinic closed or opened, a doctor joined or left, a health camp ran, a package or pricing change, a new booking system)",
                "external_event": "Did anything happen OUTSIDE the practice in that period that no dataset would record? (a disease outbreak, a seasonal illness wave, a government health-scheme change, a competitor clinic opening)",
                "data_issue": "Do you know of any problem behind the data itself? (appointment-system outage, records migration, delayed entries)",
                "focus_segment": "Is there a segment you suspect most? (a clinic, a treatment type, a doctor — or leave blank)",
            },
        },
    }

    def detect_domain(self):
        """Detect the dataset's domain from its column names (strong signal)
        and its dimension values (weaker signal). Falls back to 'generic'
        when nothing matches — the engine then asks neutral questions
        rather than guessing a domain it cannot support."""
        col_text = " ".join(str(c).lower() for c in self.df.columns)
        val_text = ""
        for col in self.dimension_cols:
            vals = self.df[col].dropna().unique()[:50]
            val_text += " " + " ".join(str(v).lower() for v in vals)
        scores = {}
        for domain, profile in self.DOMAIN_PROFILES.items():
            s = sum(3 for k in profile["keywords"] if k in col_text)
            s += sum(1 for k in profile["keywords"] if k in val_text)
            scores[domain] = s
        best = max(scores, key=scores.get) if scores else "generic"
        self.domain = best if scores.get(best, 0) > 0 else "generic"
        print(f"Domain detected: {self.domain}  (scores: {scores})")
        return self.domain

    def domain_questions(self):
        """The questions for the detected domain, passed through the guard:
        a question that mentions a concept foreign to this domain is
        replaced by the domain-neutral version, so a wrong-domain question
        can never reach the human."""
        if getattr(self, "domain", "generic") == "generic":
            return dict(self.GENERIC_QUESTIONS)
        profile = self.DOMAIN_PROFILES[self.domain]
        questions = dict(profile["questions"])
        for key, q in questions.items():
            if any(term in q.lower() for term in profile["foreign_terms"]):
                print(f"Domain guard: replaced a wrong-domain '{key}' question for {self.domain}.")
                questions[key] = self.GENERIC_QUESTIONS[key]
        return questions

    # --------------------------------- 3b. how much each question matters
    def question_weights(self, baseline_df, current_df):
        """Weight each human-in-the-loop question BEFORE it is asked —
        Aman's rule (9 Dec 2026): the human should see, on the question
        itself, whether it is a high, medium or low impact question, so
        they know how carefully to answer. The weight is computed from
        the data already analysed, never guessed:
        - suspected segment: the top driver's share of the change;
        - known change: the biggest movement in any measurable column;
        - data issue: how much the row volume itself moved;
        - external event: low by design — it leaves no trace in data, so
          it can explain but never outrank a data finding."""
        w = {}
        if self.drivers is not None and not self.drivers.empty:
            top = self.drivers.iloc[0]
            share = abs(float(top["contribution_pct"]))
            level = "high" if share >= 50 else "medium" if share >= 25 else "low"
            w["focus_segment"] = (level,
                f"the top suspect ({top['dimension']} = {top['segment']}) already explains "
                f"{share:.0f}% of the change in the data — naming the right segment matters")
        moves = []
        for col in self.numeric_cols:
            b, c = baseline_df[col].mean(), current_df[col].mean()
            if b:
                moves.append((col, (c - b) / abs(b) * 100))
        if moves:
            col, pct = max(moves, key=lambda t: abs(t[1]))
            level = "high" if abs(pct) >= 25 else "medium" if abs(pct) >= 10 else "low"
            w["known_change"] = (level,
                f"'{col}' moved {pct:+.1f}% between the periods — an answer here is "
                f"checked against a real, measurable change")
        b_days = baseline_df[self.date_col].dt.normalize().nunique()
        c_days = current_df[self.date_col].dt.normalize().nunique()
        b_rows = len(baseline_df) / max(b_days, 1)
        c_rows = len(current_df) / max(c_days, 1)
        diff = abs(c_rows - b_rows) / b_rows * 100 if b_rows else 0.0
        level = "high" if diff >= 10 else "medium" if diff >= 5 else "low"
        w["data_issue"] = (level,
            f"rows per day moved {diff:.1f}% between the periods — if data really is "
            f"missing, every other finding is built on sand")
        w["external_event"] = ("low",
            "this cannot be checked in the data at all — it can explain the story "
            "but never outrank a data finding, so treat it as context")
        self.question_weight_map = w
        return w

    # ------------------------------------------- 4. human-in-the-loop context
    def collect_context(self, context=None, interactive=True):
        """Business context only the analyst knows. Pass a dict to run
        non-interactively, or answer the questions when prompted."""
        # Aman's design rules (9 Dec 2026): never ask the human what the data
        # can answer — the engine checks the data itself. The human is asked
        # ONLY about what no dataset can contain: decisions, events and
        # circumstances that happened off the record — and always in the
        # language of the dataset's own domain (see detect_domain above).
        questions = self.domain_questions()
        if context is not None:
            self.context = {k: str(context.get(k, "")).strip() for k in questions}
        elif interactive:
            print("\nBUSINESS CONTEXT — a few questions only you can answer")
            print("-" * 40)
            for key, q in questions.items():
                if key in self.question_weight_map:
                    level, reason = self.question_weight_map[key]
                    print(f"[{level.upper()}-IMPACT QUESTION] {reason}.")
                    if level == "high":
                        print("Answer carefully — this one carries real weight.")
                self.context[key] = input(q + "\n> ").strip()
        else:
            self.context = {k: "" for k in questions}
        return self.context

    # --------------------------------- 4b. cross-check the human's answers
    # Aman's rule (9 Dec 2026): the engine must NOT blindly trust the
    # human-in-the-loop. If a claim can be tested against the dataset, test
    # it. If it cannot (an event outside the data), accept it as human
    # context only — and rank it below every data-backed finding. Data,
    # maths and logic outrank anyone's say-so, including the analyst's.
    CLAIM_COLUMN_HINTS = {
        "discount": ["discount"], "price": ["price", "amount", "rate"],
        "pricing": ["price", "amount", "rate"],
        "traffic": ["traffic", "visitor", "session", "user"],
        "visitor": ["traffic", "visitor", "session"],
        "footfall": ["footfall", "visitor", "traffic"],
        "order": ["order", "quantity"], "volume": ["order", "quantity", "units"],
        "quantity": ["quantity"], "return": ["return", "refund"],
        "refund": ["return", "refund"], "stock": ["stock", "inventory"],
        "inventory": ["stock", "inventory"], "spend": ["spend", "cost", "ad"],
        "cost": ["cost", "spend"], "conversion": ["conversion"],
        "signup": ["signup", "user"], "signups": ["signup", "user"],
    }

    @staticmethod
    def _norm_words(text):
        """Normalise text into comparable words: lowercase, split on
        anything that is not a letter, and singularise simple plurals
        ('discounts' -> 'discount', 'fares' -> 'fare'). Human answers
        rarely use the dataset's exact wording — matching must compare
        words, not whole strings (fix added 9 Dec 2026 after the claim
        'We increased discounts on fares' failed to find discount_pct
        purely because of the plural 'discounts')."""
        words = []
        for w in "".join(c if c.isalpha() else " " for c in str(text).lower()).split():
            if len(w) > 3 and w.endswith("ies"):
                w = w[:-3] + "y"
            elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
            if len(w) > 2:
                words.append(w)
        return words

    def _claim_columns(self, text):
        """Numeric columns (never the KPI itself, never an ID) whose names
        match words in the analyst's claim, directly or via hints. Matching
        is word-based and plural-insensitive, so 'discounts' finds the
        discount_pct column and 'fares' finds average_fare."""
        words = self._norm_words(text)
        found = []
        for col in self.numeric_cols:
            name = str(col).lower()
            if col == self.kpi_col or "id" in name:
                continue
            col_words = self._norm_words(name)
            for w in words:
                hints = self.CLAIM_COLUMN_HINTS.get(w, [])
                if w in col_words or any(h in col_words for h in hints):
                    found.append(col)
                    break
        return found

    def _impact(self, verdict, share=None, move_pct=None):
        """How much this answer actually matters, in one visible label —
        Aman's request (9 Dec 2026): a verdict alone doesn't tell the
        analyst whether a true answer is the main story or a side note.
        Impact is computed from the data, never from the claim's wording:
        a segment claim is sized by its share of the total change; a
        measurable-column claim by the size of the verified movement; a
        contradicted claim is None (do not act on it); an untestable one
        is Unknown (background context only)."""
        if verdict == "not_supported":
            return "none", "None — the data contradicts this claim; do not act on it"
        if verdict == "uncheckable":
            return "unknown", "Unknown — cannot be measured from this dataset; background context only"
        if share is not None:
            s = abs(share)
            level = "high" if s >= 50 else "medium" if s >= 25 else "low" if s >= 10 else "minimal"
            return level, f"{level.capitalize()} — this accounts for about {share:.0f}% of the total change"
        if move_pct is not None:
            s = abs(move_pct)
            level = "high" if s >= 25 else "medium" if s >= 10 else "low"
            return level, f"{level.capitalize()} — the verified change itself moved {move_pct:+.1f}%"
        return "unknown", "Unknown — impact could not be sized from this dataset"

    def validate_context(self, baseline_df, current_df):
        checks = []
        ctx = self.context or {}

        def add(key, claim, check, finding, verdict, share=None, move_pct=None):
            level, note = self._impact(verdict, share=share, move_pct=move_pct)
            checks.append({"claim_key": key, "claim": claim, "check": check,
                           "finding": finding, "verdict": verdict,
                           "impact": level, "impact_note": note})

        # (a) A claimed business change that names something measurable:
        #     compare that column's average, baseline vs current.
        if ctx.get("known_change"):
            cols = self._claim_columns(ctx["known_change"])
            if cols:
                for col in cols:
                    b, c = baseline_df[col].mean(), current_df[col].mean()
                    pct = (c - b) / b * 100 if b else 0.0
                    finding = (f"'{col}' averaged {b:,.2f} in the baseline and {c:,.2f} "
                               f"in the current period ({pct:+.1f}%).")
                    if abs(pct) >= 5:
                        add("known_change", ctx["known_change"],
                            f"Compared the '{col}' column before vs after", finding, "supported",
                            move_pct=pct)
                    else:
                        add("known_change", ctx["known_change"],
                            f"Compared the '{col}' column before vs after",
                            finding + " That is barely any movement — the data does not back this claim.",
                            "not_supported")
            else:
                add("known_change", ctx["known_change"],
                    "Looked for a data column this claim could be tested against",
                    "No column in this dataset can confirm or deny it. Treated as human "
                    "context only, and ranked below every data-backed finding.",
                    "uncheckable")

        # (b) A claimed data/system issue: row volume per day is the first
        #     thing missing data would show up in.
        if ctx.get("data_issue"):
            b_days = baseline_df[self.date_col].dt.normalize().nunique()
            c_days = current_df[self.date_col].dt.normalize().nunique()
            b_rows, c_rows = len(baseline_df) / max(b_days, 1), len(current_df) / max(c_days, 1)
            finding = (f"Rows per day: {b_rows:,.1f} in the baseline vs {c_rows:,.1f} "
                       f"in the current period.")
            rows_pct = (c_rows - b_rows) / b_rows * 100 if b_rows else 0.0
            if c_rows < 0.9 * b_rows:
                add("data_issue", ctx["data_issue"], "Compared rows per day before vs after",
                    finding + " Row volume really did fall — missing data is a live possibility.",
                    "supported", move_pct=rows_pct)
            else:
                add("data_issue", ctx["data_issue"], "Compared rows per day before vs after",
                    finding + " Row volume is in line with the baseline — the data looks complete.",
                    "not_supported")

        # (c) A suspected segment: the driver table either backs it or not.
        #     Matching is word-based, not exact-string: the human may type
        #     "the mobile app channel", "app", or "Europe region" — all must
        #     find the segment they mean (fix added 9 Dec 2026).
        if ctx.get("focus_segment") and self.drivers is not None and not self.drivers.empty:
            focus = ctx["focus_segment"].strip().lower()
            match = self.drivers[self.drivers["segment"].str.lower() == focus]
            if match.empty:  # allow partial mentions, e.g. "the app" -> "Mobile App"
                match = self.drivers[self.drivers["segment"].str.lower().str.contains(focus, regex=False)]
            if match.empty:  # word-overlap, either direction: shared real words win
                focus_words = set(self._norm_words(focus)) - {"the", "a", "an", "region", "channel", "segment"}
                best_row, best_score = None, 0
                for _, row in self.drivers.iterrows():
                    seg_words = set(self._norm_words(row["segment"]))
                    score = len(focus_words & seg_words)
                    if score > best_score:
                        best_row, best_score = row, score
                if best_row is not None:
                    match = self.drivers[(self.drivers["segment"] == best_row["segment"])
                                         & (self.drivers["dimension"] == best_row["dimension"])]
            if not match.empty:
                r = match.iloc[0]
                contrib = abs(r["contribution_pct"])
                finding = (f"{r['dimension']} = {r['segment']} explains {r['contribution_pct']:.0f}% "
                           f"of the total change (daily average {r['baseline_daily_avg']:,.0f} -> "
                           f"{r['current_daily_avg']:,.0f}).")
                verdict = "supported" if contrib >= 25 else ("weak" if contrib >= 10 else "not_supported")
                add("focus_segment", ctx["focus_segment"],
                    "Checked the suspected segment in the driver table", finding, verdict,
                    share=float(r["contribution_pct"]))
            else:
                available = ", ".join(sorted(self.drivers["segment"].astype(str).unique()))
                add("focus_segment", ctx["focus_segment"],
                    "Looked for the suspected segment in the driver table",
                    f"No segment matching '{ctx['focus_segment']}' exists in the data. "
                    f"The segments that do exist are: {available}.",
                    "not_supported")

        # (d) External events leave no trace in a dataset — by design this
        #     is the one kind of claim the engine must take on trust, and it
        #     says so openly instead of pretending it verified anything.
        if ctx.get("external_event"):
            add("external_event", ctx["external_event"],
                "No check is possible — events outside the business leave no trace in this data",
                "Accepted as human context only. It can explain, but it can never outrank "
                "a finding the data itself supports.", "uncheckable")

        self.validations = checks
        if checks:
            print("\nCONTEXT CHECKS — the engine questions the human too")
            print("-" * 40)
            for v in checks:
                label = {"supported": "SUPPORTED BY DATA", "weak": "PARTLY SUPPORTED",
                         "not_supported": "NOT SUPPORTED BY DATA",
                         "uncheckable": "CANNOT BE CHECKED IN DATA"}[v["verdict"]]
                print(f"[{label} · IMPACT: {v['impact'].upper()}] {v['claim']}")
                print(f"    {v['finding']}")
                print(f"    Impact: {v['impact_note']}")
        return checks

    def validation_for(self, key):
        for v in self.validations:
            if v["claim_key"] == key:
                return v
        return None

    # ------------------------------------------------------- 5. driver hunt
    def driver_analysis(self, baseline_df, current_df):
        """Contribution analysis on DAILY AVERAGES (the two periods have
        different lengths, so raw totals are not comparable). For every
        segment of every dimension:
        contribution = (segment's change in daily average) /
                       (overall change in daily average).
        This answers 'which segments explain the move' — a big segment with a
        modest % change correctly outranks a tiny segment with a wild one."""
        base_days = baseline_df[self.date_col].dt.normalize().nunique()
        curr_days = current_df[self.date_col].dt.normalize().nunique()
        overall_delta = (current_df[self.kpi_col].sum() / curr_days
                         - baseline_df[self.kpi_col].sum() / base_days)
        rows = []
        for dim in self.dimension_cols:
            base = baseline_df.groupby(dim)[self.kpi_col].sum() / base_days
            curr = current_df.groupby(dim)[self.kpi_col].sum() / curr_days
            for seg in set(base.index) | set(curr.index):
                b, c = float(base.get(seg, 0)), float(curr.get(seg, 0))
                delta = c - b
                rows.append({
                    "dimension": dim, "segment": str(seg),
                    "baseline_daily_avg": b, "current_daily_avg": c,
                    "change": delta,
                    "segment_change_pct": (delta / b * 100) if b else np.nan,
                    "contribution_pct": (delta / overall_delta * 100) if overall_delta else 0.0,
                })
        drivers = pd.DataFrame(rows)
        if not drivers.empty:
            # Rank by how much of the overall move each segment explains,
            # in the direction the KPI actually moved.
            drivers = drivers.reindex(
                drivers["contribution_pct"].abs().sort_values(ascending=False).index)
        self.drivers = drivers
        print("\nTOP DRIVERS (share of the total change explained)")
        print("-" * 40)
        if drivers.empty:
            print("No dimensions available to analyse.")
        else:
            top = drivers.head(10)[["dimension", "segment", "change", "segment_change_pct", "contribution_pct"]]
            print(top.to_string(index=False))
        return drivers

    def correlation_analysis(self):
        """For each other numeric column: how strongly did it move WITH the
        KPI day by day, in the baseline vs the current period? A correlation
        that appears, disappears or flips is a clue — never proof of cause."""
        daily = self.df.groupby(self.df[self.date_col].dt.normalize()).sum(numeric_only=True)
        base_dates = np.sort(self.df[self.date_col].dt.normalize().unique())
        cut_date = base_dates[max(1, int(len(base_dates) * 0.8)) - 1]
        rows = []
        for col in self.numeric_cols:
            if col not in daily.columns:
                continue
            b = daily.loc[daily.index <= cut_date]
            c = daily.loc[daily.index > cut_date]
            rows.append({
                "column": col,
                "corr_baseline": b[col].corr(b[self.kpi_col]) if len(b) > 2 else np.nan,
                "corr_current": c[col].corr(c[self.kpi_col]) if len(c) > 2 else np.nan,
                "corr_overall": daily[col].corr(daily[self.kpi_col]),
            })
        self.correlations = pd.DataFrame(rows)
        if self.correlations is not None and not self.correlations.empty:
            print("\nCORRELATIONS WITH KPI (daily)")
            print("-" * 40)
            print(self.correlations.round(2).to_string(index=False))
        return self.correlations

    # ------------------------------------------------- 6. ranked hypotheses
    def build_hypotheses(self):
        hyps = []
        a = self.anomaly
        if self.drivers is not None and not self.drivers.empty:
            for _, r in self.drivers.head(3).iterrows():
                if abs(r["contribution_pct"]) >= 10:
                    hyps.append({
                        "hypothesis": f"The {a['direction']} is concentrated in {r['dimension']} = {r['segment']}, "
                                      f"which alone explains {r['contribution_pct']:.0f}% of the total change.",
                        "evidence": f"Segment daily average moved {r['baseline_daily_avg']:,.0f} -> {r['current_daily_avg']:,.0f} "
                                    f"({r['segment_change_pct']:+.1f}%).",
                        "action": f"Investigate what changed for {r['dimension']} = {r['segment']} in the current "
                                  f"period (pricing, stock, campaigns, service issues) before looking elsewhere.",
                        "confidence": min(95, int(abs(r["contribution_pct"]))),
                    })
        ctx = self.context or {}
        if ctx.get("known_change"):
            # The human's claim is ranked by what the data said about it:
            # backed by the data -> promoted; contradicted -> demoted;
            # untestable -> sits below every data-backed finding.
            v = self.validation_for("known_change")
            if v and v["verdict"] == "supported":
                # Aman's rule (9 Dec 2026): a human answer the data CONFIRMS
                # earns its place inside the recommendations, with the
                # verified numbers attached — not as a footnote.
                conf, ev = 75, f"Analyst context, CHECKED against the data: {v['finding']}"
                act = (f"Carry this verified change into the action plan: {v['finding']} "
                       f"Check whether it was applied to the top driver segment first, and "
                       f"whether the KPI moved from the date it started.")
            elif v and v["verdict"] == "not_supported":
                conf, ev = 35, (f"Analyst context, but the data does NOT back it: {v['finding']} "
                                f"Treat this claim with caution.")
                act = ("Do NOT build the plan on this claim — the data contradicts it. "
                       "Go back to the analyst and establish what actually changed.")
            else:
                conf, ev = 50, ("Analyst context that this dataset cannot check; ranked below "
                                "data-backed findings by design.")
                act = ("Quantify the change's start date against the daily KPI series — the move "
                       "should begin on or just after that date if this is the cause.")
            hyps.append({
                "hypothesis": f"A known business change lines up with the move: {ctx['known_change']}",
                "evidence": ev,
                "action": act,
                "confidence": conf,
            })
        if ctx.get("data_issue"):
            v = self.validation_for("data_issue")
            if v and v["verdict"] == "supported":
                conf, ev = 70, f"Analyst context, CHECKED against the data: {v['finding']}"
            elif v and v["verdict"] == "not_supported":
                conf, ev = 40, (f"Analyst context, but the data does NOT back it: {v['finding']}")
            else:
                conf, ev = 55, "Analyst-provided context (human-in-the-loop)."
            hyps.append({
                "hypothesis": f"Part or all of the move may be a data artefact: {ctx['data_issue']}",
                "evidence": ev,
                "action": "Verify row counts and totals against the source system for the current period before drawing business conclusions.",
                "confidence": conf,
            })
        if ctx.get("external_event"):
            hyps.append({
                "hypothesis": f"An external event may explain part of the move: {ctx['external_event']}",
                "evidence": "Analyst-provided context (human-in-the-loop).",
                "action": "Compare with the same period last year / the event window in previous years to size the event's normal effect.",
                "confidence": 45,
            })
        if self.correlations is not None and not self.correlations.empty:
            strong = self.correlations[self.correlations["corr_current"].abs() >= 0.7]
            for _, r in strong.head(2).iterrows():
                hyps.append({
                    "hypothesis": f"'{r['column']}' moved closely with the KPI in the current period (r = {r['corr_current']:.2f}).",
                    "evidence": f"Baseline correlation was {r['corr_baseline']:.2f}; overall {r['corr_overall']:.2f}. Correlation is a clue, not proof of cause.",
                    "action": f"Check whether '{r['column']}' is a cause, an effect, or shares a common driver with the KPI.",
                    "confidence": 40,
                })
        if not hyps:
            hyps.append({
                "hypothesis": "No single segment or known factor explains the move — it is spread thinly, which usually means a broad cause (market, seasonality) or a data issue.",
                "evidence": "Driver analysis found no segment explaining 10%+ of the change.",
                "action": "Check data completeness first, then compare against the same period last year.",
                "confidence": 30,
            })
        hyps.sort(key=lambda h: -h["confidence"])
        self.hypotheses = hyps
        return hyps

    # ------------------------------------------------------------ 7. report
    def generate_report(self, report_path="rca_report.md", drivers_path="rca_drivers.csv"):
        a = self.anomaly
        lines = []
        lines.append("# RCA Report — " + str(self.kpi_col))
        lines.append("")
        lines.append("## 1. What happened")
        if self.currency:
            lines.append(f"- Currency: **{self.currency['code']}** (detected from {self.currency['source']})")
        else:
            lines.append("- Currency: not stated anywhere in this dataset — figures are shown without a symbol rather than guessing one")
        lines.append(f"- Baseline daily average: **{self.money(a['baseline_mean'])}** over {a['baseline_days']} days")
        lines.append(f"- Baseline total: **{self.money(a['baseline_total'])}** over {a['baseline_days']} days")
        lines.append(f"- Current daily average: **{self.money(a['current_mean'])}** over {a['current_days']} days")
        lines.append(f"- Current total: **{self.money(a['current_total'])}** over {a['current_days']} days")
        lines.append(f"- Overall total (whole period): **{self.money(a['overall_total'])}** over {a['baseline_days'] + a['current_days']} days")
        lines.append(f"- Change: **{a['change_pct']:+.2f}%** (z-score {a['z_score']:+.2f})")
        lines.append(f"- Verdict: **{'ANOMALY' if a['is_anomaly'] else 'Within normal range'}** — "
                     f"{a['anomalous_days']} individual day(s) in the current period sat outside the baseline's normal band.")
        lines.append("")
        lines.append("## 2. Business context (from the analyst)")
        ctx = self.context or {}
        qw = self.question_weight_map or {}
        for key, label in (("known_change", "Known change"), ("external_event", "External event"),
                           ("data_issue", "Data/system issue"), ("focus_segment", "Suspected segment")):
            lines.append(f"- {label}: {ctx.get(key) or '—'}")
            if key in qw:
                level, reason = qw[key]
                lines.append(f"  - Question weight when asked: **{level.upper()}** — {reason}")
        lines.append("")
        lines.append("## 3. Context checks — the engine questions the human too")
        lines.append("The analyst's answers are never taken on trust. Every claim the data "
                     "can test is tested; every claim it cannot test is labelled and ranked "
                     "below the data-backed findings.")
        if self.validations:
            labels = {"supported": "SUPPORTED BY DATA", "weak": "PARTLY SUPPORTED",
                      "not_supported": "NOT SUPPORTED BY DATA",
                      "uncheckable": "CANNOT BE CHECKED IN DATA"}
            for v in self.validations:
                lines.append(f"- **[{labels[v['verdict']]} · IMPACT: {v['impact'].upper()}] {v['claim']}**")
                lines.append(f"  - Checked: {v['check']}")
                lines.append(f"  - Found: {v['finding']}")
                lines.append(f"  - Impact: {v['impact_note']}")
        else:
            lines.append("- No context was provided, so there was nothing to check.")
        lines.append("")
        lines.append("## 4. Top drivers (contribution analysis)")
        if self.drivers is not None and not self.drivers.empty:
            lines.append("| Dimension | Segment | Baseline daily avg | Current daily avg | Change per day | Segment change | Share of total change |")
            lines.append("|---|---|---|---|---|---|---|")
            for _, r in self.drivers.head(10).iterrows():
                lines.append(f"| {r['dimension']} | {r['segment']} | {self.money(r['baseline_daily_avg'])} | "
                             f"{self.money(r['current_daily_avg'])} | {self.money(r['change'])} | "
                             f"{r['segment_change_pct']:+.1f}% | {r['contribution_pct']:.0f}% |")
            self.drivers.to_csv(drivers_path, index=False)
        else:
            lines.append("No dimensions were available to analyse.")
        lines.append("")
        lines.append("## 5. Ranked hypotheses and recommended actions")
        for i, h in enumerate(self.hypotheses, 1):
            lines.append(f"### Hypothesis {i} (confidence {h['confidence']}%) — {h['hypothesis']}")
            lines.append(f"- Evidence: {h['evidence']}")
            lines.append(f"- Recommended action: {h['action']}")
            lines.append("")
        lines.append("## 6. Honest limits of this analysis")
        lines.append("- The ranking order is deliberate: findings the data supports come first, the analyst's checked claims next, and untestable human context last. Nothing outranks the maths.")
        lines.append("- Contribution shows WHERE the change sits, not WHY it happened — the 'why' needs the checks in the actions above.")
        lines.append("- Correlation is reported as a clue only; it never proves causation.")
        lines.append("- The baseline/current split is the first 80% / last 20% of the period by date; unusual seasonality inside the baseline can distort the verdict.")
        report = "\n".join(lines)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport written to {report_path}")
        if self.drivers is not None and not self.drivers.empty:
            print(f"Driver table written to {drivers_path}")
        return report

    # ------------------------------------------------------------------ run
    def run(self, file_path, context=None, interactive=True):
        self.load_data(file_path)
        self.detect_date_column()
        self.detect_kpi()
        self.detect_dimensions()
        self.detect_domain()
        self.detect_currency(file_path)
        if self.currency:
            print(f"Currency detected: {self.currency['code']} (from {self.currency['source']})")
        else:
            print("Currency: not stated in this dataset — figures will show without a symbol")
        baseline_df, current_df = self.detect_anomaly()
        self.driver_analysis(baseline_df, current_df)
        self.question_weights(baseline_df, current_df)
        self.collect_context(context=context, interactive=interactive)
        self.correlation_analysis()
        self.validate_context(baseline_df, current_df)
        self.build_hypotheses()
        return self.generate_report()


# --------------------------------------------------------------------- demo
def make_demo_data(path="demo_sales.csv"):
    """Demo dataset with a planted story: in the last 12 days, revenue drops
    sharply — driven almost entirely by the North region's Online channel."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-09-01", periods=60, freq="D")
    rows = []
    for d in dates:
        for region in ["North", "South", "East", "West"]:
            for channel in ["Online", "Store"]:
                base = 1000 if channel == "Online" else 700
                value = rng.normal(base, 90)
                if d >= dates[-12] and region == "North" and channel == "Online":
                    value *= 0.45          # the planted drop
                rows.append({"date": d, "region": region, "channel": channel,
                             "revenue": round(max(value, 0), 2),
                             "orders": int(max(value, 0) / 50)})
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Demo data written to {path}")
    return path


if __name__ == "__main__":
    print("\nUNIVERSAL RCA ENGINE — v2")
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        path = make_demo_data()
        demo_context = {
            "known_change": "North region warehouse had stock issues in the last two weeks",
            "external_event": "",
            "data_issue": "",
            "focus_segment": "North",
        }
        RCAEngine().run(path, context=demo_context, interactive=False)
    elif args:
        RCAEngine().run(args[0])
    else:
        RCAEngine().run(input("\nEnter dataset path: "))
