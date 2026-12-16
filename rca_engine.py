import pandas as pd


class RCAEngine:

    def __init__(self):
        self.df = None
        self.date_col = None
        self.kpi_col = None
        self.dimension_cols = []

    def load_data(self, file_path):

        self.df = pd.read_csv(file_path)

        print(f"\nLoaded {len(self.df)} rows")

    def detect_date_column(self):

        for col in self.df.columns:

            lower = col.lower()

            if "date" in lower:
                self.date_col = col
                break

        if self.date_col:

            self.df[self.date_col] = pd.to_datetime(
                self.df[self.date_col]
            )

            print(
                f"Date column detected: {self.date_col}"
            )

        else:
            raise Exception(
                "No date column found"
            )

    def detect_kpi(self):

        numeric_cols = self.df.select_dtypes(
            include=["int64", "float64"]
        ).columns

        keyword_scores = {
            "revenue": 100,
            "sales": 100,
            "profit": 90,
            "income": 90,
            "amount": 90,
            "orders": 80,
            "patients": 80,
            "visits": 80,
            "transactions": 80
        }

        scores = {}

        for col in numeric_cols:

            score = 0

            name = col.lower()

            for keyword, value in keyword_scores.items():

                if keyword in name:
                    score += value

            if "id" in name:
                score -= 100

            scores[col] = score

        if not scores:
            raise Exception(
                "No numeric KPI found"
            )

        self.kpi_col = max(
            scores,
            key=scores.get
        )

        print(
            f"KPI detected: {self.kpi_col}"
        )

    def detect_dimensions(self):

        dimensions = []

        for col in self.df.columns:

            if col == self.date_col:
                continue

            if col == self.kpi_col:
                continue

            if self.df[col].dtype == "object":

                dimensions.append(col)

        self.dimension_cols = dimensions

        print(
            "\nDimensions detected:"
        )

        for d in dimensions:
            print(f" - {d}")

    def split_periods(self):

        self.df = self.df.sort_values(
            self.date_col
        )

        split = int(
            len(self.df) * 0.8
        )

        baseline = self.df.iloc[:split]

        current = self.df.iloc[split:]

        return baseline, current

    def detect_anomaly(self):

        baseline_df, current_df = (
            self.split_periods()
        )

        baseline_mean = (
            baseline_df[self.kpi_col].mean()
        )

        current_mean = (
            current_df[self.kpi_col].mean()
        )

        change = (
            (current_mean - baseline_mean)
            /
            baseline_mean
        ) * 100

        print("\nKPI ANALYSIS")
        print("-" * 30)

        print(
            f"Baseline : {baseline_mean:.2f}"
        )

        print(
            f"Current  : {current_mean:.2f}"
        )

        print(
            f"Change   : {change:.2f}%"
        )

        return (
            baseline_df,
            current_df,
            change
        )

    def root_cause_analysis(self):

        baseline_df, current_df, _ = (
            self.detect_anomaly()
        )

        findings = []

        for dim in self.dimension_cols:

            base = (
                baseline_df
                .groupby(dim)[self.kpi_col]
                .mean()
            )

            curr = (
                current_df
                .groupby(dim)[self.kpi_col]
                .mean()
            )

            segments = set(
                list(base.index)
                +
                list(curr.index)
            )

            for seg in segments:

                before = base.get(seg, 0)

                after = curr.get(seg, 0)

                impact = after - before

                findings.append({
                    "dimension": dim,
                    "segment": seg,
                    "impact": impact
                })

        rca = pd.DataFrame(findings)

        rca = rca.sort_values(
            "impact"
        )

        print("\nTOP ROOT CAUSES")
        print("-" * 30)

        print(
            rca.head(10)
        )

        return rca

    def run(self, file_path):

        self.load_data(file_path)

        self.detect_date_column()

        self.detect_kpi()

        self.detect_dimensions()

        self.root_cause_analysis()


if __name__ == "__main__":

    print(
        "\nUNIVERSAL RCA ENGINE"
    )

    file_path = input(
        "\nEnter dataset path: "
    )

    engine = RCAEngine()

    engine.run(file_path)
    