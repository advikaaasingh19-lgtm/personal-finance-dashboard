
import numpy as np
import pandas as pd


def demo_data(end_date=None) -> pd.DataFrame:
    """
    Generate reproducible synthetic financial transactions.

    Uses the same data-generation logic as the original
    demo_data() function in finance_app.py.
    """
    rng = np.random.default_rng(42)

    merchants = {
        "Swiggy Order": (150, 600),
        "Zomato Order": (150, 700),
        "Uber Ride": (100, 500),
        "Amazon Purchase": (300, 3000),
        "Netflix": (649, 649),
        "Reliance Fresh": (400, 2500),
        "Electricity Bill": (900, 2200),
        "Gym Membership": (1500, 1500),
        "Starbucks": (250, 600),
    }

    # A fixed end_date makes the data identical on every run
    # (used by the evaluation). The app uses today's date.
    end = (
        pd.Timestamp(end_date).normalize()
        if end_date
        else pd.Timestamp.today().normalize()
    )

    dates = pd.date_range(end=end, periods=180)

    rows = []

    for d in dates:

        for _ in range(rng.integers(0, 3)):
            name = rng.choice(list(merchants))
            lo, hi = merchants[name]

            rows.append([
                d,
                name,
                round(float(rng.uniform(lo, hi)), 2),
                "Debit"
            ])

        if d.day == 1:
            rows.append([
                d,
                "Salary Credit",
                85000.0,
                "Credit"
            ])

        if d.day == 15:
            rows.append([
                d,
                "Freelance Payment",
                float(rng.integers(5000, 20000)),
                "Credit"
            ])

    return pd.DataFrame(
        rows,
        columns=[
            "Date",
            "Details",
            "Amount",
            "Debit/Credit"
        ]
    )
