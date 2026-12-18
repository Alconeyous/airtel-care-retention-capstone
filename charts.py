import matplotlib.pyplot as plt
import pandas as pd


def resolution_hours_distribution(tickets):
    resolution_hours = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce",
    ).dropna()
    figure, axis = plt.subplots()
    axis.hist(resolution_hours, bins=30)
    axis.set_title("Resolution Hours Distribution")
    axis.set_xlabel("Resolution hours")
    axis.set_ylabel("Ticket count")
    figure.tight_layout()
    return figure, axis


def monthly_usage_trend(usage):
    monthly = (
        usage.assign(
            data_gb=pd.to_numeric(
                usage["data_gb"],
                errors="coerce",
            )
        )
        .groupby("month", as_index=False)["data_gb"]
        .mean()
        .sort_values("month")
    )
    figure, axis = plt.subplots()
    axis.plot(
        monthly["month"],
        monthly["data_gb"],
        marker="o",
    )
    axis.set_title("Average Monthly Usage")
    axis.set_xlabel("Month")
    axis.set_ylabel("Average data GB")
    figure.tight_layout()
    return figure, axis


def resolution_hours_by_city(closed_tickets):
    cities = sorted(closed_tickets["city"].dropna().unique())
    groups = [
        pd.to_numeric(
            closed_tickets.loc[
                closed_tickets["city"] == city,
                "res_hrs",
            ],
            errors="coerce",
        ).dropna()
        for city in cities
    ]
    figure, axis = plt.subplots()
    axis.boxplot(groups, tick_labels=cities)
    axis.set_title("Resolution Hours by City")
    axis.set_xlabel("City")
    axis.set_ylabel("Resolution hours")
    figure.tight_layout()
    return figure, axis
