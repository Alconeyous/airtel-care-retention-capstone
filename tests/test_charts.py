import pandas as pd

from charts import (
    monthly_usage_trend,
    resolution_hours_by_city,
    resolution_hours_distribution,
)


def test_resolution_hours_distribution_returns_figure_and_axis():
    tickets = pd.DataFrame(
        {"resolution_hours": ["12", "24", "", "30"]}
    )

    figure, axis = resolution_hours_distribution(tickets)

    assert figure is not None
    assert axis is not None
    assert axis.get_xlabel() == "Resolution hours"


def test_monthly_usage_trend_returns_figure_and_axis():
    usage = pd.DataFrame(
        {
            "month": ["2026-09", "2026-10", "2026-09"],
            "data_gb": [10, 20, 30],
        }
    )

    figure, axis = monthly_usage_trend(usage)

    assert figure is not None
    assert axis is not None
    assert axis.get_xlabel() == "Month"


def test_resolution_hours_by_city_returns_figure_and_axis():
    tickets = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Pune"],
            "res_hrs": [10.0, 20.0, 15.0],
        }
    )

    figure, axis = resolution_hours_by_city(tickets)

    assert figure is not None
    assert axis is not None
    assert axis.get_xlabel() == "City"
