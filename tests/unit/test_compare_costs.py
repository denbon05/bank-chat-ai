"""The cost of the cloud, of local hardware and of both, and the break-even volume."""
import re
import sys

import pytest

from core import config
from scripts import compare_costs


def test_local_fixed_monthly() -> None:
    """The fixed cost is the hardware's monthly part, idle power for the whole month, and staff."""
    # 1200 / 48 months + 0.01 kW × 720 h × 0.25 USD + 100 of staff.
    assert compare_costs.calculate_local_fixed_monthly(
        hardware_cost=1200, amort_years=4, power_w=10, kwh_price=0.25, staff_monthly=100,
    ) == pytest.approx(25 + 1.8 + 100)


@pytest.mark.parametrize(("cloud_cost_per_dialog", "expected_total_by_setup", "expected_break_even"), [
    # The setup with both pays for the whole machine, and for the cloud in a fifth of the tokens.
    (0.006, {"cloud": 60, "local": 25 + 10, "both": 25 + 10000 * (0.8 * 0.001 + 0.2 * 0.006)}, 5000),
    # The cloud costs less per dialog than the local power: local never pays off.
    (0.0005, {"cloud": 5, "local": 25 + 10, "both": 25 + 10000 * (0.8 * 0.001 + 0.2 * 0.0005)}, None),
])
def test_cost_by_setup_and_break_even(cloud_cost_per_dialog: float, expected_total_by_setup: dict,
                                      expected_break_even: float | None) -> None:
    """Each setup's monthly total, and the volume from which the local stack is cheaper."""
    cost_by_setup = compare_costs.calculate_cost_by_setup(
        dialogs_per_month=10000, local_fixed_monthly=25, cloud_cost_per_dialog=cloud_cost_per_dialog,
        local_cost_per_dialog=0.001, local_share=0.8)
    total_by_setup = {setup: cost["total"] for setup, cost in cost_by_setup.items()}
    assert total_by_setup == pytest.approx(expected_total_by_setup)

    break_even = compare_costs.find_break_even_dialogs(
        local_fixed_monthly=25, cloud_cost_per_dialog=cloud_cost_per_dialog, local_cost_per_dialog=0.001)
    assert break_even == pytest.approx(expected_break_even)


def test_report_shows_the_costs_of_the_given_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints a setup's fixed, variable and total cost and the break-even volume."""
    # .env may hold other prices.
    monkeypatch.setattr(config, "LLM_CLOUD_PRICE_IN_USD_PER_1M", 0.5)
    monkeypatch.setattr(config, "LLM_CLOUD_PRICE_OUT_USD_PER_1M", 2)
    monkeypatch.setattr(config, "LLM_LOCAL_PRICE_USD_PER_1M", 0.1)
    flags = ("--hardware-cost 1200 --amort-years 4 --power-w 0 --dialogs-per-month 10000 "
             "--input-tokens 8000 --output-tokens 2000")
    monkeypatch.setattr(sys, "argv", ["compare_costs", *flags.split()])
    compare_costs.main()
    report = capsys.readouterr().out
    # 8000 tokens at 0.5 and 2000 at 2 make 0.008 USD in the cloud, 10000 at 0.1 make 0.001 locally.
    assert re.search(r"cloud +\| +0.00 \| +80.00 \| +80.00 ", report)
    assert re.search(r"local +\| +25.00 \| +10.00 \| +35.00 ", report)
    assert "break-even: 3571 dialogs a month" in report
