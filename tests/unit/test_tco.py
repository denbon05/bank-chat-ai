"""The cost of cloud, local and hybrid setups and the break-even volume."""
import re
import sys

import pytest

from core import config
from scripts import tco

OWN_HARDWARE_INPUTS = {"hardware_cost": 120000, "amort_years": 4, "rent_monthly": 0,
                       "power_w": 400, "kwh_price": 5, "staff_monthly": 0}


@pytest.mark.parametrize(("fixed_inputs", "expected_fixed_monthly"), [
    # 120000 / 48 months + 0.4 kW × 720 h × 5 RUB.
    (OWN_HARDWARE_INPUTS, 3940),
    # Rent replaces the hardware's amortization.
    ({**OWN_HARDWARE_INPUTS, "rent_monthly": 25000}, 26440),
    # Staff is paid every month, whatever the volume.
    ({**OWN_HARDWARE_INPUTS, "staff_monthly": 24400}, 28340),
])
def test_local_fixed_monthly(fixed_inputs: dict, expected_fixed_monthly: float) -> None:
    """The fixed cost is hardware or rent, power for the whole month, and staff."""
    assert tco.calculate_local_fixed_monthly(**fixed_inputs) == pytest.approx(expected_fixed_monthly)


@pytest.mark.parametrize(("cloud_rub_per_1m", "expected_total_by_setup", "expected_break_even"), [
    # 40000 dialogs × 4000 tokens = 160M tokens a month.
    (84, {"cloud": 13440, "local": 4260, "hybrid": 3152 + 160 * (0.8 * 2 + 0.2 * 84)}, 3940 / 0.328),
    # The cloud costs less per token than the local stack: local never pays off.
    (1, {"cloud": 160, "local": 4260, "hybrid": 3152 + 160 * (0.8 * 2 + 0.2 * 1)}, None),
])
def test_cost_by_setup_and_break_even(cloud_rub_per_1m: float, expected_total_by_setup: dict,
                                      expected_break_even: float | None) -> None:
    """Each setup's monthly total, and the volume from which the local stack is cheaper."""
    cost_by_setup = tco.calculate_cost_by_setup(
        dialogs_per_month=40000, tokens_per_dialog=4000, local_fixed_monthly=3940,
        local_rub_per_1m=2, cloud_rub_per_1m=cloud_rub_per_1m, local_share=0.8)
    total_by_setup = {setup: cost["total"] for setup, cost in cost_by_setup.items()}
    assert total_by_setup == pytest.approx(expected_total_by_setup)

    break_even = tco.find_break_even_dialogs(
        tokens_per_dialog=4000, local_fixed_monthly=3940, local_rub_per_1m=2,
        cloud_rub_per_1m=cloud_rub_per_1m)
    assert break_even == pytest.approx(expected_break_even)


def test_report_shows_the_costs_of_the_given_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints a setup's fixed, variable and total cost and the break-even volume."""
    # .env may hold other prices.
    monkeypatch.setattr(config, "LLM_CLOUD_PRICE_IN_RUB_PER_1M", 60)
    monkeypatch.setattr(config, "LLM_CLOUD_PRICE_OUT_RUB_PER_1M", 180)
    flags = ("--hardware-cost 120000 --amort-years 4 --power-w 400 --kwh-price 5 "
             "--dialogs-per-month 40000 --tokens-per-call 1000 --calls-per-dialog 4 "
             "--local-rub-per-1m 2")
    monkeypatch.setattr(sys, "argv", ["tco", *flags.split()])
    tco.main()
    report = capsys.readouterr().out
    # 80% of the tokens at 60 RUB and 20% at 180 make 84 RUB per 1M in the cloud.
    assert re.search(r"cloud +\| +0 \| +13440 \| +13440 ", report)
    assert re.search(r"local +\| +3940 \| +320 \| +4260 ", report)
    assert "break-even: 12012 dialogs a month" in report
