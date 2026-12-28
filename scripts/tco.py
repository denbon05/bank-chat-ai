"""Total cost of ownership (TCO) of the chat in the cloud, on local hardware and as a hybrid of both."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.markdown_table import format_markdown_table
from scripts.metrics_report import calculate_tokens_cost

HOURS_PER_MONTH = 24 * 30


def calculate_local_fixed_monthly(*, hardware_cost: float, amort_years: float, power_w: float,
                                  kwh_price: float, staff_monthly: float) -> float:
    """The local stack's cost a month at any volume: hardware, idle power all month, staff."""
    hardware_monthly = hardware_cost / (amort_years * 12)
    electricity_monthly = power_w / 1000 * HOURS_PER_MONTH * kwh_price
    return hardware_monthly + electricity_monthly + staff_monthly


def calculate_cost_by_setup(*, dialogs_per_month: float, local_fixed_monthly: float,
                            cloud_cost_per_dialog: float, local_cost_per_dialog: float,
                            local_share: float) -> dict[str, dict[str, float]]:
    """Fixed, variable and total cost a month and the cost of one dialog for cloud, local and hybrid."""
    hybrid_cost_per_dialog = local_share * local_cost_per_dialog + (1 - local_share) * cloud_cost_per_dialog
    fixed_and_variable_by_setup = {
        "cloud": (0.0, dialogs_per_month * cloud_cost_per_dialog),
        "local": (local_fixed_monthly, dialogs_per_month * local_cost_per_dialog),
        "hybrid": (local_fixed_monthly, dialogs_per_month * hybrid_cost_per_dialog),
    }
    return {setup: {"fixed": fixed, "variable": variable, "total": fixed + variable,
                    "per_dialog": (fixed + variable) / dialogs_per_month}
            for setup, (fixed, variable) in fixed_and_variable_by_setup.items()}


def find_break_even_dialogs(*, local_fixed_monthly: float, cloud_cost_per_dialog: float,
                            local_cost_per_dialog: float) -> float | None:
    """Dialogs a month from which the local stack costs less than the cloud; None if it never does."""
    saving_per_dialog = cloud_cost_per_dialog - local_cost_per_dialog
    return local_fixed_monthly / saving_per_dialog if saving_per_dialog > 0 else None


def format_cost_report(*, cost_by_setup: dict[str, dict[str, float]], break_even_dialogs: float | None,
                       dialogs_per_month: float) -> str:
    """The markdown table of the three setups and the break-even line."""
    table_lines = format_markdown_table(
        ["setup", "fixed, USD/month", "variable, USD/month", "total, USD/month", "USD per dialog"],
        [[setup, f"{cost['fixed']:.2f}", f"{cost['variable']:.2f}", f"{cost['total']:.2f}",
          f"{cost['per_dialog']:.4f}"] for setup, cost in cost_by_setup.items()],
        text_column_count=1)
    break_even_line = (
        "break-even: never, a dialog costs no more in the cloud than its variable cost locally"
        if break_even_dialogs is None else
        f"break-even: {break_even_dialogs:.0f} dialogs a month, "
        "from this volume the local stack costs less than the cloud")
    return "\n".join([f"{dialogs_per_month:.0f} dialogs a month", "", *table_lines, "", break_even_line])


def main() -> None:
    # The defaults are the inputs of docs/cost.md, measured or assumed there.
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hardware-cost", type=float, default=1206, help="price of the hardware, USD")
    parser.add_argument("--amort-years", type=float, default=4, help="years the hardware's price is spread over")
    parser.add_argument("--power-w", type=float, default=7.98, help="idle power of the local machine, W")
    parser.add_argument("--kwh-price", type=float, default=0.2275, help="price of electricity, USD per kWh")
    parser.add_argument("--staff-monthly", type=float, default=0,
                        help="staff and maintenance of the local stack, USD a month")
    parser.add_argument("--dialogs-per-month", type=float, default=20000, help="volume, an assumption")
    parser.add_argument("--input-tokens", type=float, default=8440, help="input tokens of a dialog")
    parser.add_argument("--output-tokens", type=float, default=840, help="output tokens of a dialog")
    parser.add_argument("--local-share", type=float, default=0.64,
                        help="share of the hybrid's tokens that the local model handles, 0 to 1")
    args = parser.parse_args()

    cost_per_dialog_by_provider = {
        provider: calculate_tokens_cost(provider=provider, input_tokens=args.input_tokens,
                                        output_tokens=args.output_tokens)
        for provider in ("cloud", "local")}
    local_fixed_monthly = calculate_local_fixed_monthly(
        hardware_cost=args.hardware_cost, amort_years=args.amort_years, power_w=args.power_w,
        kwh_price=args.kwh_price, staff_monthly=args.staff_monthly)
    cost_by_setup = calculate_cost_by_setup(
        dialogs_per_month=args.dialogs_per_month, local_fixed_monthly=local_fixed_monthly,
        cloud_cost_per_dialog=cost_per_dialog_by_provider["cloud"],
        local_cost_per_dialog=cost_per_dialog_by_provider["local"], local_share=args.local_share)
    break_even_dialogs = find_break_even_dialogs(
        local_fixed_monthly=local_fixed_monthly,
        cloud_cost_per_dialog=cost_per_dialog_by_provider["cloud"],
        local_cost_per_dialog=cost_per_dialog_by_provider["local"])
    print(format_cost_report(cost_by_setup=cost_by_setup, break_even_dialogs=break_even_dialogs,
                             dialogs_per_month=args.dialogs_per_month))


if __name__ == "__main__":
    main()
