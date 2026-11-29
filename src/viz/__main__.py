"""Export the standard backtest exhibits from the cached market data."""

import matplotlib
import yaml

from ..backtest.runner import run_comparison
from ..data.loader import CONFIG_PATH, load_market_data


def main() -> None:
    matplotlib.use("Agg")
    from .charts import export_figures

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    market_data = load_market_data()
    result = run_comparison(market_data, config)
    output_directory = CONFIG_PATH.parents[1] / "outputs"

    for path in export_figures(result, market_data, config, output_directory / "figures"):
        print(f"Saved {path}")

    table = result.metrics.reset_index()
    date_ranges = {name: tables["benchmark"].index for name, tables in result.segments.items()}
    table.insert(2, "start_date", table["segment"].map(lambda name: date_ranges[name][0].date()))
    table.insert(3, "end_date", table["segment"].map(lambda name: date_ranges[name][-1].date()))
    table_path = output_directory / "tables" / "performance_summary.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(f"Saved {table_path}")


if __name__ == "__main__":
    main()
