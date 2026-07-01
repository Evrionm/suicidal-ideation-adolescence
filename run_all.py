from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import preprocess
from utils import MissingDataError, ensure_directories


def main() -> int:
    ensure_directories(config.PROCESSED_DIR, config.TABLES_DIR, config.FIGURES_DIR)
    try:
        korean_df, english_df = preprocess.load_and_preprocess()
    except MissingDataError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    import analysis
    import figures

    preprocess.save_processed(korean_df, english_df)
    model_tables = analysis.run_ordinal_models(korean_df)
    gender_tests = analysis.run_gender_item_tests(korean_df)
    analysis.save_analysis_outputs(model_tables, gender_tests)
    figures.make_all_figures(english_df)
    print("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
