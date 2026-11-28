"""Main evaluation entry point: generate final results, or recompute first."""

from __future__ import annotations

import argparse

import design
import evidence_models
import predict
import all_data_integration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true", help="rerun optimization and V2 validation")
    args = parser.parse_args()
    if args.recompute:
        design.main()
    else:
        predict.main()
    all_data_integration.main()
    evidence_models.main()


if __name__ == "__main__":
    main()
