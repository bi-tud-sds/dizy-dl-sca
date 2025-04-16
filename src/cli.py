# src/cli.py
import argparse
import os
from src.logger import setup_logger
from config.config import LOG_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR
from src.preprocessing import convert_to_npy, calculate_sbox_output, analyze_label_distribution

def main():
    parser = argparse.ArgumentParser(description="DIZY SCA Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Preprocess subcommand
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess raw data")
    preprocess_parser.add_argument("--proj-name", default="FIXED_IV_RANDOM_STATE_KEY_0", help="Project name for chipwhisperer raw data. DEFAULT = FIXED_IV_RANDOM_STATE_KEY_0")
    preprocess_parser.add_argument("--output-path", default=DATA_PROCESSED_DIR, help="Path to save processed data. DEFAULT = /data/processed/")
    preprocess_parser.add_argument("--analyze-labels", action="store_true", help="Analyze label distribution")

    args = parser.parse_args()
    logger = setup_logger(LOG_DIR, args.command)

    if args.command == "preprocess":
        logger.info("Starting preprocessing")
        convert_to_npy.convert(os.path.join(DATA_RAW_DIR, args.proj_name), args.output_path, logger)
        calculate_sbox_output.calculate(args.output_path, logger)
        if args.analyze_labels:
            analyze_label_distribution.analyze(os.path.join(DATA_PROCESSED_DIR, 'extended_data.npy'), logger)
        logger.info("Preprocessing completed")

if __name__ == "__main__":
    main()