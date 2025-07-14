# src/cli.py
import argparse
import os
from src.logger import setup_logger
from config.config import DATASET_URL, LOG_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR
from config.config import LEARNING_RATE, FINE_TUNE_LR, NUM_EPOCHS, FINE_TUNE_EPOCHS, EARLY_STOPPING_PATIENCE, FINE_TUNE_EARLY_STOPPING_PATIENCE
from src import download, analyze
from src.preprocessing import convert_to_npy, calculate_sbox_output, analyze_label_distribution, plot_power_traces
from src.models import train, evaluate
from src.utils import get_latest_model_dir

def main():
    parser = argparse.ArgumentParser(description="DIZY SCA Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Download subcommand
    download_parser = subparsers.add_parser("download", help="Download raw datasets")

    # Preprocess subcommand
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess raw data")
    preprocess_parser.add_argument("--small-dataset", action="store_true", help="Limit processing to the first 100K power traces. Only available for fixed-key dataset")
    preprocess_parser.add_argument("--variable-key", action="store_true", help="Process all ten collected datasets with variable keys")
    preprocess_parser.add_argument("--analyze-labels", action="store_true", help="Analyze label distribution")
    preprocess_parser.add_argument("--plot-traces", action="store_true", help="Plot sample power traces")

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Train models")
    train_parser.add_argument("--model-type", choices=["MultiHeadModel", "SeparateNetworksModel"], default="MultiHeadModel", help="Model type. Default is MultiHeadModel.")
    train_parser.add_argument("--variable-key", action="store_true", help="Train model with variable-key dataset")

    # Evaluate subcommand
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate the most recent model")
    evaluate_parser.add_argument("--variable-key", action="store_true", help="Evaluate model using variable-key test dataset")
    evaluate_parser.add_argument("--models", nargs=2, help="Two model timestamps to compare")

    # Analyze subcommand
    analyze_parser = subparsers.add_parser("analyze", help="Run key convergence analysis")
    analyze_parser.add_argument("--variable-key", action="store_true", help="Use variable-key test dataset for analysis")
    analyze_parser.add_argument("--models", nargs=2, help="Two model timestamps to compare")
    analyze_parser.add_argument("--idx", type=int, choices=range(0, 32), required=False, help="Run analysis for a specific 2-bit key group")

    args = parser.parse_args()
    logger = setup_logger(LOG_DIR, args.command)

    if args.command == "download":
        download_path = f'{DATA_RAW_DIR}/dataset.zip'
        download.download(DATASET_URL, download_path, DATA_RAW_DIR, logger)

    elif args.command == "preprocess":
        logger.info("Starting preprocessing")
        if args.variable_key:
            for i in range(10):
                proj_name = f"FIXED_IV_RANDOM_STATE_KEY_50000_{i}"
                processed_file = os.path.join(DATA_PROCESSED_DIR, f'processed_data_{i}.npy')
                extended_file = os.path.join(DATA_PROCESSED_DIR, f'extended_data_{i}.npy')
                convert_to_npy.convert(os.path.join(DATA_RAW_DIR, proj_name), processed_file, logger)
                calculate_sbox_output.calculate(processed_file, extended_file, logger)
            if args.analyze_labels:
                analyze_label_distribution.analyze(os.path.join(DATA_PROCESSED_DIR, 'extended_data_0.npy'), logger)
            if args.plot_traces:
                plot_power_traces.plot(os.path.join(DATA_PROCESSED_DIR, 'extended_data_0.npy'), logger)
        else:
            proj_name = 'FIXED_IV_RANDOM_STATE_250000'
            processed_file = os.path.join(DATA_PROCESSED_DIR, 'processed_data.npy')
            analysis_file = os.path.join(DATA_PROCESSED_DIR, 'analysis_data.npy')
            extended_file = os.path.join(DATA_PROCESSED_DIR, 'extended_data.npy')
            extended_analysis_file = os.path.join(DATA_PROCESSED_DIR, 'extended_analysis_data.npy')
            convert_to_npy.convert(os.path.join(DATA_RAW_DIR, proj_name), analysis_file, logger, trace_slice=slice(0, 50000))
            if args.small_dataset:
                convert_to_npy.convert(os.path.join(DATA_RAW_DIR, proj_name), processed_file, logger, trace_slice=slice(50000, 150000))
            else:
                convert_to_npy.convert(os.path.join(DATA_RAW_DIR, proj_name), processed_file, logger, trace_slice=slice(50000, None))
            calculate_sbox_output.calculate(processed_file, extended_file, logger)
            calculate_sbox_output.calculate(analysis_file, extended_analysis_file, logger)
            if args.analyze_labels:
                analyze_label_distribution.analyze(extended_file, logger)
            if args.plot_traces:
                plot_power_traces.plot(extended_file, logger)
        logger.info("Preprocessing completed")

    elif args.command == "train":
        logger.info("Starting training")
        train.train(
            model_type=args.model_type,
            num_epochs=NUM_EPOCHS,
            fine_tune_epochs=FINE_TUNE_EPOCHS,
            lr=LEARNING_RATE,
            fine_tune_lr=FINE_TUNE_LR,
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            fine_tune_early_stopping_patience=FINE_TUNE_EARLY_STOPPING_PATIENCE,
            variable_key=args.variable_key,
            logger=logger
        )
        logger.info("Training completed")

    elif args.command == "evaluate":
        logger.info("Starting evaluation")
        if args.models is None:
            latest_model_dir = get_latest_model_dir()
            if latest_model_dir is None:
                logger.error("No model directories found.")
                return
            model_dirs = [latest_model_dir]
        else:
            model_dirs = [os.path.join('models', ts) for ts in args.models]
            for model_dir in model_dirs:
                if not os.path.exists(model_dir):
                    logger.error(f"Model directory not found: {model_dir}")
                    return
        evaluate.run_evaluation(model_dirs, args.variable_key, logger)
        logger.info("Evaluation completed")

    elif args.command == "analyze":
        logger.info("Starting key convergence analysis")
        if args.models is None:
            latest_model_dir = get_latest_model_dir()
            if latest_model_dir is None:
                logger.error("No model directories found.")
                return
            model_dirs = [latest_model_dir]
        else:
            model_dirs = [os.path.join('models', ts) for ts in args.models]
            for model_dir in model_dirs:
                if not os.path.exists(model_dir):
                    logger.error(f"Model directory not found: {model_dir}")
                    return
        analyze.run_analysis(model_dirs, args.variable_key, logger, args.idx)

    else:
        parser.print_help()

if __name__ == "__main__":
    main()