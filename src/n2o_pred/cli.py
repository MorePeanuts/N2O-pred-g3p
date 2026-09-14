"""Command-line entry points for the rotation-aware modeling workflow."""

import argparse
from pathlib import Path

from .preprocessing import DEFAULT_DATASET


def build_parser():
    parser = argparse.ArgumentParser(
        description='N2O prediction: fallow RF + growing-season LSTM with rotation crop'
    )
    commands = parser.add_subparsers(dest='command', required=True)
    data = commands.add_parser(
        'data', help='Validate CSV, split crop phases and save raw sequences'
    )
    data.add_argument(
        '--preprocessing', action='store_true', help='Compatibility flag; data always preprocesses'
    )
    data.add_argument('--dataset', '--input', default=str(DEFAULT_DATASET))
    data.add_argument('--output', help='Prepared .pkl output path')

    train = commands.add_parser(
        'train', help='Train models with grouped train/validation/test splits'
    )
    train.add_argument(
        '--model', choices=['hybrid', 'rf', 'rnn-daily', 'rnn-obs'], default='hybrid'
    )
    train.add_argument(
        '--dataset', default=str(DEFAULT_DATASET), help='New CSV or versioned prepared .pkl'
    )
    train.add_argument(
        '--phase',
        choices=['auto', 'all', 'growing', 'fallow'],
        default='auto',
        help='auto: RF=fallow; RNN=growing. Use all for baseline comparisons',
    )
    train.add_argument(
        '--group-by',
        choices=['publication', 'treatment'],
        default='publication',
        help='Keep related phases together; publication also separates papers',
    )
    seeds = train.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int)
    seeds.add_argument('--seed-from', help='Reuse seeds from summary.json')
    seeds.add_argument('--max-split', type=int, default=1)
    train.add_argument('--split-seed', type=int, default=42)
    train.add_argument('--train-split', type=float, default=0.8)
    train.add_argument('--output')
    train.add_argument('--device', default='auto')
    train.add_argument('--max-workers', type=int, default=1)
    train.add_argument(
        '--torch-threads', type=int, default=1, help='CPU intra-op threads per process'
    )
    train.add_argument('--no-plots', action='store_true')
    train.add_argument('--max-epochs', type=int, default=300)
    train.add_argument('--batch-size', type=int, default=16)
    train.add_argument('--lr', type=float, default=0.001)
    train.add_argument('--weight-decay', type=float, default=0.0001)
    train.add_argument('--patience', type=int, default=30)
    train.add_argument('--gradient-clip', type=float, default=5.0)
    train.add_argument('--embedding-dim', type=int, default=32)
    train.add_argument('--hidden-size', type=int, default=256)
    train.add_argument('--num-layers', type=int, default=3)
    train.add_argument('--rnn-type', choices=['LSTM', 'GRU'], default='LSTM')
    train.add_argument('--dropout', type=float, default=0.3)
    train.add_argument('--n-estimators', type=int, default=100)
    train.add_argument('--max-depth', type=int)
    train.add_argument('--min-samples-leaf', type=int, default=5)
    train.add_argument('--min-samples-split', type=int, default=10)

    predict = commands.add_parser(
        'predict', help='Predict observations in a new CSV, prepared pkl, or raster manifest'
    )
    predict.add_argument(
        '--model', required=True, help='A split directory or hybrid split directory'
    )
    predict.add_argument('--dataset', required=True)
    predict.add_argument('--output')
    predict.add_argument('--device', default='auto')
    predict.add_argument('--batch-size', type=int, default=64)
    predict.add_argument('--torch-threads', type=int, default=1)

    compare = commands.add_parser(
        'compare', help='Compare matching experiments on identical observations'
    )
    compare.add_argument('--models', nargs='+', required=True)
    compare.add_argument('--output')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if hasattr(args, 'torch_threads'):
            import torch

            if args.torch_threads < 1:
                raise ValueError('torch-threads must be positive')
            torch.set_num_threads(args.torch_threads)
        if args.command == 'data':
            from .preprocessing import preprocess_data

            sequences = preprocess_data(args.dataset, args.output)
            print(f'Prepared {len(sequences)} crop/fallow sequences')
        elif args.command == 'train':
            from .experiment import ExperimentRunner
            from .trainer import RNNTrainConfig, RFTrainConfig
            from .utils import load_json

            rnn = RNNTrainConfig(
                max_epochs=args.max_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                gradient_clip=args.gradient_clip,
                device=args.device,
                embedding_dim=args.embedding_dim,
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                rnn_type=args.rnn_type,
                dropout=args.dropout,
            )
            rf = RFTrainConfig(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                min_samples_split=args.min_samples_split,
                min_samples_leaf=args.min_samples_leaf,
            )
            runner = ExperimentRunner(
                args.model,
                args.output,
                args.device,
                rnn,
                rf,
                dataset=args.dataset,
                phase=args.phase,
                group_by=args.group_by,
                plots=not args.no_plots,
                torch_threads=args.torch_threads,
            )
            seeds = (
                load_json(Path(args.seed_from))['seeds']
                if args.seed_from
                else ([args.seed] if args.seed is not None else None)
            )
            runner.run(
                total_splits=args.max_split,
                split_seed=args.split_seed,
                split_seeds=seeds,
                train_split=args.train_split,
                max_workers=args.max_workers,
            )
            print(f'Experiment saved to {runner.output_dir}')
        elif args.command == 'predict':
            from .predict import predict_tif_data, predict_with_model

            path = Path(args.dataset)
            if path.is_dir() or path.suffix.lower() == '.json':
                result = predict_tif_data(
                    args.model,
                    path,
                    args.output or 'outputs/raster_predictions',
                    args.device,
                    args.batch_size,
                )
                print(f'Predicted {result["total_pixels_processed"]} pixels')
            else:
                result = predict_with_model(
                    args.model, path, args.output, args.device, args.batch_size
                )
                print(
                    f'Predicted {len(result["predictions"])} observations; metrics={result["metrics"]}'
                )
        elif args.command == 'compare':
            from .compare import compare_experiments

            print(compare_experiments(args.models, args.output))
    except (ValueError, FileNotFoundError, FileExistsError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
