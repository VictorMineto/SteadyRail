import argparse
import json

from .video import stabilize


def main():
    parser = argparse.ArgumentParser(description="Stabilize a single continuous shot on CPU.")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--sigma", type=float, default=0.25,
                        help="Gaussian smoothing width in seconds (default 0.25)")
    args = parser.parse_args()
    try:
        report, _ = stabilize(args.input, args.output, args.sigma)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
