"""Command line: ``python -m skellybench capabilities`` and ``python -m skellybench tracker-run``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .capabilities import capabilities, describe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m skellybench")
    subparsers = parser.add_subparsers(dest="command", required=True)
    capabilities_parser = subparsers.add_parser("capabilities", help="print the capability contract")
    capabilities_parser.add_argument("--format", choices=("json", "text"), default="json")
    run = subparsers.add_parser("tracker-run", help="benchmark a person detector in skellytracker")
    run.add_argument("--tracker-python", required=True, help="the Python interpreter of a skellytracker environment")
    run.add_argument("--detector", required=True, action="append", metavar="KEY:SIZE:PRECISION", help="repeatable")
    run.add_argument("--ep", required=True, action="append", help="a skellytracker provider key, for example cuda; repeatable")
    run.add_argument("--coco", required=True, type=Path, help="the COCO annotations file")
    run.add_argument("--images", required=True, type=Path, help="the image folder")
    run.add_argument("--dataset", required=True, help="the dataset name for the reports, for example coco-val2017")
    run.add_argument("--exports", required=True, type=Path, help="the folder that gets the reports")
    run.add_argument("--images-limit", type=int, help="use a sample of the images, for a quick check")
    run.add_argument("--speed-images", type=int, default=500, help="images in each speed pass (default: 500)")
    run.add_argument("--passes", type=int, default=5, help="speed passes, each in a new process (default: 5)")
    args = parser.parse_args(argv)

    if args.command == "tracker-run":
        from .tracker import tracker_run

        try:
            measured = tracker_run(
                detectors=args.detector, providers=args.ep, tracker_python=args.tracker_python, coco=args.coco,
                images=args.images, exports=args.exports, dataset=args.dataset, images_limit=args.images_limit,
                speed_images=args.speed_images, passes=args.passes)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0 if measured else 1

    if args.format == "text":
        print(describe())
    else:
        print(json.dumps(capabilities(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
