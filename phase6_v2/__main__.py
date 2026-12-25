"""Run from project root with python -m phase6_v2. Default is verification only."""
import argparse
import json
import multiprocessing
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", nargs="?", default="verify",
                        choices=["verify","hashes","train","resume"])
    parser.add_argument("--profile", default="damped_balanced",
                        choices=["orig","damped_balanced","bus_only"])
    parser.add_argument("--dt", type=float, choices=[.25,1.],default=1.)
    parser.add_argument("--release",type=Path)
    parser.add_argument("--full-hour",action="store_true",help="Extend inference-only verification to 3600 simulated seconds")
    args = parser.parse_args()
    if args.full_hour and args.operation != "verify":
        parser.error("--full-hour only applies to verification")
    if args.operation == "verify":
        from .verify import verify
        verify(args.profile,args.dt,args.full_hour)
    elif args.operation == "hashes":
        from .runner import fingerprint
        print(json.dumps(fingerprint(args.profile),indent=2))
    else:
        if args.release is None:
            parser.error("A reviewed release file is mandatory. Training remains held.")
        from .runner import train
        cfg = json.loads(args.release.read_text(encoding="utf-8-sig"))
        train(cfg, resume=args.operation=="resume")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
