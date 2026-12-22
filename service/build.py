"""Build the model bundle the service loads at startup."""

import argparse

from service.bundle import build_bundle, load_events, save_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["demo", "retailrocket"], default="demo")
    parser.add_argument("--path", default="", help="Retailrocket folder")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--output", default="artifacts/service")
    args = parser.parse_args()
    if args.source == "retailrocket" and not args.path:
        parser.error("--path is required for Retailrocket")
    events, catalog = load_events(args.source, args.path, args.max_events)
    bundle = build_bundle(events, catalog, args.source)
    print(f"Wrote {save_bundle(bundle, args.output)}: {bundle.metadata}")


if __name__ == "__main__":
    main()
