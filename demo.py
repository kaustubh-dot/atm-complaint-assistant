"""Run a shared workflow from the command line."""
import argparse
import json
from pipeline import triage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complaint', required=True)
    parser.add_argument('--issuer', choices=('unknown', 'kotak', 'other'), default='unknown')
    parser.add_argument('--mode', choices=('v0', 'v1', 'v2', 'v3'), default='v0')
    parser.add_argument('--candidate')
    parser.add_argument('--generator-candidate')
    parser.add_argument('--synthetic', action='store_true', help='Confirm the complaint is synthetic (required for hosted Jev)')
    parser.add_argument('--retrieval', choices=('first', 'ranked'), default='first')
    parser.add_argument('--curated', action='store_true', help='Use the selected passage as the reply')
    args = parser.parse_args()
    try:
        result = triage(args.complaint, args.issuer, args.mode, args.candidate,
                        generator_candidate=args.generator_candidate, synthetic=args.synthetic,
                        retrieval=args.retrieval, curated=args.curated)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
