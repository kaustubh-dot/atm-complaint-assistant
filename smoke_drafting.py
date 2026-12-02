"""Record issuer-pair V2 smoke tests against an already-running local server."""
import argparse
import json
import time
from pathlib import Path
from pipeline import triage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=('qwen25-1.5b', 'qwen35-2b'), required=True)
    args = parser.parse_args()
    complaint = 'I chose 8000 and received 7000 in notes; where should I complain?'
    rows = []
    for issuer in ('kotak', 'other'):
        start = time.perf_counter()
        result = triage(complaint, issuer, 'v2', args.candidate)
        rows.append({'complaint': complaint, 'issuer': issuer, 'elapsed_ms': (time.perf_counter()-start)*1000, 'result': result})
    path = Path(__file__).resolve().parent / 'evaluation' / 'drafting-validation' / f'{args.candidate}-smoke.json'
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(path)
    for row in rows:
        print(row['issuer'], row['result']['action'], row['result']['passage_id'], row['result']['generation_status'])


if __name__ == '__main__':
    main()
