"""Run small software checks and CPU quick experiments, with audit receipts."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def run(command):
    start = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", flush=True)
    return dict(command=command, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr, seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-only", action="store_true")
    parser.add_argument("--verify-data", action="store_true", help="Also refit all 20 frozen V2 choices before quick runs")
    parser.add_argument("--skip-tests", action="store_true", help="Use after tests already passed without further code changes")
    parser.add_argument("--inspect", action="store_true", help="Print existing audit evidence only")
    parser.add_argument("--source-parity", action="store_true", help="Compare archived and migrated XGBoost code on the same rebuilt inputs")
    args = parser.parse_args()
    if args.inspect:
        report = json.loads((ROOT / 'docs/audit/reproduction_check_final.json').read_text(encoding='utf-8'))
        identity = json.loads((ROOT / 'data/processed/week04/rebuilt_v2/rebuilt_identity.json').read_text(encoding='utf-8'))
        print('INPUT IDENTITY', json.dumps(identity, indent=2))
        for row in report['verification']:
            if not row['matches_saved_predictions_and_f1']:
                print('DIFFERENCE', json.dumps(row))
        print('DTYPES', report['dtype_counts'])
        print(run([str(ROOT / '.tools/git/cmd/git.exe'), '-c', 'safe.directory=' + ROOT.as_posix(), 'status', '--short'])['stdout'])
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit = ROOT / "docs/audit"
    results = [] if args.skip_tests else [run([sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"])]
    if args.source_parity and all(r['returncode'] == 0 for r in results):
        results.append(run([sys.executable, 'tools/verify_migration.py', '--source-parity']))
    if args.verify_data and all(r["returncode"] == 0 for r in results):
        results.append(run([sys.executable, "tools/verify_migration.py"]))
    if all(r["returncode"] == 0 for r in results) and not args.tests_only:
        for script, config, output in [
            ("week05_baselines.py", "week05_baselines_v2.yaml", "week05/baseline_v2"),
            ("week06_toa.py", "week06_toa.yaml", "week06/toa_original")]:
            directory = ROOT / "outputs" / output / "quick" / ("verified_" + stamp)
            command = [sys.executable, "experiments/" + script, "--config", "configs/" + config, "--mode", "quick", "--output", str(directory)]
            results.append(run(command))
            if results[-1]["returncode"]:
                break
            # Identical second invocation must use checkpoints.
            resumed = run(command)
            if "RESUME" not in resumed["stdout"]:
                resumed["returncode"] = 1
                resumed["stderr"] += "Missing RESUME confirmation"
            results.append(resumed)
        locked = sorted({f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()})
        (ROOT / "requirements.lock.txt").write_text("# Verified local Python 3.12 environment\n" + "\n".join(locked) + "\n", encoding="utf-8", newline="\n")
    receipt = dict(timestamp=stamp, synthetic_tests_only=args.tests_only, checks=results, success=all(r["returncode"] == 0 for r in results))
    path = audit / ("verification_" + stamp + ".json")
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Receipt:", path, flush=True)
    raise SystemExit(0 if receipt["success"] else 1)


if __name__ == "__main__":
    main()
