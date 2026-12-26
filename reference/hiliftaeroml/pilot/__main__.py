"""Local HiLiftAeroML evaluation, review and schema-v3 packaging."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..pilot_method import check_method
from .audit import FULL, audit, check_contract, check_entry, check_id, check_scores
from .contracts import SCOPES, ContractError, official_splits, require_native_release
from .demo import create_demo
from .entry import init_entry, load_entry
from .evaluation import _entry_inputs, evaluate_case, evaluate_entry
from .fetch import fetch_data
from .jsonio import read_json, write_json
from .participant_report import write_report
from .preflight import check_support
from .scope_validation import scope_summary
from .stage import method_form, stage
from .support_install import fetch_support
from .support_pin import DEFAULT_SOURCE, open_profiles


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list-splits")
    demo = commands.add_parser("demo", help="Create synthetic inputs only")
    demo.add_argument("root", type=Path)
    demo.add_argument("--scope", choices=SCOPES, default=FULL)
    init = commands.add_parser("init-entry")
    init.add_argument("entry", type=Path)
    init.add_argument("--split", required=True, choices=sorted(official_splits()))
    init.add_argument("--scope", choices=SCOPES, default=FULL)
    init.add_argument("--submission-id", required=True)
    init.add_argument("--method-name", required=True)
    init.add_argument("--contact-email", required=True, help="Local only, not added to PR metadata")
    for name in ("fetch-data", "fetch-support", "fetch-profiles"):
        fetch = commands.add_parser(name)
        fetch.add_argument("entry", type=Path)
        fetch.add_argument("destination", type=Path)
        fetch.add_argument("--case", action="append", dest="cases")
        fetch.add_argument("--dry-run", action="store_true")
        if name == "fetch-support":
            fetch.add_argument("--data", required=True, type=Path)
            fetch.add_argument("--stencil-root", type=Path)
        if name != "fetch-data":
            fetch.add_argument("--mirror", type=Path, help="Local release file directory")
            fetch.add_argument("--offline", action="store_true")
    for name in ("check-support", "evaluate-case", "evaluate-entry"):
        evaluate = commands.add_parser(name)
        evaluate.add_argument("entry", type=Path)
        evaluate.add_argument("--support", type=Path, required=True)
        if name == "check-support":
            evaluate.add_argument("--case")
            continue
        evaluate.add_argument("--output", type=Path, required=True)
        evaluate.add_argument("--scratch", type=Path)
        if name == "evaluate-case":
            evaluate.add_argument("case_id")
        else:
            evaluate.add_argument("--resume", action="store_true")
            evaluate.add_argument("--demonstration", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("scored", type=Path)
    report.add_argument("--support", type=Path)
    report.add_argument("--case")
    report.add_argument("--output", type=Path, required=True)
    for name in ("init-method", "check-method"):
        method = commands.add_parser(name)
        method.add_argument("entry", type=Path)
        method.add_argument("config", type=Path)
    review = commands.add_parser("stage-review", help="Private review only, never a PR package")
    review.add_argument("source", type=Path, help="Native scored directory or current pilot ZIP")
    review.add_argument("--checksum", type=Path, help="Required for ZIP input")
    review.add_argument("--profiles", type=Path, required=True)
    review.add_argument("--config", type=Path)
    review.add_argument("--output", type=Path, required=True)
    native = commands.add_parser("package", help="Build a schema-v3 result tree; does not submit")
    native.add_argument("source", type=Path, help="Native scored directory or verified ZIP")
    native.add_argument("--sha256-file", type=Path, help="Required for ZIP input")
    native.add_argument("--config", type=Path, required=True)
    native.add_argument("--profiles", type=Path, required=True)
    native.add_argument("--case-counts", type=Path, help="Measured variable representation sizes (JSON)")
    native.add_argument("--output", type=Path, required=True, help="Fresh root outside this checkout")
    package = commands.add_parser("package-closed", help="Build a private one-result test tree")
    package.add_argument("source", type=Path, help="Scored directory or current native pilot ZIP")
    package.add_argument("--checksum", type=Path, help="Required for ZIP input")
    package.add_argument("--config", type=Path, help="Completed init-method form (native runs)")
    package.add_argument("--output", type=Path, required=True, help="New private root outside this checkout")
    verify = commands.add_parser("validate-closed", help="Verify a stand-alone private result directory")
    verify.add_argument("result", type=Path)
    for command in (package, verify):
        mode = command.add_mutually_exclusive_group(required=True)
        mode.add_argument("--profiles", type=Path, help="Installed compact-v3 profiles directory")
        mode.add_argument("--demonstration", action="store_true", help="Synthetic two-case test only")
    control = commands.add_parser("audit", help="Exercise compact profile controls without native files")
    control.add_argument("--split", required=True, choices=[*sorted(official_splits()), "all"])
    control.add_argument("--profiles", type=Path, required=True)
    return cli


def run(args):
    cmd = args.command
    if cmd == "package":
        from .intake import package_native
        return package_native(args.source, args.output, profiles=args.profiles, config=args.config,
                              checksum=args.sha256_file, case_counts=args.case_counts)
    if cmd in ("package-closed", "validate-closed"):
        from .closed import package_closed, validate_closed

        if cmd == "validate-closed":
            return validate_closed(args.result, profiles=args.profiles, demo=args.demonstration)
        return package_closed(args.source, args.output, profiles=args.profiles, config=args.config,
                              checksum=args.checksum, demo=args.demonstration)
    if cmd == "audit":
        return audit(args.profiles, args.split)
    if cmd == "stage-review":
        return stage(args.source, args.profiles, args.output, checksum=args.checksum, config=args.config)
    spec = check_contract()
    if cmd == "list-splits":
        return [{"split_id": key, "test": split["case_count"], "train": len(split["train_case_ids"]),
                 "validation": len(split["validation_case_ids"]), "scopes": list(SCOPES)}
                for key, split in official_splits().items()]
    if cmd == "init-entry":
        check_id(args.submission_id)
        init_entry(args.entry, split_id=args.split, scope=args.scope, submission_id=args.submission_id,
                   method_name=args.method_name, contact_email=args.contact_email)
        return {"entry": str(args.entry / "entry.json"), "split_id": args.split, **scope_summary(args.scope)}
    if cmd == "demo":
        return create_demo(args.root, args.scope)
    if cmd == "report":
        if read_json(args.scored / "result.json")["evaluation_kind"] == "demonstration":
            if args.support or args.case:
                raise ContractError("do not supply native profiles for a demonstration")
            return write_report(args.scored, args.output)
        if not args.support:
            raise ContractError("native reports require --support")
        check_entry(load_entry(args.scored))
        return write_report(args.scored, args.output, open_profiles(args.support / "profiles"), case_id=args.case)
    entry = load_entry(args.entry)
    demo = getattr(args, "demonstration", False)
    if not demo:
        check_entry(entry)
    scope = entry["prediction_scope"]
    if cmd == "init-method":
        return write_json(args.config, method_form(entry), exclusive=True)
    if cmd == "check-method":
        return {"participant_blockers": check_method(read_json(args.config), entry), "ready_for_pr": False}
    if cmd == "fetch-data":
        cases = args.cases or entry["test_case_ids"]
        if len(cases) != len(set(cases)) or not set(cases) <= set(entry["test_case_ids"]):
            raise ContractError("select distinct cases from the entry's test split")
        return fetch_data(cases, scope, args.destination, dry_run=args.dry_run)
    if cmd in ("fetch-support", "fetch-profiles"):
        return fetch_support(entry, args.destination, source=args.mirror or DEFAULT_SOURCE,
                             data=getattr(args, "data", None), cases=args.cases, dry_run=args.dry_run,
                             offline=args.offline, stencil_root=getattr(args, "stencil_root", None),
                             profiles_only=cmd == "fetch-profiles")
    if cmd == "check-support":
        return check_support(args.support, entry, args.case)
    identity = None if demo else f"{entry['split_id']}--{scope}"
    reader = None if demo else open_profiles(args.support / "profiles")
    if cmd == "evaluate-case":
        if args.case_id not in entry["test_case_ids"]:
            raise ContractError("case not in the entry's split")
        _, _, recipe, inputs = _entry_inputs(entry, args.support, require_native_release(), identity,
                                             None, only_case=args.case_id)
        return evaluate_case(args.entry, args.support, args.case_id, scope, args.output,
                             scratch_root=args.scratch, rebuilt=reader, native_input=inputs[args.case_id],
                             explicit_recipe=recipe, support_identity=identity)
    result = evaluate_entry(args.entry, args.support, args.output, demonstration=demo,
                            scratch_root=args.scratch, resume=args.resume, rebuilt=reader,
                            support_identity=identity)
    return {"evaluation_kind": result["evaluation_kind"], "ready_for_pr": False,
            **scope_summary(scope),
            "metric_values": check_scores(result["metric_values"], spec, scope)}


def main() -> int:
    os.umask(0o077)
    args = parser().parse_args()
    try:
        result = run(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 2 if isinstance(result, dict) and result.get("participant_blockers") else 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError, ArithmeticError, IndexError) as error:
        print(f"HiLiftAeroML closed pilot: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
