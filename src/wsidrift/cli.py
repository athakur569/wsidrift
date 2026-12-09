"""CLI entrypoint for wsidrift."""

from __future__ import annotations

import argparse
import json
import sys


LABEL_COLUMNS = {"label", "labels", "y", "y_true", "target", "targets", "stage", "truth", "ground_truth", "diagnosis"}


def _json_safe(x):
    """A NaN or infinite number becomes null: JSON has no NaN, and strict parsers reject the bare token."""
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _dump_json(obj, f) -> None:
    json.dump(_json_safe(obj), f, indent=2, allow_nan=False)


def _read_scores(path: str) -> tuple[list[str], list[str], list[float]]:
    """Read slide_id, case_id, prob. Refuses a label column (the monitor never reads labels) and an unusable prob."""
    import csv

    from wsidrift.guards import probabilities

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = {c.strip().lower() for c in (reader.fieldnames or [])}
        bad = columns & LABEL_COLUMNS
        if bad:
            sys.exit(f"{path}: remove the column(s) {sorted(bad)}. wsidrift never reads labels.")
        missing = {"slide_id", "case_id", "prob"} - columns
        if missing:
            sys.exit(f"{path}: missing column(s) {sorted(missing)}. Expected slide_id, case_id, prob.")
        rows = [{k.strip().lower(): v for k, v in r.items()} for r in reader]
    ids = [r["slide_id"] for r in rows]
    probs = []
    for r in rows:
        try:
            probs.append(float(r["prob"]))
        except (TypeError, ValueError):     # an empty or non-numeric cell is a failed slide too
            probs.append(float("nan"))
    try:
        probabilities(probs, path, ids)
    except ValueError as e:
        sys.exit(str(e))
    return ids, [r["case_id"] for r in rows], probs
def _load_features(path: str, header: str = "auto"):
    """Load an (n, d) feature matrix from .npy, or from comma-separated .csv.

    ``header``: "auto" skips the first row if it is not all numbers (so a numeric header such as
    ``1,2,3`` is read as data), "yes" always skips it, "no" never does.
    """
    import numpy as np

    if path.endswith(".npy"):
        return np.load(path)
    if header == "auto":
        with open(path) as f:
            first = f.readline()
        try:
            [float(v) for v in first.strip().split(",")]
            skip = 0
        except ValueError:
            skip = 1  # header row
    else:
        skip = 1 if header == "yes" else 0
    try:
        return np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)
    except ValueError as e:
        raise ValueError(f"{path}: could not read as numeric CSV ({e})") from None


def _load_groups(path: str | None):
    """One cluster id per line (text), or None."""
    if path is None:
        return None
    import numpy as np

    with open(path) as f:
        ids = [line.strip() for line in f if line.strip()]
    return np.array(ids)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="wsidrift",
        description="Label-free validity monitor for computational pathology pipelines.",
    )
    sub = parser.add_subparsers(dest="command")

    # wsidrift score
    score_p = sub.add_parser("score", help="Score a deployment batch against a reference")
    score_p.add_argument("--reference", required=True, help="Reference features .npy or .csv")
    score_p.add_argument("--deployment", required=True, help="Deployment features .npy or .csv")
    score_p.add_argument("--header", choices=["auto", "yes", "no"], default="auto",
                         help="CSV header row: auto (skip it if not all numbers), yes (always skip), no (never)")
    score_p.add_argument("--reference-groups", default=None,
                         help="Cluster id per reference row (e.g. slide), one per line; pass for tile-level data")
    score_p.add_argument("--deployment-groups", default=None,
                         help="Cluster id per deployment row, one per line; required with --reference-groups")
    score_p.add_argument("--output", default=None, help="Save result JSON to this path")
    score_p.add_argument("--alpha", type=float, default=0.05, help="False-alarm rate for the permutation test")
    score_p.add_argument("--permutations", type=int, default=200)
    score_p.add_argument("--mmd-threshold", type=float, default=None, help="Fixed threshold (requires --wass-threshold)")
    score_p.add_argument("--wass-threshold", type=float, default=None, help="Fixed threshold (requires --mmd-threshold)")

    # wsidrift check
    check_p = sub.add_parser("check", help="One-page check of a batch of slide scores against a baseline, without labels")
    check_p.add_argument("--baseline", required=True, help="CSV with columns slide_id, case_id, prob")
    check_p.add_argument("--batch", required=True, help="CSV with columns slide_id, case_id, prob")
    check_p.add_argument("--threshold", type=float, default=0.5, help="The model's operating threshold")
    check_p.add_argument("--alpha", type=float, default=0.05, help="Overall false-alarm rate")
    check_p.add_argument("--permutations", type=int, default=1999)
    check_p.add_argument("--baseline-prevalence", type=float, default=None,
                         help="Positive rate the probabilities are calibrated at, from the model's developer "
                              "(a proportion between 0 and 1)")
    check_p.add_argument("--monitors", default=None,
                         help="Batch monitors that raise the alert, comma-separated: S3, S4. Without this option the "
                              "default runs (S3 at its nominal line; see wsidrift.defaults)")
    check_p.add_argument("--html", default=None, help="Write the report to this HTML file")
    check_p.add_argument("--json", default=None, help="Write the result to this JSON file")

    args = parser.parse_args(argv)

    if args.command == "check":
        from wsidrift.report import check_batch, render_html, render_text

        s0, g0, p0 = _read_scores(args.baseline)
        s1, g1, p1 = _read_scores(args.batch)
        try:
            monitors = None
            if args.monitors is not None:
                monitors = tuple(m.strip() for m in args.monitors.split(",") if m.strip())
                if not monitors:
                    raise ValueError("--monitors: name at least one of S3, S4, or leave the option out for the "
                                     "default")
            result = check_batch(p0, g0, p1, g1, slide_ids=s1, threshold=args.threshold, alpha=args.alpha,
                                 n_permutations=args.permutations, baseline_prevalence=args.baseline_prevalence,
                                 monitors=monitors)
        except ValueError as e:
            sys.exit(str(e))
        print(render_text(result))
        if args.html:
            with open(args.html, "w", encoding="utf-8") as f:
                f.write(render_html(result))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                _dump_json(result.to_dict(), f)
        sys.exit(0)

    if args.command == "score":
        import numpy as np
        from wsidrift.monitor.divergence import Tier1Monitor
        from wsidrift.monitor.validity_score import ValidityMonitor

        try:
            X_ref = _load_features(args.reference, args.header)
            X_dep = _load_features(args.deployment, args.header)
            g_ref = _load_groups(args.reference_groups)
            g_dep = _load_groups(args.deployment_groups)
        except ValueError as e:
            sys.exit(str(e))

        tier1 = Tier1Monitor(
            mmd_threshold=args.mmd_threshold,
            wass_threshold=args.wass_threshold,
            alpha=args.alpha,
            n_permutations=args.permutations,
        )
        try:
            from wsidrift.guards import settings

            settings(alpha=args.alpha, n_permutations=args.permutations)
            if (g_ref is None) != (g_dep is None):
                raise ValueError("pass --reference-groups and --deployment-groups together, or neither")
            result = ValidityMonitor(tier1.fit(X_ref, groups=g_ref)).score(X_dep, groups=g_dep)
        except ValueError as e:
            sys.exit(str(e))
        print(result.summary_line())

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                _dump_json(result.to_dict(), f)
            print(f"Result saved to {args.output}")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
