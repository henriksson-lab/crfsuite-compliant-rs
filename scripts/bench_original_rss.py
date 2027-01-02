#!/usr/bin/env python3
"""Compare this port with original CRFSuite on real IWA data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time


SYNTHETIC_FIXTURE = pathlib.Path("test_data/bench_10k.txt").resolve()
TIME_RE = {
    "elapsed": re.compile(r"Elapsed \(wall clock\) time .*: (.+)$"),
    "rss_kb": re.compile(r"Maximum resident set size \(kbytes\): (\d+)$"),
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_output_sha256(path: pathlib.Path, drop_elapsed: bool = False) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for line in fh:
            if drop_elapsed and line.startswith(b"Elapsed time:"):
                continue
            h.update(line)
    return h.hexdigest()


def dataset_meta(path: pathlib.Path) -> dict[str, int | str]:
    items = 0
    sequences = 0
    in_seq = False
    with path.open("rb") as fh:
        lines = 0
        for raw in fh:
            lines += 1
            if raw.strip():
                items += 1
                in_seq = True
            elif in_seq:
                sequences += 1
                in_seq = False
        if in_seq:
            sequences += 1
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "lines": lines,
        "sequences": sequences,
        "items": items,
    }


def parse_elapsed(value: str) -> float:
    parts = value.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(value)


def run_timed(
    name: str,
    binary_label: str,
    command: list[str],
    out_dir: pathlib.Path,
    env: dict[str, str] | None = None,
) -> dict[str, str | float | int]:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{binary_label}_{name}_{time.time_ns()}")
    stdout_path = out_dir / f"{safe_name}.stdout"
    stderr_path = out_dir / f"{safe_name}.stderr"
    time_path = out_dir / f"{safe_name}.time"
    full_command = ["/usr/bin/time", "-v", "-o", str(time_path), *command]
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        proc = subprocess.run(full_command, stdout=stdout, stderr=stderr, check=False, env=env)
    time_text = time_path.read_text(encoding="utf-8", errors="replace")
    elapsed = math.nan
    rss_kb = -1
    for line in time_text.splitlines():
        if match := TIME_RE["elapsed"].search(line):
            elapsed = parse_elapsed(match.group(1))
        if match := TIME_RE["rss_kb"].search(line):
            rss_kb = int(match.group(1))
    if math.isnan(elapsed) or rss_kb < 0:
        raise SystemExit(f"failed to parse /usr/bin/time -v output for {binary_label} {name}: {time_path}")
    return {
        "name": name,
        "binary": binary_label,
        "command": " ".join(command),
        "exit_code": proc.returncode,
        "elapsed_s": elapsed,
        "max_rss_kb": rss_kb,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def env_with_library_path(path: pathlib.Path | None) -> dict[str, str]:
    env = os.environ.copy()
    if path is not None:
        old = env.get("LD_LIBRARY_PATH")
        libraries = [str(path), str(path.parents[1] / "cqdb" / ".libs")]
        if old:
            libraries.append(old)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    return env


def ensure_real_dataset(path: pathlib.Path, meta: dict[str, int | str], allow_synthetic: bool, min_items: int) -> None:
    if path.resolve() == SYNTHETIC_FIXTURE and not allow_synthetic:
        raise SystemExit("refusing synthetic test_data/bench_10k.txt; pass --allow-synthetic to override")
    if int(meta["items"]) < min_items:
        raise SystemExit(f"dataset has {meta['items']} items; pass --min-items to lower the threshold")


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else math.nan


def binary_order(run: int, c_bin: pathlib.Path, rust_bin: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    order = [("c", c_bin), ("rust", rust_bin)]
    if run % 2:
        order.reverse()
    return order


def write_markdown(path: pathlib.Path, metadata: dict[str, object], rows: list[dict[str, object]], parity: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["name"]), str(row["binary"])), []).append(row)

    lines = [
        "# Original CRFSuite Benchmark",
        "",
        f"Generated: `{metadata['generated_utc']}`",
        "",
        "## Dataset",
        "",
        f"- Train: `{metadata['train']['path']}` ({metadata['train']['items']} items, {metadata['train']['sequences']} sequences, {metadata['train']['bytes']} bytes)",
        f"- Train SHA-256: `{metadata['train']['sha256']}`",
        f"- Test: `{metadata['test']['path']}` ({metadata['test']['items']} items, {metadata['test']['sequences']} sequences, {metadata['test']['bytes']} bytes)",
        f"- Test SHA-256: `{metadata['test']['sha256']}`",
        f"- Runs per command: `{metadata['runs']}`",
        f"- Timer: `/usr/bin/time -v` (`{metadata['timer_parse']}`)",
        f"- Binary order: `{metadata['binary_order']}`",
        "",
        "## Results",
        "",
        "| Task | Binary | Mean wall s | Mean max RSS MiB | Runs |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in sorted(grouped):
        sample = grouped[key]
        elapsed = mean([float(r["elapsed_s"]) for r in sample])
        rss = mean([float(r["max_rss_kb"]) / 1024.0 for r in sample])
        lines.append(f"| `{key[0]}` | `{key[1]}` | {elapsed:.3f} | {rss:.1f} | {len(sample)} |")

    lines.extend(
        [
            "",
            "## Output Parity",
            "",
            "`tag-t-q` parity ignores the final self-reported elapsed-time line; speed and RSS are measured only by `/usr/bin/time -v`.",
            "",
            "| Check | Equal | C SHA-256 | Rust SHA-256 |",
            "|---|---:|---|---|",
        ]
    )
    for item in parity:
        lines.append(f"| `{item['name']}` | `{item['equal']}` | `{item['c_sha256']}` | `{item['rust_sha256']}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--c-bin", default="crfsuite/frontend/.libs/crfsuite")
    parser.add_argument("--rust-bin", default="target/release/crfsuite-compliant-rs")
    parser.add_argument("--out-dir", default="benchmarks/latest")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--algos", default="lbfgs,ap,pa,arow")
    parser.add_argument("--min-items", type=int, default=100_000)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--skip-tag-dump", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")

    train = pathlib.Path(args.train).resolve()
    test = pathlib.Path(args.test).resolve()
    c_bin = pathlib.Path(args.c_bin).resolve()
    rust_bin = pathlib.Path(args.rust_bin).resolve()
    c_lib_dir = c_bin.parents[2] / "lib" / "crf" / ".libs"
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_meta = dataset_meta(train)
    test_meta = dataset_meta(test)
    ensure_real_dataset(train, train_meta, args.allow_synthetic, args.min_items)
    for binary in (c_bin, rust_bin):
        if not binary.exists():
            raise SystemExit(f"missing binary: {binary}")
    if not c_lib_dir.exists():
        raise SystemExit(f"missing original CRFSuite library directory: {c_lib_dir}")

    rows: list[dict[str, object]] = []
    parity: list[dict[str, object]] = []
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    if not algos:
        raise SystemExit("--algos must name at least one training algorithm")

    models = {"c": out_dir / "model.c.lbfgs", "rust": out_dir / "model.rust.lbfgs"}
    envs = {"c": env_with_library_path(c_lib_dir), "rust": env_with_library_path(None)}
    for run in range(args.runs):
        for algo in algos:
            for label, binary in binary_order(run, c_bin, rust_bin):
                model = out_dir / f"model.{label}.{algo}.{run}.bin"
                command = [str(binary), "learn", "-m", str(model), "-a", algo, str(train)]
                row = run_timed(f"train-{algo}", label, command, out_dir, env=envs[label])
                if row["exit_code"] != 0:
                    raise SystemExit(f"{label} {row['name']} exited {row['exit_code']}; see {row['stderr']}")
                row["run"] = run
                rows.append(row)
                if algo == "lbfgs" and run == 0:
                    models[label] = model

    if not args.skip_tag_dump:
        if "lbfgs" not in algos:
            raise SystemExit("tag/dump checks need a C-trained lbfgs model; include lbfgs or pass --skip-tag-dump")
        tag_modes = {
            "tag-plain": ["tag", "-m", str(models["c"]), str(test)],
            "tag-p-i": ["tag", "-m", str(models["c"]), "-p", "-i", str(test)],
            "tag-l": ["tag", "-m", str(models["c"]), "-l", str(test)],
            "tag-t-q": ["tag", "-m", str(models["c"]), "-t", "-q", str(test)],
            "dump": ["dump", str(models["c"])],
        }
        for run in range(args.runs):
            for name, args_tail in tag_modes.items():
                outputs = {}
                for label, binary in binary_order(run, c_bin, rust_bin):
                    row = run_timed(
                        name, label, [str(binary), *args_tail], out_dir, env=envs[label]
                    )
                    if row["exit_code"] != 0:
                        raise SystemExit(
                            f"{label} {row['name']} exited {row['exit_code']}; see {row['stderr']}"
                        )
                    row["run"] = run
                    rows.append(row)
                    outputs[label] = pathlib.Path(str(row["stdout"]))
                if run == 0:
                    drop_elapsed = name == "tag-t-q"
                    c_hash = normalized_output_sha256(outputs["c"], drop_elapsed=drop_elapsed)
                    rust_hash = normalized_output_sha256(
                        outputs["rust"], drop_elapsed=drop_elapsed
                    )
                    parity.append(
                        {
                            "name": name,
                            "equal": c_hash == rust_hash,
                            "c_sha256": c_hash,
                            "rust_sha256": rust_hash,
                        }
                    )

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train": train_meta,
        "test": test_meta,
        "runs": args.runs,
        "c_bin": str(c_bin),
        "rust_bin": str(rust_bin),
        "timer": "/usr/bin/time -v",
        "timer_parse": "required",
        "binary_order": "alternating_by_run_starting_c",
        "cwd": os.getcwd(),
        "argv": sys.argv,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    write_markdown(out_dir / "README.md", metadata, rows, parity)
    print(out_dir / "README.md")


if __name__ == "__main__":
    main()
