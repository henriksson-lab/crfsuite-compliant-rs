#!/usr/bin/env python3
"""Prepare CoNLL-2000 chunking data in CRFSuite IWA format."""

from __future__ import annotations

import argparse
import io
import pathlib
import urllib.request
import zipfile


DEFAULT_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/conll2000.zip"

TEMPLATES = (
    (("w", -2),),
    (("w", -1),),
    (("w", 0),),
    (("w", 1),),
    (("w", 2),),
    (("w", -1), ("w", 0)),
    (("w", 0), ("w", 1)),
    (("pos", -2),),
    (("pos", -1),),
    (("pos", 0),),
    (("pos", 1),),
    (("pos", 2),),
    (("pos", -2), ("pos", -1)),
    (("pos", -1), ("pos", 0)),
    (("pos", 0), ("pos", 1)),
    (("pos", 1), ("pos", 2)),
    (("pos", -2), ("pos", -1), ("pos", 0)),
    (("pos", -1), ("pos", 0), ("pos", 1)),
    (("pos", 0), ("pos", 1), ("pos", 2)),
)


def escape(src: str) -> str:
    return src.replace(":", "__COLON__")


def read_sequences(text: str) -> list[list[dict[str, str | list[str]]]]:
    sequences: list[list[dict[str, str | list[str]]]] = []
    seq: list[dict[str, str | list[str]]] = []
    for line in text.splitlines():
        if not line:
            if seq:
                sequences.append(seq)
                seq = []
            continue
        fields = line.split(" ")
        if len(fields) < 3:
            raise ValueError(f"too few fields in line: {line!r}")
        seq.append({"w": fields[0], "pos": fields[1], "y": fields[2], "F": []})
    if seq:
        sequences.append(seq)
    return sequences


def add_features(seq: list[dict[str, str | list[str]]]) -> None:
    for template in TEMPLATES:
        name = "|".join(f"{field}[{offset}]" for field, offset in template)
        for i, item in enumerate(seq):
            values = []
            for field, offset in template:
                j = i + offset
                if j < 0 or j >= len(seq):
                    values = []
                    break
                values.append(str(seq[j][field]))
            if values:
                item["F"].append(f"{name}={'|'.join(values)}")  # type: ignore[index]
    if seq:
        seq[0]["F"].append("__BOS__")  # type: ignore[index]
        seq[-1]["F"].append("__EOS__")  # type: ignore[index]


def write_iwa(path: pathlib.Path, sequences: list[list[dict[str, str | list[str]]]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for seq in sequences:
            add_features(seq)
            for item in seq:
                fields = [str(item["y"])]
                fields.extend(escape(feature) for feature in item["F"])  # type: ignore[arg-type]
                out.write("\t".join(fields))
                out.write("\n")
            out.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out-dir", default=".tmp/conll2000")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_path = out_dir / "conll2000.zip"
    if not archive_path.exists():
        with urllib.request.urlopen(args.url) as response:
            archive_path.write_bytes(response.read())

    with zipfile.ZipFile(archive_path) as zf:
        train_text = io.TextIOWrapper(zf.open("conll2000/train.txt"), encoding="utf-8").read()
        test_text = io.TextIOWrapper(zf.open("conll2000/test.txt"), encoding="utf-8").read()

    write_iwa(out_dir / "train.iwa", read_sequences(train_text))
    write_iwa(out_dir / "test.iwa", read_sequences(test_text))
    print(out_dir / "train.iwa")
    print(out_dir / "test.iwa")


if __name__ == "__main__":
    main()
