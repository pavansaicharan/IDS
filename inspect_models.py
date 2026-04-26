#!/usr/bin/env python3
"""
Inspect serialized model files in the `models` folder.

Usage:
    python inspect_models.py
    python inspect_models.py --models-dir models
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from pprint import pformat
from typing import Any


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def summarize_object(obj: Any, max_items: int = 10) -> str:
    """Return a compact readable summary for common model/container types."""
    obj_type = type(obj)
    lines = [f"Type: {obj_type.__module__}.{obj_type.__name__}"]

    has_params = hasattr(obj, "get_params")
    if has_params:
        try:
            params = obj.get_params()
            lines.append("Params:")
            lines.append(pformat(params, width=100))
        except Exception as exc:  # pragma: no cover
            lines.append(f"Could not read params: {exc}")

    if isinstance(obj, dict):
        keys = list(obj.keys())
        lines.append(f"Dict size: {len(keys)}")
        preview = keys[:max_items]
        lines.append(f"Keys preview ({len(preview)}): {preview}")
        for key in preview:
            value = obj[key]
            lines.append(f"  - {key!r}: {type(value).__name__}")
            if hasattr(value, "classes_"):
                classes = getattr(value, "classes_", None)
                if classes is not None:
                    lines.append(f"    classes_: {list(classes)}")
    elif isinstance(obj, (list, tuple, set)):
        seq = list(obj)
        lines.append(f"Length: {len(seq)}")
        preview = seq[:max_items]
        lines.append("Preview:")
        lines.append(pformat(preview, width=100))
    else:
        # Fall back to repr for unknown object types. Skip this for sklearn-like
        # models where repr can trigger attribute access errors across versions.
        if not has_params:
            lines.append("Representation:")
            try:
                lines.append(pformat(obj, width=100))
            except Exception as exc:
                lines.append(f"Could not render representation: {exc}")

    return "\n".join(lines)


def maybe_print_tree_rules(model: Any) -> None:
    """Print text rules for sklearn DecisionTree-like models when available."""
    tree_obj = getattr(model, "tree_", None)
    if tree_obj is None:
        return

    print("\nDetected tree-based model. Attempting to export text rules...\n")
    try:
        from sklearn.tree import export_text  # Imported lazily

        feature_names = getattr(model, "feature_names_in_", None)
        rules = export_text(model, feature_names=list(feature_names) if feature_names is not None else None)
        print(rules)
    except Exception as exc:
        print(f"Could not export tree rules: {exc}")


def inspect_pickle_file(path: Path) -> None:
    print_header(f"FILE: {path}")
    try:
        with path.open("rb") as f:
            obj = pickle.load(f)
    except Exception as exc:
        print(f"Failed to load pickle: {exc}")
        return

    print(summarize_object(obj))
    maybe_print_tree_rules(obj)


def inspect_non_pickle_file(path: Path, bytes_to_show: int = 200) -> None:
    print_header(f"FILE: {path}")
    print("Non-pickle file. Showing first bytes (hex preview):")
    try:
        with path.open("rb") as f:
            data = f.read(bytes_to_show)
        print(data.hex(" "))
    except Exception as exc:
        print(f"Failed to read file: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect model files in a folder.")
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory containing model files (default: models).",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if not models_dir.exists() or not models_dir.is_dir():
        raise SystemExit(f"Directory not found: {models_dir}")

    files = sorted([p for p in models_dir.iterdir() if p.is_file()])
    if not files:
        raise SystemExit(f"No files found in: {models_dir}")

    print(f"Inspecting {len(files)} file(s) in: {models_dir.resolve()}")
    for file_path in files:
        if file_path.suffix.lower() == ".pkl":
            inspect_pickle_file(file_path)
        else:
            inspect_non_pickle_file(file_path)

    print("\nDone.")


if __name__ == "__main__":
    # Keep script deterministic if user runs from a different working directory.
    os.chdir(Path(__file__).resolve().parent)
    main()
