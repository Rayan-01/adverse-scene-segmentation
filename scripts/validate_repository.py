"""Check notebook syntax, project files, and documentation links."""

import argparse
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIRS = ("notebooks", "results", "docs", "scripts", ".github")
ROOT_FILES = (
    "README.md",
    "requirements.txt",
    "requirements-training.txt",
    ".gitignore",
    ".gitattributes",
)


def project_files():
    files = [ROOT / name for name in ROOT_FILES]
    for name in PROJECT_DIRS:
        files.extend(
            p
            for p in (ROOT / name).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and ".ipynb_checkpoints" not in p.parts
        )
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nbformat",
        action="store_true",
        help="Also validate notebook schema with nbformat",
    )
    args = parser.parse_args()
    errors = []
    notebooks = 0
    # Look for common credential formats.
    secrets = [
        re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
        re.compile(r"AKIA[A-Z0-9]{16}"),
        re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{40,}"),
        re.compile("-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ]
    files = project_files()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            errors.append(f"Missing project file: {rel}")
            continue
        if path.stat().st_size >= 25 * 1024**2:
            errors.append(f"Oversized project file (25 MiB limit): {rel}")
        if path.suffix in (
            ".pt",
            ".pth",
            ".ckpt",
            ".zip",
            ".pem",
            ".key",
        ) or path.name in (".env", "kaggle.json"):
            errors.append(f"Unexpected archive, weights, or credential file: {rel}")
        if path.suffix not in (
            ".py",
            ".md",
            ".json",
            ".ipynb",
            ".csv",
            ".tex",
            ".txt",
            ".yml",
        ):
            continue
        content = path.read_text(encoding="utf-8")
        if any(pattern.search(content) for pattern in secrets):
            errors.append(f"Possible credential detected: {rel} (value suppressed)")
        if path.suffix == ".json":
            json.loads(content)
        if path.suffix == ".py":
            compile(content, rel, "exec")
        if path.suffix == ".ipynb":
            notebook = json.loads(content)
            notebooks += 1
            if args.nbformat:
                import nbformat

                nbformat.validate(nbformat.reads(content, as_version=4))
            ids = []
            has_outputs = False
            for i, cell in enumerate(notebook["cells"]):
                ids.append(cell.get("id"))
                if cell["cell_type"] == "code":
                    if cell.get("execution_count") is None:
                        errors.append(
                            f"Missing saved execution count: {rel} cell {i}"
                        )
                    has_outputs = has_outputs or bool(cell.get("outputs"))
                    for output in cell.get("outputs", []):
                        if output.get("output_type") == "error":
                            errors.append(f"Saved cell error: {rel} cell {i}")
                    source = "".join(cell["source"])
                    if "D:/Research/ACDC" in source or "C:\\Users\\" in source:
                        errors.append(f"Local path in notebook source: {rel} cell {i}")
                    tree = ast.parse(source, filename=f"{rel}:cell{i}")
                    compile(tree, f"{rel}:cell{i}", "exec")
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Assign) and any(
                            isinstance(t, ast.Name) and t.id == "WORKER_SOURCE"
                            for t in node.targets
                        ):
                            compile(
                                ast.literal_eval(node.value),
                                f"{rel}:embedded-worker",
                                "exec",
                            )
            if None in ids or len(set(ids)) != len(ids):
                errors.append(f"Notebook cell IDs are missing or duplicated: {rel}")
            if not has_outputs:
                errors.append(f"Notebook has no saved outputs: {rel}")
        if path.suffix == ".md":
            for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", content):
                if target.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                target = target.split("#")[0]
                if target and not (path.parent / target).exists():
                    errors.append(f"Broken local link in {rel}: {target}")
    if notebooks != 6:
        errors.append(f"Expected 6 notebooks; found {notebooks}")
    if errors:
        raise SystemExit("\n".join(errors))
    size = sum(p.stat().st_size for p in files)
    print(
        f"PASS: {len(files)} project files, {notebooks} notebooks with saved outputs, {size / 1024**2:.2f} MiB."
    )
    print(
        "Python and embedded workers compile; local Markdown links resolve; credential scan passed."
    )


if __name__ == "__main__":
    main()
