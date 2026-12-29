import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == "scripts" else Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"

# Matches Path(r"D:\OpenSim_Project...") or r"D:\OpenSim_Project..."
PATH_OBJ_RE = re.compile(r'Path\(\s*r?["\']D:[\\/]+OpenSim_Project(?:[\\/]+([^"\']*))?["\']\s*\)')
RAW_STR_RE = re.compile(r'r?["\']D:[\\/]+OpenSim_Project[\\/]+([^"\']+)["\']')

# Files where the match is inside a docstring or error message (handle manually)
SKIP_FILES = {"audit_manifest.py", "run_arm26_emg_sim.py"}


def to_relative_expr(subpath: str | None) -> str:
    base = "Path(__file__).resolve().parents[2]"
    if not subpath:
        return base
    parts = [p for p in re.split(r"[\\/]+", subpath.strip()) if p]
    if not parts:
        return base
    joined = " / ".join(f'"{p}"' for p in parts)
    return f"{base} / {joined}"


def ensure_path_import(text: str) -> str:
    if re.search(r"\bfrom\s+pathlib\s+import\s+.*\bPath\b", text):
        return text
    if re.search(r"\bimport\s+pathlib\b", text):
        return text
    lines = text.splitlines(keepends=True)
    insert_at = 0
    for i, line in enumerate(lines):
        if line.startswith("#") or line.strip() == "":
            insert_at = i + 1
            continue
        if line.startswith("from __future__"):
            insert_at = i + 1
            continue
        break
    lines.insert(insert_at, "from pathlib import Path\n")
    return "".join(lines)


def transform_file(py_path: Path, apply: bool) -> list[str]:
    original = py_path.read_text(encoding="utf-8")
    updated = original
    changes = []

    def repl_path_obj(m):
        new_expr = to_relative_expr(m.group(1))
        changes.append(f"  - {m.group(0)}\n  + {new_expr}")
        return new_expr

    def repl_raw_str(m):
        new_expr = to_relative_expr(m.group(1))
        changes.append(f"  - {m.group(0)}\n  + {new_expr}")
        return new_expr

    # 1. Replace Path(r"D:\OpenSim_Project\...") first
    updated = PATH_OBJ_RE.sub(repl_path_obj, updated)

    # 2. Replace bare r"D:\OpenSim_Project\..." strings
    updated = RAW_STR_RE.sub(repl_raw_str, updated)

    if updated != original:
        updated = ensure_path_import(updated)
        if apply:
            py_path.write_text(updated, encoding="utf-8")
    return changes


def main():
    parser = argparse.ArgumentParser(description="Replace hard-coded D:\\OpenSim_Project paths in src/")
    parser.add_argument("--apply", action="store_true", help="Write changes to disk (default is dry-run)")
    args = parser.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== fix_src_paths ({mode}) | Scanning: {SRC_DIR} ===\n")

    total_files = 0
    for py_path in sorted(SRC_DIR.rglob("*.py")):
        if py_path.name in SKIP_FILES:
            print(f"[SKIP] {py_path.relative_to(REPO_ROOT)} (manual edit: docstring/message)")
            continue
        changes = transform_file(py_path, apply=args.apply)
        if changes:
            total_files += 1
            print(f"[{'UPDATED' if args.apply else 'WOULD UPDATE'}] {py_path.relative_to(REPO_ROOT)}")
            for c in changes:
                print(c)
            print()

    print(f"Done. {total_files} file(s) {'updated' if args.apply else 'would be updated'}.")
    if not args.apply and total_files > 0:
        print("Re-run with --apply to write these changes.")


if __name__ == "__main__":
    main()