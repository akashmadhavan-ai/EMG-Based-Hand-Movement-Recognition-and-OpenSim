from pathlib import Path
import shutil

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

FOLDERS = {
    ".csv": "CSV",
    ".png": "PNG",
    ".npy": "NPY",
    ".txt": "TXT",
    ".pdf": "PDF",
}

# Create folders
for folder in set(FOLDERS.values()) | {"OTHER"}:
    (RESULTS_DIR / folder).mkdir(exist_ok=True)

moved = 0
skipped = 0

print("Organizing project results...\n")

for file in list(RESULTS_DIR.iterdir()):

    if not file.is_file():
        continue

    destination_folder = FOLDERS.get(
        file.suffix.lower(), "OTHER"
    )

    destination = RESULTS_DIR / destination_folder / file.name

    # Never overwrite an existing file
    if destination.exists():
        print(f"[SKIPPED] {file.name} - destination exists")
        skipped += 1
        continue

    shutil.move(str(file), str(destination))

    print(f"[MOVED] {file.name} -> {destination_folder}/")
    moved += 1

print("\n========== ORGANIZATION SUMMARY ==========")
print(f"Files moved: {moved}")
print(f"Files skipped: {skipped}")

print("\nOrganization completed.")