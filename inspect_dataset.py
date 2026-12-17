from pathlib import Path
import zipfile
from collections import Counter


PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"


def print_section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def inspect_zip(zip_path):
    print_section(f"Inspecting ZIP: {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        files = zip_ref.namelist()

    print(f"Total files/folders inside zip: {len(files)}")

    extensions = Counter(Path(f).suffix.lower() for f in files if Path(f).suffix)
    print("\nFile type counts:")
    for ext, count in extensions.most_common():
        print(f"{ext}: {count}")

    print("\nFirst 40 items inside zip:")
    for item in files[:40]:
        print(item)

    possible_mask_files = [
        f for f in files
        if any(word in f.lower() for word in ["mask", "seg", "label"])
    ]

    print("\nPossible mask-related files/folders:")
    if possible_mask_files:
        for item in possible_mask_files[:40]:
            print(item)
    else:
        print("No obvious mask files found from names.")


def inspect_folder(folder_path, max_items=80):
    print_section(f"Inspecting folder: {folder_path}")

    if not folder_path.exists():
        print("Folder does not exist yet.")
        return

    all_items = list(folder_path.rglob("*"))
    print(f"Total items found: {len(all_items)}")

    extensions = Counter(p.suffix.lower() for p in all_items if p.is_file() and p.suffix)
    print("\nFile type counts:")
    for ext, count in extensions.most_common():
        print(f"{ext}: {count}")

    print(f"\nFirst {max_items} items:")
    for item in all_items[:max_items]:
        print(item.relative_to(folder_path))

    possible_masks = [
        p for p in all_items
        if any(word in p.name.lower() for word in ["mask", "seg", "label"])
    ]

    print("\nPossible mask-related files/folders:")
    if possible_masks:
        for item in possible_masks[:40]:
            print(item.relative_to(folder_path))
    else:
        print("No obvious mask files/folders found from names.")


print_section("Project inspection")

print("Project folder:", PROJECT_DIR)
print("Data folder:", DATA_DIR)

zip_files = list(PROJECT_DIR.glob("*.zip")) + list(DATA_DIR.glob("*.zip"))

if zip_files:
    print("\nZip files found:")
    for z in zip_files:
        print(z)
else:
    print("\nNo zip files found yet.")

for zip_path in zip_files:
    inspect_zip(zip_path)

inspect_folder(DATA_DIR)

print_section("Inspection complete")