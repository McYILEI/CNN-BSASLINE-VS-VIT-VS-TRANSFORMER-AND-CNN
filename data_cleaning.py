# =============================================================================
# Data Cleaning Module
# Steps: corrupted detection → exact dedup (MD5) → near-dedup (pHash) → report
# Operates on raw class directories BEFORE train/val/test split.
# =============================================================================

import hashlib
import shutil
import time
from pathlib import Path
from PIL import Image

try:
    import imagehash
    _HAS_IMAGEHASH = True
except ImportError:
    _HAS_IMAGEHASH = False
    print("[Warning] imagehash is not installed — near-duplicate step will be skipped.")
    print("          Install it with:  pip install imagehash")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Directories to always exclude from class discovery
_DEFAULT_SKIP = {"split_data", "trash", "__pycache__", "checkpoints", ".git"}


# =============================================================================
# Class Directory Discovery (shared with snake_skin_classification.py)
# =============================================================================

def discover_class_dirs(src_dir: str, extra_skip: set = None) -> list:
    """
    Return all leaf class directories under src_dir (up to 2 levels deep).

    Strategy:
      - If a direct child of src_dir contains image files → it IS a class dir.
      - If a direct child contains NO image files but has subdirs with images
        → it is a wrapper dir (e.g. Varanus_dataset/, Turtle_images/);
        its image-bearing children become class dirs.

    This handles arbitrary wrapper directories without hardcoding names.
    Excludes hidden dirs, __pycache__, split_data, trash, checkpoints, etc.

    Returns list of Path objects sorted by name.
    """
    skip = _DEFAULT_SKIP | (extra_skip or set())
    src_path = Path(src_dir)
    class_dirs = []

    def _has_images(d: Path) -> bool:
        return any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir() if f.is_file())

    for d in src_path.iterdir():
        if not d.is_dir():
            continue
        if d.name in skip or d.name.startswith(".") or d.name.startswith("__"):
            continue
        if _has_images(d):
            # Leaf class dir (e.g. "Morelia viridis/", "PRGB_images/")
            class_dirs.append(d)
        else:
            # Wrapper dir — recurse one level (e.g. Varanus_dataset/, Turtle_images/)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and not sub.name.startswith(".") and _has_images(sub):
                    class_dirs.append(sub)

    return sorted(class_dirs, key=lambda p: p.name)


# =============================================================================
# Step 1 — Corrupted Image Detection
# =============================================================================

def _detect_corrupted(class_dirs: list, trash_root: Path) -> dict:
    """
    Try PIL verify + load on every image.
    Corrupted files → trash/corrupted/<class_name>/
    Returns {class_name: corrupted_count}.
    """
    stats = {d.name: 0 for d in class_dirs}
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        images = [f for f in cls_dir.iterdir()
                  if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        for img in images:
            ok = True
            try:
                with Image.open(img) as im:
                    im.verify()  # check file integrity
                # verify() leaves the file handle in an unusable state; re-open to load
                with Image.open(img) as im:
                    im.load()
            except Exception:
                ok = False

            if not ok:
                dst = trash_root / "corrupted" / cls_name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.move(str(img), dst / img.name)
                stats[cls_name] += 1

        if stats[cls_name]:
            print(f"  [Corrupted] {cls_name}: {stats[cls_name]} file(s) moved")

    return stats


# =============================================================================
# Step 2 — Exact Duplicate Removal (MD5)
# =============================================================================

def _md5_of_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_exact_duplicates(class_dirs: list, trash_root: Path) -> dict:
    """
    MD5-based exact dedup across all classes.
    Same-class dups  → trash/exact_duplicates/<class>/  (keep first encountered)
    Cross-class dups → trash/cross_class_conflict/       (move ALL, print warning)
    Returns {class_name: removed_count}.
    """
    # Build global hash → [(path, cls_name)] mapping
    hash_map: dict[str, list] = {}
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        for img in sorted(cls_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                h = _md5_of_file(img)
                hash_map.setdefault(h, []).append((img, cls_name))

    stats = {d.name: 0 for d in class_dirs}

    for h, file_list in hash_map.items():
        if len(file_list) <= 1:
            continue

        classes_present = {cls for _, cls in file_list}

        if len(classes_present) > 1:
            # Cross-class conflict — move everything, warn user
            print(f"  [WARNING] Cross-class exact duplicate (md5={h[:8]}...):")
            for path, cls in file_list:
                print(f"    {cls}/{path.name}")
            dst = trash_root / "cross_class_conflict"
            dst.mkdir(parents=True, exist_ok=True)
            for path, cls in file_list:
                if path.exists():
                    shutil.move(str(path), dst / f"{cls}__{path.name}")
                    stats[cls] = stats.get(cls, 0) + 1
        else:
            # Same-class duplicates — keep first, move the rest
            cls_name = file_list[0][1]
            dst = trash_root / "exact_duplicates" / cls_name
            dst.mkdir(parents=True, exist_ok=True)
            for path, cls in file_list[1:]:
                if path.exists():
                    shutil.move(str(path), dst / path.name)
                    stats[cls_name] += 1

    for cls_name, count in stats.items():
        if count:
            print(f"  [ExactDup] {cls_name}: {count} duplicate(s) removed")

    return stats


# =============================================================================
# Step 3 — Near-Duplicate Removal (pHash, Hamming ≤ 5)
# =============================================================================

def _remove_near_duplicates(class_dirs: list, trash_root: Path) -> dict:
    """
    pHash-based near-dedup (requires imagehash).
    Hamming distance ≤ 5 → near-duplicate.
    Same-class:  keep highest resolution, move rest to trash/near_duplicates/<class>/
    Cross-class: move all to trash/cross_class_near_dup/, print warning (human review).
    Returns {class_name: removed_count}.
    """
    stats = {d.name: 0 for d in class_dirs}

    if not _HAS_IMAGEHASH:
        print("  [NearDup] Skipped — install imagehash to enable this step")
        return stats

    # Compute pHash for every surviving image
    records = []  # (phash, path, cls_name, pixel_count)
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        for img in cls_dir.iterdir():
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                try:
                    with Image.open(img) as im:
                        ph = imagehash.phash(im)
                        w, h = im.size
                        records.append((ph, img, cls_name, w * h))
                except Exception:
                    pass  # already corrupted files are already removed

    removed_paths: set = set()

    for i in range(len(records)):
        ph_i, path_i, cls_i, res_i = records[i]
        if path_i in removed_paths or not path_i.exists():
            continue

        # Find all near-duplicates of records[i]
        group = [(ph_i, path_i, cls_i, res_i)]
        for j in range(i + 1, len(records)):
            ph_j, path_j, cls_j, res_j = records[j]
            if path_j in removed_paths or not path_j.exists():
                continue
            if ph_i - ph_j <= 5:
                group.append((ph_j, path_j, cls_j, res_j))

        if len(group) <= 1:
            continue

        classes_in_group = {g[2] for g in group}

        if len(classes_in_group) > 1:
            # Cross-class near-dup — do not auto-decide, move all and warn
            print(f"  [WARNING] Cross-class near-duplicate group:")
            for _, p, c, r in group:
                print(f"    {c}/{p.name}  (res={r}px²)")
            dst = trash_root / "cross_class_near_dup"
            dst.mkdir(parents=True, exist_ok=True)
            for _, p, c, _ in group:
                if p.exists() and p not in removed_paths:
                    shutil.move(str(p), dst / f"{c}__{p.name}")
                    removed_paths.add(p)
                    stats[c] = stats.get(c, 0) + 1
        else:
            # Same class — keep the highest-resolution copy
            cls_name = group[0][2]
            best_path = max(group, key=lambda x: x[3])[1]
            dst = trash_root / "near_duplicates" / cls_name
            dst.mkdir(parents=True, exist_ok=True)
            for _, p, _, _ in group:
                if p != best_path and p.exists() and p not in removed_paths:
                    shutil.move(str(p), dst / p.name)
                    removed_paths.add(p)
                    stats[cls_name] += 1

    for cls_name, count in stats.items():
        if count:
            print(f"  [NearDup] {cls_name}: {count} near-duplicate(s) removed")

    return stats


# =============================================================================
# Step 4 — Cleaning Report
# =============================================================================

def _write_report(class_dirs, orig_counts, corrupt_stats,
                  exact_stats, near_stats, elapsed, report_path: Path):
    final_counts = {}
    for cls_dir in class_dirs:
        final_counts[cls_dir.name] = sum(
            1 for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )

    col = 30  # class name column width
    lines = [
        "=" * 75,
        "  Data Cleaning Report",
        f"  Generated : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Elapsed   : {elapsed:.1f}s",
        "=" * 75,
        "",
        f"{'Class':<{col}} {'Original':>8} {'Corrupt':>8} {'ExactDup':>9} {'NearDup':>8} {'Final':>7}",
        "-" * 75,
    ]

    for cls_dir in class_dirs:
        n = cls_dir.name
        lines.append(
            f"{n:<{col}} "
            f"{orig_counts.get(n, 0):>8} "
            f"{corrupt_stats.get(n, 0):>8} "
            f"{exact_stats.get(n, 0):>9} "
            f"{near_stats.get(n, 0):>8} "
            f"{final_counts.get(n, 0):>7}"
        )

    total_orig  = sum(orig_counts.values())
    total_corr  = sum(corrupt_stats.values())
    total_exact = sum(exact_stats.values())
    total_near  = sum(near_stats.values())
    total_final = sum(final_counts.values())

    lines += [
        "-" * 75,
        f"{'TOTAL':<{col}} {total_orig:>8} {total_corr:>8} {total_exact:>9} {total_near:>8} {total_final:>7}",
        "",
        "Archived locations:",
        "  Corrupted files       → trash/corrupted/<class>/",
        "  Exact duplicates      → trash/exact_duplicates/<class>/",
        "  Near-duplicates       → trash/near_duplicates/<class>/",
        "  Cross-class conflicts → trash/cross_class_conflict/  (review manually!)",
        "  Cross-class near-dups → trash/cross_class_near_dup/  (review manually!)",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Cleaning] Report saved → {report_path}")
    print("\n".join(lines))


# =============================================================================
# Public Entry Point
# =============================================================================

def clean_dataset(src_dir: str,
                  trash_dir: str = None,
                  report_path: str = None) -> list:
    """
    Run the full cleaning pipeline on raw class directories.
    Must be called BEFORE auto_split_dataset().

    Args:
        src_dir:     Project root containing raw class folders.
        trash_dir:   Where to move bad/duplicate files (default: <src_dir>/trash).
        report_path: Where to write the text report (default: <src_dir>/checkpoints/cleaning_report.txt).

    Returns:
        List of surviving class directory Paths (same order as discover_class_dirs).
    """
    src_path   = Path(src_dir)
    trash_root = Path(trash_dir)  if trash_dir   else src_path / "trash"
    rpt_path   = Path(report_path) if report_path else src_path / "checkpoints" / "cleaning_report.txt"
    rpt_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Data Cleaning Pipeline")
    print("=" * 60)

    t0 = time.time()
    class_dirs = discover_class_dirs(src_dir)

    if not class_dirs:
        print("[Cleaning] No class directories found — skipping.")
        return []

    print(f"[Cleaning] {len(class_dirs)} classes detected:")
    for d in class_dirs:
        print(f"  {d}")

    # Snapshot original counts before any modification
    orig_counts = {
        cls_dir.name: sum(
            1 for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )
        for cls_dir in class_dirs
    }

    print("\n[Step 1/3] Corrupted image detection ...")
    corrupt_stats = _detect_corrupted(class_dirs, trash_root)

    print("\n[Step 2/3] Exact duplicate removal (MD5) ...")
    exact_stats = _remove_exact_duplicates(class_dirs, trash_root)

    print("\n[Step 3/3] Near-duplicate removal (pHash, Hamming ≤ 5) ...")
    near_stats = _remove_near_duplicates(class_dirs, trash_root)

    elapsed = time.time() - t0
    _write_report(class_dirs, orig_counts, corrupt_stats,
                  exact_stats, near_stats, elapsed, rpt_path)

    print(f"\n[Cleaning] Finished in {elapsed:.1f}s\n")
    return class_dirs
