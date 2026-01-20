from pathlib import Path

def find_free_filename(file_path: str) -> Path:
    """
    Returns a free file path as a Path object.
    If 'file_path.ext' exists, returns 'file_path_1.ext', 'file_path_2.ext', etc.
    Creates parent directories if they don't exist.
    """
    file_path = Path(file_path)  # convert to Path
    base = file_path.stem
    ext = file_path.suffix
    parent = file_path.parent

    counter = 0
    new_path = file_path

    while new_path.exists():
        counter += 1
        new_path = parent / f"{base}_{counter}{ext}"

    # Ensure parent directory exists
    new_path.parent.mkdir(parents=True, exist_ok=True)

    return new_path