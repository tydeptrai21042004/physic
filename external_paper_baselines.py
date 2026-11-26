"""Shared OBB annotation validation utilities."""
from pathlib import Path
def parse_names(data):
    import yaml
    payload = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
    names = payload.get("names")
    if isinstance(names, dict):
        names = [name for _, name in sorted(names.items(), key=lambda kv: int(kv[0]))]
    if not isinstance(names, list) or not names:
        raise ValueError("The dataset YAML must supply an ordered nonempty class 'names' list/dict")
    if len({str(n) for n in names}) != len(names):
        raise ValueError("Dataset class names must be unique")
    return payload, [str(name) for name in names]


def validate_obb_line(line, class_count):
    """Validate source OBB annotation without changing its geometry."""
    fields = line.split()
    if len(fields) != 9:
        raise ValueError(f"Expected class + 8 normalized OBB coordinates, got {len(fields)} columns")
    cl = int(fields[0])
    if str(cl) != fields[0] or not 0 <= cl < class_count:
        raise ValueError(f"Invalid class {fields[0]!r} for {class_count} categories")
    coords = [float(x) for x in fields[1:]]
    if not all(0 <= x <= 1 for x in coords):
        raise ValueError("OBB labels must be normalized into [0,1]")
    xs = coords[::2]
    ys = coords[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Invalid zero-area oriented bounding box")
    return None
