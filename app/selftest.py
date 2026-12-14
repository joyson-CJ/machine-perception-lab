"""Checks the install: libraries import, the model loads, and it finds planes."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def main():
    import numpy as np
    from PIL import Image
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication  # noqa: F401
    import imageops
    from detector import Detector

    det = Detector()
    sample = os.path.join(ROOT, "dataset", "04_Geneva_large_colourful.png")
    img = np.asarray(Image.open(sample).convert("RGB"))
    planes = [d for d in det(img) if d.label == "plane"]
    print(f"  detector OK: {len(planes)} planes found in {os.path.basename(sample)}")
    if len(planes) < 5:
        print("  !! expected at least 5 planes")
        return 1
    out = imageops.apply_adjustments(img[:100, :100], dict(blur=0.5, noise=0.2, fog=0.3))
    assert out.shape == (100, 100, 3)
    print("  editor operations OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
