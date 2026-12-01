# Minimal OpenCV stand-in. The training and evaluation code paths used in this repository never
# call OpenCV; the module is only imported (via opencood.visualization). Our environment had no
# OpenCV, so this stub was placed first on PYTHONPATH. Installing opencv-python-headless instead
# gives identical results.
import numpy as _np


def polylines(*a, **k):
    return None


def line(*a, **k):
    return None


def circle(*a, **k):
    return None


def putText(*a, **k):
    return None


def rectangle(*a, **k):
    return None


def addWeighted(src1, a, src2, b, g, *args, **k):
    return src1


def cvtColor(src, code, *a, **k):
    return src


def resize(src, dsize, *a, **k):
    return src


def imwrite(*a, **k):
    return True


def imread(*a, **k):
    return None


LINE_AA = 16
FONT_HERSHEY_SIMPLEX = 0
COLOR_BGR2RGB = 4
COLOR_RGB2BGR = 4
