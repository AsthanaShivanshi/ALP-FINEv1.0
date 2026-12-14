import io
from unittest.mock import patch

import matplotlib.pyplot as plt
from IPython.display import Image, display


def _show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    display(Image(buf.read()))
    plt.close(fig)


def capture_and_show(fn):
    before = set(plt.get_fignums())
    with patch.object(plt, "close", lambda *a: None):
        fn()
    for n in set(plt.get_fignums()) - before:
        _show(plt.figure(n))
