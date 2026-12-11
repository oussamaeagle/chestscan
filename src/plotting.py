"""Style graphique commun (sobre, lisible)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6bd1"]
RED = "#dc3c3d"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CMAP = "turbo"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.prop_cycle": plt.cycler(color=COLORS), "legend.frameon": False,
    })


def fr(x: float, nd: int = 3) -> str:
    """Format décimal français."""
    return f"{x:.{nd}f}".replace(".", ",")


def save_compact(fig, path, dpi: int = 110):
    """Enregistre une figure riche en images (radios) en PNG palette 256 couleurs (~4x plus léger)."""
    fig.savefig(path, dpi=dpi)
    compact(path)


def compact(path):
    from PIL import Image

    with Image.open(path) as im:
        q = im.convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q.save(path, optimize=True)
