SERIES = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"


def _new_figure(title: str, x_label: str, y_label: str) -> tuple[Figure, Axes]:
    figure, axes = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    axes.set_title(title, color=INK, loc="left")
    axes.set_xlabel(x_label, color=MUTED)
    axes.set_ylabel(y_label, color=MUTED)
    axes.tick_params(colors=MUTED)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#c2c2c2")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def _save(figure: Figure, path: Path) -> Path:
    # Without the software version, the same data always gives the same file.
    figure.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(figure)
    return path
