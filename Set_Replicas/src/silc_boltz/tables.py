"""Tablas estilo paper renderizadas como PNG (matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED, RULE, SURFACE = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#fcfcfb"


def draw_table(df, title, path, note=None, bold_last_col=True, first_col_w=2.9, col_w=1.05,
               text_cols=False, group_rules=False, col_groups=None, cell_colors=None):
    """Tabla estilo paper: titulo, reglas horizontales (sin grilla). Numeros a la derecha; con
    text_cols=True las columnas van a la izquierda. col_w puede ser una lista (ancho por columna).
    group_rules=True dibuja una regla fina antes de cada fila cuyo rotulo no esta vacio.
    col_groups: lista de (rotulo, n_columnas) para un encabezado superior agrupado.
    cell_colors: DataFrame del mismo tamano que df con un color de fondo por celda (o None)."""
    nrow, ncol = df.shape
    row_h = 0.34
    widths = col_w if isinstance(col_w, (list, tuple)) else [col_w] * ncol
    edges = [first_col_w + sum(widths[:j]) for j in range(ncol + 1)]
    width = edges[-1]
    extra = row_h if col_groups else 0
    note_h = 0.2 + 0.17 * (note.count("\n") + 1) if note else 0.15   # crece con las lineas de la nota
    height = 0.75 + extra + row_h * (nrow + 1) + note_h
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    pad = 0.12
    ax.text(pad, 0.32, title, fontsize=11, fontweight="bold", color=INK, va="center")
    y0 = 0.62
    ax.hlines(y0, pad, width - pad, color=INK, lw=1.2)
    if col_groups:
        j = 0
        for label, span in col_groups:
            x0, x1 = edges[j] + pad, edges[j + span] - pad
            if label:
                ax.text((x0 + x1) / 2, y0 + row_h / 2, label, fontsize=9.5, fontweight="bold",
                        color=INK, va="center", ha="center")
                ax.hlines(y0 + row_h * 0.92, x0, x1, color=RULE, lw=0.8)
            j += span
        y0 += row_h
    yh = y0 + row_h / 2
    ax.text(pad, yh, df.index.name or "", fontsize=9.5, fontweight="bold", color=INK, va="center")
    def cx(j):
        return (edges[j], "left") if text_cols else (edges[j + 1] - pad, "right")

    for j, c in enumerate(df.columns):
        x, ha = cx(j)
        ax.text(x, yh, c, fontsize=9.5, fontweight="bold", color=INK, va="center", ha=ha)
    ax.hlines(y0 + row_h, pad, width - pad, color=RULE, lw=0.8)
    for i, (label, row) in enumerate(df.iterrows()):
        y = y0 + row_h * (i + 1.5)
        if i and (str(label).startswith("Total") or (group_rules and str(label))):
            ax.hlines(y - row_h / 2, pad, width - pad, color=RULE, lw=0.8)
        ax.text(pad, y, label, fontsize=9.5, color=INK, va="center")
        if cell_colors is not None:   # recuadro dentro de las reglas; el numero se corre para dejar margen
            for j, c in enumerate(cell_colors.iloc[i]):
                if c:
                    ax.add_patch(plt.Rectangle((edges[j] - pad + 0.02, y - row_h / 2 + 0.015), widths[j] - 0.02,
                                               row_h - 0.03, color=c, lw=0, zorder=0))
        for j, v in enumerate(row):
            x, ha = cx(j)
            if cell_colors is not None and not text_cols:
                x -= 0.08
            ax.text(x, y, v, fontsize=9.5, va="center", ha=ha, color=INK,
                    fontweight="bold" if bold_last_col and j == ncol - 1 else "normal")
    yb = y0 + row_h * (nrow + 1)
    ax.hlines(yb, pad, width - pad, color=INK, lw=1.2)
    if note:
        ax.text(pad, yb + 0.12, note, fontsize=8, color=INK2, va="top", linespacing=1.4)
    fig.savefig(path, dpi=250, facecolor=SURFACE)
    plt.close(fig)
