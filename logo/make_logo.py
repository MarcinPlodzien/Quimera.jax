"""Draws the Quimera.jax logo (logo/quimera-jax-logo.png and -dark.png) with matplotlib, in the style of the family:
a creature forming the letter Q, deep navy body, one glowing accent colour, breath of circuit traces. The chimera is
three animals in one, as the library is qudits and bosons in one register: a lion head on the ring (the Q), goat
horns, and a serpent tail that is the stroke of the Q. The breath carries qubit dots and a ladder of Fock levels.
Run: python logo/make_logo.py (from the repository folder)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon, Wedge
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
NAVY, NAVY_LIGHT, NAVY_DARK = "#1d3a57", "#2f5679", "#10243a"
ACCENT, ACCENT_LIGHT = "#9b5cf6", "#c9a7ff"          # violet: Qraken is green, Cerber and SmoQ are orange-red


def ring(ax, centre, outer, inner, start, end):
    """The body of the Q as layered annular wedges (a cheap shading from dark outside to light inside)."""
    layers = 8
    for k in range(layers):
        t = k / (layers - 1)
        dark, light = (np.array(matplotlib.colors.to_rgb(name)) for name in (NAVY_DARK, NAVY_LIGHT))
        colour = dark * (1 - t) + light * t
        r_out = outer - (outer - inner) * k / layers
        ax.add_patch(Wedge(centre, r_out, start, end, width=(outer - inner) / layers + 1, color=colour, zorder=2))


def scales(ax, centre, radius, start, end, count, size):
    """Glowing dots along the body (qubits) in the accent colour."""
    for angle in np.linspace(np.radians(start), np.radians(end), count):
        x, y = centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)
        ax.add_patch(Circle((x, y), size * 1.9, color=ACCENT_LIGHT, alpha=0.25, zorder=3))
        ax.add_patch(Circle((x, y), size, color=ACCENT, zorder=4))


def smooth_band(ax, points, widths, colour, zorder):
    """A tapered band along a polyline (serpent tail, horn)."""
    points = np.asarray(points, float)
    tangents = np.gradient(points, axis=0)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    left = points + normals * np.asarray(widths)[:, None] / 2
    right = points - normals * np.asarray(widths)[:, None] / 2
    ax.add_patch(Polygon(np.vstack([left, right[::-1]]), closed=True, color=colour, zorder=zorder, lw=0))


def draw(dark: bool, filename: str):
    background = "#0d1726" if dark else "white"
    body_text = "#e8eef6" if dark else NAVY
    fig = plt.figure(figsize=(15.36, 10.24), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1536)
    ax.set_ylim(0, 1024)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(background)

    centre, outer, inner = (700, 560), 235, 150
    ring(ax, centre, outer, inner, -40, 300)                       # the Q
    scales(ax, centre, (outer + inner) / 2, 115, 285, 11, 7)

    # serpent tail: the stroke of the Q, growing out of the ring at the lower right and ending in a snake head
    s = np.linspace(0, 1, 60)
    middle = (outer + inner) / 2
    start = np.array(centre) + middle * np.array([np.cos(np.radians(-40)), np.sin(np.radians(-40))])
    tail = np.stack([start[0] + 230 * s + 20 * np.sin(np.pi * s), start[1] - 175 * s + 40 * s ** 2], axis=1)
    smooth_band(ax, tail, (outer - inner) * (1 - 0.65 * s), NAVY, 3)
    smooth_band(ax, tail + [-4, 8], (outer - inner) * (1 - 0.65 * s) * 0.4, NAVY_LIGHT, 3)
    head = tail[-1]
    ax.add_patch(Polygon([head + [-12, 22], head + [52, 6], head + [56, -4], head + [-10, -20]], color=NAVY_DARK,
                         zorder=4))
    ax.add_patch(Circle(head + [22, 6], 5, color=ACCENT, zorder=5))
    ax.plot([head[0] + 56, head[0] + 78, head[0] + 90], [head[1] + 1, head[1] + 3, head[1] + 12], color=ACCENT,
            lw=2.5, zorder=4, solid_capstyle="round")
    ax.plot([head[0] + 78, head[0] + 92], [head[1] + 3, head[1] - 6], color=ACCENT, lw=2.5, zorder=4,
            solid_capstyle="round")
    for k in range(5):                                                # dots along the tail: a ladder of levels
        point = tail[8 + 9 * k] + [-4, 8]
        ax.add_patch(Circle(point, 5, color=ACCENT, zorder=5))

    # goat horns behind the head
    for offset, scale, colour in ((-30, 0.9, NAVY_DARK), (0, 1.0, "#5b7088")):
        t = np.linspace(0, 1.6 * np.pi, 70)
        radius = scale * (70 - 14 * t)
        horn = np.stack([800 + offset - 40 * t / np.pi + radius * np.cos(np.pi / 2 + t),
                         820 + radius * np.sin(np.pi / 2 + t) - 30], axis=1)
        smooth_band(ax, horn, scale * np.linspace(38, 8, 70), colour, 5)

    # lion head, low-poly, facing right, sitting on the ring at the upper right
    hx, hy = 830, 735
    for layer, (r_tip, r_base, colour, phase) in enumerate(((128, 70, NAVY_DARK, 0.0), (105, 60, "#24486b", 0.5))):
        angles = np.linspace(np.radians(55), np.radians(320), 10)
        step = angles[1] - angles[0]
        for angle in angles + phase * step:
            tip = (hx - 20 + r_tip * np.cos(angle), hy + 5 + r_tip * np.sin(angle))
            left = (hx - 20 + r_base * np.cos(angle - 0.7 * step), hy + 5 + r_base * np.sin(angle - 0.7 * step))
            right = (hx - 20 + r_base * np.cos(angle + 0.7 * step), hy + 5 + r_base * np.sin(angle + 0.7 * step))
            ax.add_patch(Polygon([left, tip, right, (hx - 20, hy + 5)], color=colour, zorder=5 + 0.1 * layer))
    face = [(hx - 55, hy + 55), (hx + 20, hy + 62), (hx + 78, hy + 25), (hx + 92, hy - 5), (hx + 70, hy - 22),
            (hx + 40, hy - 18), (hx + 30, hy - 48), (hx - 20, hy - 60), (hx - 60, hy - 20)]
    ax.add_patch(Polygon(face, color=NAVY, zorder=6))
    ax.add_patch(Polygon([(hx - 55, hy + 55), (hx + 20, hy + 62), (hx + 10, hy + 10), (hx - 40, hy)],
                         color=NAVY_LIGHT, zorder=7))
    ax.add_patch(Polygon([(hx + 20, hy + 62), (hx + 78, hy + 25), (hx + 10, hy + 10)], color="#4a7196", zorder=7))
    ax.add_patch(Polygon([(hx + 10, hy + 10), (hx + 78, hy + 25), (hx + 92, hy - 5), (hx + 40, hy - 18)],
                         color=NAVY, zorder=7))
    ax.add_patch(Polygon([(hx + 40, hy - 18), (hx + 70, hy - 22), (hx + 60, hy - 40), (hx + 30, hy - 48)],
                         color=NAVY_DARK, zorder=7))                 # open lower jaw
    ax.add_patch(Polygon([(hx - 30, hy + 75), (hx - 5, hy + 110), (hx + 10, hy + 62)], color=NAVY_DARK, zorder=6))
    eye = (hx + 35, hy + 30)
    ax.add_patch(Circle(eye, 20, color=ACCENT_LIGHT, alpha=0.35, zorder=8))
    ax.add_patch(Circle(eye, 10, color=ACCENT, zorder=9))
    ax.add_patch(Circle(eye, 4, color="white", zorder=10))

    # breath: circuit traces, qubit dots and a Fock ladder, fanning out from the mouth
    mouth = np.array([hx + 92, hy - 12])
    generator = np.random.default_rng(7)
    for k in range(9):
        angle = np.radians(-28 + 7 * k)
        length = 150 + 60 * generator.random()
        bend = mouth + np.array([np.cos(angle), np.sin(angle)]) * length * 0.55
        end = bend + np.array([length * 0.45, 0])
        ax.plot([mouth[0], bend[0], end[0]], [mouth[1], bend[1], end[1]], color=ACCENT, lw=2.2, alpha=0.85,
                zorder=4, solid_capstyle="round")
        ax.add_patch(Circle(end, 6, facecolor=background, edgecolor=ACCENT, lw=2.2, zorder=5))
    for k in range(40):
        point = mouth + [80 + 260 * generator.random(), -110 + 220 * generator.random()]
        ax.add_patch(Circle(point, 1.5 + 3.5 * generator.random(), color=ACCENT_LIGHT if k % 3 else ACCENT,
                            alpha=0.5 + 0.5 * generator.random(), zorder=4))
    ladder_x = mouth[0] + 200
    for level in range(5):                                            # |0> .. |4>, spacing as sqrt grows
        y = mouth[1] - 70 + 34 * level
        ax.plot([ladder_x, ladder_x + 70], [y, y], color=ACCENT, lw=2.6, alpha=0.9, zorder=5)
    ax.plot([ladder_x + 35, ladder_x + 35], [mouth[1] - 70, mouth[1] + 66], color=ACCENT_LIGHT, lw=1.6, zorder=5,
            linestyle=(0, (3, 3)))

    font = FontProperties(family="Ubuntu", weight="medium")
    text = ax.text(768, 175, "Quimera.jax", ha="center", va="center", fontsize=92, color=body_text,
                   fontproperties=font)
    text.set_path_effects([patheffects.Normal()])
    fig.savefig(HERE / filename, facecolor=background, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    draw(False, "quimera-jax-logo.png")
    draw(True, "quimera-jax-logo-dark.png")
