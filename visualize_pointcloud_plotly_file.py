#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""View a saved XYZRGB point cloud in a browser with Plotly.

Example:
    python3 visualize_pointcloud_plotly_file.py \
      --pointcloud pointcloud_debug/pointcloud_base.npy \
      --title "D455 Point Cloud in SO101 Base" \
      --port 5003
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def valid_rows(pcd: np.ndarray) -> np.ndarray:
    if pcd.size == 0:
        return pcd
    return pcd[np.all(np.isfinite(pcd[:, :3]), axis=1)]


def axis_range(points: np.ndarray, axis: int, pad_ratio: float = 0.08) -> list[float]:
    values = points[:, axis]
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    span = max(hi - lo, 1e-6)
    pad = max(span * pad_ratio, 0.02)
    return [lo - pad, hi + pad]


def rgb_colors(pcd: np.ndarray) -> list[str]:
    if pcd.shape[1] >= 6:
        rgb = np.clip(pcd[:, 3:6], 0, 255).astype(np.uint8)
        return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]

    xyz = pcd[:, :3].astype(np.float32)
    mn = np.nanmin(xyz, axis=0)
    span = np.maximum(np.nanmax(xyz, axis=0) - mn, 1e-6)
    rgb = np.clip((xyz - mn) / span * 255.0, 0, 255).astype(np.uint8)
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]


def load_pointcloud(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        pcd = np.load(path)
    elif path.suffix.lower() == ".npz":
        data = np.load(path)
        key = "pointcloud" if "pointcloud" in data else data.files[0]
        pcd = data[key]
    else:
        raise ValueError("This viewer currently expects .npy or .npz XYZRGB point clouds")
    pcd = np.asarray(pcd, dtype=np.float32)
    if pcd.ndim != 2 or pcd.shape[1] < 3:
        raise ValueError(f"Point cloud must have shape (N,3+) or (N,6), got {pcd.shape}")
    return pcd


def visualize_point_cloud_plotly(
    pcd: np.ndarray,
    title: str,
    show_origin: bool,
    show_axes: bool,
    axis_size: float,
    host: str,
    port: int,
) -> None:
    from flask import Flask, render_template_string
    import plotly.graph_objs as go
    import plotly.io as pio

    cloud = valid_rows(np.asarray(pcd))
    if cloud.size == 0:
        raise ValueError("Point cloud is empty")

    xyz = cloud[:, :3]
    ranges = [axis_range(xyz, 0), axis_range(xyz, 1), axis_range(xyz, 2)]

    traces = [
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            name="point cloud",
            marker=dict(size=4, opacity=1.0, color=rgb_colors(cloud)),
        )
    ]

    if show_origin:
        traces.append(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                name="origin",
                marker=dict(size=7, color="rgb(255,0,0)", opacity=1.0),
            )
        )

    if show_axes:
        axes = [
            ("x", "rgb(220,40,40)", [0.0, axis_size], [0.0, 0.0], [0.0, 0.0]),
            ("y", "rgb(40,160,70)", [0.0, 0.0], [0.0, axis_size], [0.0, 0.0]),
            ("z", "rgb(40,90,220)", [0.0, 0.0], [0.0, 0.0], [0.0, axis_size]),
        ]
        for name, color, xs, ys, zs in axes:
            traces.append(
                go.Scatter3d(
                    x=xs,
                    y=ys,
                    z=zs,
                    mode="lines",
                    name=f"{name}-axis",
                    line=dict(color=color, width=8),
                    showlegend=False,
                )
            )

    axis_style = dict(
        showbackground=False,
        showgrid=True,
        showline=True,
        linecolor="grey",
        zeroline=False,
        gridcolor="grey",
    )
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, b=0, t=40),
        scene=dict(
            aspectmode="data",
            xaxis=dict(axis_style, title="x", range=ranges[0]),
            yaxis=dict(axis_style, title="y", range=ranges[1]),
            zaxis=dict(axis_style, title="z", range=ranges[2]),
            camera=dict(up=dict(x=0, y=0, z=1), eye=dict(x=1.35, y=-1.55, z=0.95)),
            bgcolor="white",
        ),
    )

    div = pio.to_html(fig, full_html=False)
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string("<div>{{ div|safe }}</div>", div=div)

    print(f"Open this URL: http://127.0.0.1:{port}")
    app.run(host=host, port=port, debug=True, use_reloader=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointcloud", type=Path, default=Path("pointcloud_debug/pointcloud_base.npy"))
    parser.add_argument("--title", default="RGBD Point Cloud")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5003)
    parser.add_argument("--axis-size", type=float, default=0.12)
    parser.add_argument("--no-origin", action="store_true")
    parser.add_argument("--no-axes", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pcd = load_pointcloud(args.pointcloud)
    print(f"Loaded {args.pointcloud}: shape={pcd.shape}")
    visualize_point_cloud_plotly(
        pcd,
        title=args.title,
        show_origin=not args.no_origin,
        show_axes=not args.no_axes,
        axis_size=args.axis_size,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
