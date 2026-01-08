# modules/viz_static.py
from __future__ import annotations

import numpy as np
import pandas as pd

import holoviews as hv
from holoviews import opts

hv.extension("bokeh")


def plot_efficiency_vs_dominance(df: pd.DataFrame, color_by: str = "category") -> hv.Element:
    """Scatter: views/subscriber vs subscribers (log-log)."""
    d = df.dropna(subset=["subscribers", "views_per_subscriber"]).copy()
    d = d[(d["subscribers"] > 0) & (d["views_per_subscriber"] > 0)]
    d = d[np.isfinite(d["subscribers"]) & np.isfinite(d["views_per_subscriber"])]

    if color_by not in d.columns:
        color_by = "country" if "country" in d.columns else None

    hover = [c for c in ["youtuber", "country", color_by] if c and c in d.columns]
    pts = hv.Points(d, kdims=["subscribers", "views_per_subscriber"], vdims=hover)
    return pts.opts(
        opts.Points(
            title="Efficiency vs Dominance — Views per Subscriber vs Subscribers",
            width=950, height=520,
            xlabel="Subscribers (count)", ylabel="Views per Subscriber (views/subscriber)",
            tools=["hover"], size=6, alpha=0.55,
            logx=True, logy=True,
            show_grid=False,
            color=color_by if color_by in d.columns else None,
            legend_position="right",
        )
    )


def plot_efficiency_box_by_group(df: pd.DataFrame, group_col: str, top_k: int = 12) -> hv.Overlay:
    """Box + jitter: views/subscriber by group (top_k by median)."""
    d = df.dropna(subset=["views_per_subscriber", group_col]).copy()
    d = d[(d["views_per_subscriber"] > 0) & np.isfinite(d["views_per_subscriber"])]

    top_groups = (
        d.groupby(group_col)["views_per_subscriber"]
        .median()
        .sort_values(ascending=False)
        .head(top_k)
        .index
    )
    d = d[d[group_col].isin(top_groups)]

    boxes = hv.BoxWhisker(d, kdims=[group_col], vdims=["views_per_subscriber"])
    pts = hv.Scatter(
        d.sample(min(2500, len(d)), random_state=7),
        kdims=[group_col],
        vdims=["views_per_subscriber"],
    )

    return (boxes * pts).opts(
        opts.BoxWhisker(
            title=f"Engagement Efficiency by {group_col.title()} — Views per Subscriber",
            width=980, height=520,
            xlabel="Group", ylabel="Views per Subscriber (views/subscriber)",
            show_grid=False, tools=["hover"],
            box_fill_alpha=0.35,
        ),
        opts.Scatter(size=3, alpha=0.25, jitter=0.25, tools=["hover"]),
        opts.NdOverlay(legend_position="right"),
    ).redim(
        views_per_subscriber=hv.Dimension("views_per_subscriber", label="Views per Subscriber (views/subscriber)")
    )


def plot_growth_vs_scale_band(df: pd.DataFrame, sub30_col: str = "subscribers_for_last_30_days") -> hv.Overlay:
    """Area band + median line: 30-day growth rate vs subscribers (log-x)."""
    if sub30_col not in df.columns:
        raise ValueError(f"Missing column: {sub30_col}")

    d = df.dropna(subset=["subscribers", sub30_col]).copy()
    d = d[(d["subscribers"] > 0) & (d[sub30_col] >= 0)]
    d["growth_rate_30d"] = d[sub30_col] / d["subscribers"]

    bins = np.logspace(np.log10(d["subscribers"].min()), np.log10(d["subscribers"].max()), 18)
    d["sub_bin"] = pd.cut(d["subscribers"], bins=bins, include_lowest=True)

    g = d.groupby("sub_bin")["growth_rate_30d"].agg(
        q25=lambda s: s.quantile(0.25),
        med="median",
        q75=lambda s: s.quantile(0.75),
    )
    g["sub_mid"] = [iv.mid for iv in g.index]

    band = hv.Area(g, kdims=["sub_mid"], vdims=["q25", "q75"]).opts(alpha=0.25, tools=["hover"])
    line = hv.Curve(g, kdims=["sub_mid"], vdims=["med"]).opts(line_width=3, tools=["hover"])

    return (band * line).opts(
        title="30-Day Subscriber Growth Rate vs Channel Size (Median with IQR Band)",
        width=950, height=520,
        xlabel="Subscribers (binned midpoint)",
        ylabel="30-day Growth Rate (subs_last_30_days / subscribers)",
        logx=True, show_grid=False,
    )


def plot_pareto_frontier(df: pd.DataFrame) -> hv.Overlay:
    """Scatter + Pareto frontier: best views/subscriber at each subscriber level."""
    d = df.dropna(subset=["subscribers", "views_per_subscriber", "youtuber", "country"]).copy()
    d = d[(d["subscribers"] > 0) & (d["views_per_subscriber"] > 0)]
    d = d[np.isfinite(d["subscribers"]) & np.isfinite(d["views_per_subscriber"])]
    d = d.sort_values("subscribers")

    frontier, max_eff = [], -np.inf
    for _, r in d.iterrows():
        v = float(r["views_per_subscriber"])
        if v > max_eff:
            frontier.append(r)
            max_eff = v

    frontier_df = pd.DataFrame(frontier)
    base = hv.Points(
        d.sample(min(4000, len(d)), random_state=5),
        kdims=["subscribers", "views_per_subscriber"],
        vdims=["youtuber", "country"],
    ).opts(size=5, alpha=0.35, tools=["hover"])

    front = hv.Curve(frontier_df, kdims=["subscribers"], vdims=["views_per_subscriber"]).opts(line_width=3)
    return (base * front).opts(
        title="Efficiency–Dominance Trade-off: Pareto Frontier of YouTube Channels",
        width=950, height=520,
        xlabel="Subscribers (dominance)",
        ylabel="Views per Subscriber (efficiency)",
        logx=True, logy=True,
        show_grid=False,
    )


def plot_geo_points_efficiency(df: pd.DataFrame, min_n: int = 3) -> hv.Element:
    """Geo scatter (lon/lat): median efficiency per country (size by n)."""
    for c in ["latitude", "longitude", "views_per_subscriber", "country"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    geo = df.dropna(subset=["latitude", "longitude", "views_per_subscriber", "country"]).copy()
    geo = geo[(geo["views_per_subscriber"] > 0) & np.isfinite(geo["views_per_subscriber"])]

    keep = geo["country"].value_counts()
    keep_countries = keep[keep >= min_n].index
    geo = geo[geo["country"].isin(keep_countries)]

    g = geo.groupby("country").agg(
        lat=("latitude", "median"),
        lon=("longitude", "median"),
        med=("views_per_subscriber", "median"),
        q25=("views_per_subscriber", lambda s: s.quantile(0.25)),
        q75=("views_per_subscriber", lambda s: s.quantile(0.75)),
        n=("views_per_subscriber", "size"),
    ).reset_index()

    return hv.Points(g, kdims=["lon", "lat"], vdims=["country", "med", "q25", "q75", "n"]).opts(
        title=f"Geography of Efficiency — Median Views per Subscriber (countries with ≥ {min_n} channels)",
        width=950, height=520,
        xlabel="Longitude", ylabel="Latitude",
        tools=["hover"],
        size=hv.dim("n") ** 0.5,
        color="med",
        alpha=0.8,
        show_grid=False,
    )


def plot_age_vs_efficiency_band(df: pd.DataFrame, current_year: int = 2025) -> hv.Overlay:
    """Band + line: efficiency vs channel age (median ± IQR)."""
    d = df.dropna(subset=["created_year", "views_per_subscriber"]).copy()
    d = d[(d["views_per_subscriber"] > 0) & np.isfinite(d["views_per_subscriber"])]

    d["channel_age"] = (current_year - d["created_year"]).astype(int)
    d = d[(d["channel_age"] >= 0) & (d["channel_age"] <= 20)]

    bins = np.arange(0, 21, 2)
    d["age_bin"] = pd.cut(d["channel_age"], bins=bins, include_lowest=True)

    g = d.groupby("age_bin")["views_per_subscriber"].agg(
        q25=lambda s: s.quantile(0.25),
        median="median",
        q75=lambda s: s.quantile(0.75),
    ).dropna()

    age_mid = np.array([iv.mid for iv in g.index.astype(object)], dtype=float)
    data = {
        "age_mid": age_mid,
        "q25": g["q25"].to_numpy(float),
        "q75": g["q75"].to_numpy(float),
        "median": g["median"].to_numpy(float),
    }

    band = hv.Area(data, kdims="age_mid", vdims=["q25", "q75"]).opts(alpha=0.25, tools=["hover"])
    line = hv.Curve(data, kdims="age_mid", vdims="median").opts(line_width=3, tools=["hover"])

    return (band * line).opts(
        title="Engagement Efficiency vs Channel Age (Median ± IQR)",
        width=950, height=520,
        xlabel="Channel Age (years)",
        ylabel="Views per Subscriber (efficiency)",
        show_grid=False,
    )


def plot_dominance_composition(df: pd.DataFrame, group_col: str, top_countries: int = 12) -> hv.Element:
    """Stacked bars: within-country subscriber share by group."""
    d = df.dropna(subset=["country", "subscribers", group_col]).copy()
    d = d[d["subscribers"] > 0]

    top = (
        d.groupby("country")["subscribers"].sum()
        .sort_values(ascending=False)
        .head(top_countries).index
    )
    d = d[d["country"].isin(top)]

    agg = d.groupby(["country", group_col])["subscribers"].sum().reset_index()
    tot = agg.groupby("country")["subscribers"].transform("sum")
    agg["share"] = agg["subscribers"] / tot

    return hv.Bars(agg, kdims=["country", group_col], vdims=["share"]).opts(
        stacked=True,
        width=950, height=520,
        title=f"Dominance Composition — Subscriber Share by {group_col.replace('_',' ').title()} (Top Countries)",
        xlabel="Country", ylabel="Share of Subscribers (within country)",
        tools=["hover"], show_grid=False, xrotation=45,
        legend_position="right",
    )


def plot_top_efficiency_channels(df: pd.DataFrame, metric_col: str, min_subs: int = 1_000_000, topn: int = 15) -> hv.Element:
    """Bar chart: top channels by chosen efficiency metric."""
    need = ["youtuber", "country", "subscribers", metric_col]
    d = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    d = d[(d["subscribers"] > 0) & (d[metric_col] > 0)]
    d = d[np.isfinite(d["subscribers"]) & np.isfinite(d[metric_col])]
    d = d[d["subscribers"] >= min_subs]

    top = d.sort_values(metric_col, ascending=False).head(topn).copy()
    top["label"] = top["youtuber"].astype(str) + " (" + top["country"].astype(str) + ")"

    return hv.Bars(top, kdims="label", vdims=metric_col).opts(
        title=f"Top {topn} Channels by {metric_col} (min {min_subs:,} subscribers)",
        width=950, height=520,
        xlabel="Channel (Country)",
        ylabel=metric_col,
        tools=["hover"], show_grid=False, xrotation=45,
    )


def plot_efficiency_histogram(df: pd.DataFrame) -> hv.Overlay:
    """Histogram of views/subscriber with median marker, trimmed 1–99%."""
    d = df.dropna(subset=["views_per_subscriber", "subscribers"]).copy()
    d = d[(d["views_per_subscriber"] > 0) & (d["subscribers"] > 0)]
    d = d[np.isfinite(d["views_per_subscriber"])]

    lo, hi = d["views_per_subscriber"].quantile([0.01, 0.99])
    x = d["views_per_subscriber"].clip(lo, hi)

    hist = hv.Histogram(np.histogram(x, bins=35)).opts(
        title="Distribution of Views per Subscriber (trimmed to 1st–99th percentile)",
        width=950, height=520,
        xlabel="Views per Subscriber (views/subscriber)",
        ylabel="Number of Channels",
        show_grid=False, tools=["hover"],
    )
    med = float(np.median(x))
    vline = hv.VLine(med).opts(line_width=3)

    return (hist * vline).opts(width=950, height=520)


def plot_lorenz_concentration(df: pd.DataFrame, k: int = 200) -> hv.Overlay:
    """Lorenz-style subscriber concentration with top-k highlight."""
    d = df.dropna(subset=["subscribers"]).copy()
    d = d[(d["subscribers"] > 0) & np.isfinite(d["subscribers"])]

    subs = np.sort(d["subscribers"].to_numpy())
    n = len(subs)
    cum = np.cumsum(subs)
    total = float(cum[-1])

    x = np.arange(1, n + 1) / n
    y = cum / total

    eq = hv.Curve([(0, 0), (1, 1)]).opts(line_dash="dashed", line_width=2, alpha=0.7)
    curve = hv.Curve((x, y), kdims=["Share of channels (small → large)"], vdims=["Share of total subscribers"]).opts(
        width=950, height=520,
        title=f"Subscriber Concentration — Top {k} channels share of total subscribers",
        xlabel="Share of channels (from smallest → largest)",
        ylabel="Share of total subscribers",
        tools=["hover"], show_grid=False, line_width=3,
    )

    kk = min(int(k), n)
    idx0 = max(0, n - kk)
    x2 = x[idx0:]
    y2 = y[idx0:]
    top_share = 1.0 - (cum[idx0 - 1] / total if idx0 > 0 else 0.0)

    area = hv.Area((np.r_[x2[0], x2], np.r_[y2[0], y2])).opts(alpha=0.25)
    vline = hv.VLine(x2[0]).opts(alpha=0.25, line_width=2)
    note = hv.Text(0.58, 0.12, f"Top {kk} channels hold ~{top_share*100:.1f}% of subscribers").opts(text_font_size="12pt")

    return curve * eq * area * vline * note


def plot_final_control_bar(df: pd.DataFrame) -> hv.Element:
    """Final conclusion bar: top 1% / 5% / 10% vs remaining share."""
    d = df.dropna(subset=["subscribers"]).copy()
    subs = np.sort(d["subscribers"].values)[::-1]
    total = subs.sum()
    n = len(subs)

    groups = {
        "Top 1% channels": int(0.01 * n),
        "Top 5% channels": int(0.05 * n),
        "Top 10% channels": int(0.10 * n),
    }

    shares = {}
    for label, k in groups.items():
        k = max(1, k)
        shares[label] = subs[:k].sum() / total * 100.0
    shares["Remaining 90% channels"] = 100.0 - shares["Top 10% channels"]

    plot_df = pd.DataFrame({"Group": list(shares.keys()), "Subscriber share (%)": list(shares.values())})

    bars = hv.Bars(plot_df, kdims="Group", vdims="Subscriber share (%)").opts(
        width=900, height=500,
        title="Final Conclusion: Who Controls YouTube Subscribers?",
        ylabel="Share of total subscribers (%)",
        xlabel="Channel group",
        tools=["hover"],
        color="Group",
        show_grid=False,
        ylim=(0, 100),
        xrotation=20,
        bar_width=0.7,
    )
    labels = hv.Labels([(g, v + 2, f"{v:.1f}%") for g, v in zip(plot_df["Group"], plot_df["Subscriber share (%)"])]).opts(
        text_font_size="10pt"
    )
    return bars * labels
