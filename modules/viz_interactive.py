# modules/viz_interactive.py
from __future__ import annotations

import numpy as np
import pandas as pd

import holoviews as hv
from holoviews import streams
import panel as pn

hv.extension("bokeh")
pn.extension()


def dashboard_metric_vs_subscribers(df: pd.DataFrame) -> pn.Column:
    """Interactive Plot: metric selector + min subscriber slider (throttled)."""
    metrics = {
        "Views per Subscriber (efficiency)": "views_per_subscriber",
        "Views per Upload (efficiency)": "views_per_upload",
    }

    w_metric = pn.widgets.Select(name="Efficiency metric (Y)", options=list(metrics), value=list(metrics)[0])

    max_end = int(df["subscribers"].quantile(0.99)) if "subscribers" in df.columns else 10_000_000
    w_min_subs = pn.widgets.IntSlider(
        name="Minimum subscribers",
        start=0, end=max_end,
        step=max(100_000, max_end // 50),
        value=min(1_000_000, max_end),
    )

    def _plot(metric_name: str, min_subs: int):
        ycol = metrics[metric_name]
        d = df.dropna(subset=["subscribers", ycol, "country"]).copy()
        d = d[(d["subscribers"] >= min_subs) & (d[ycol] > 0)]
        d = d[np.isfinite(d["subscribers"]) & np.isfinite(d[ycol])]

        if len(d) < 30:
            return pn.pane.Alert(f"Not enough data after filtering (n={len(d)}). Lower 'Minimum subscribers'.", alert_type="warning")

        top_countries = (
            d.groupby("country")["subscribers"].sum()
            .sort_values(ascending=False).head(8).index
        )
        d["country_grp"] = np.where(d["country"].isin(top_countries), d["country"], "Other")

        lo, hi = d[ycol].quantile([0.02, 0.98])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            return pn.pane.Alert("Metric values are unstable after filtering. Try a lower filter.", alert_type="warning")

        d = d[(d[ycol] >= lo) & (d[ycol] <= hi)]
        if len(d) < 30:
            return pn.pane.Alert(f"Too few points after trimming outliers (n={len(d)}). Lower filter.", alert_type="warning")

        d = d.sample(min(2500, len(d)), random_state=12)
        return hv.Points(d, kdims=["subscribers", ycol], vdims=["youtuber", "country_grp"]).opts(
            title="Efficiency vs Dominance (Linear) — Top Countries Highlighted",
            width=950, height=520,
            xlabel="Subscribers (dominance)",
            ylabel=metric_name,
            tools=["hover"],
            size=6, alpha=0.6,
            color="country_grp",
            legend_position="right",
            show_grid=False,
        )

    return pn.Column(
        pn.Row(w_metric, w_min_subs),
        pn.bind(_plot, w_metric, w_min_subs.param.value_throttled),
    )


def dashboard_topn_efficiency(df: pd.DataFrame) -> pn.Column:
    """Interactive Plot: metric selector + top-N slider (throttled)."""
    metrics = {
        "Views per Subscriber (efficiency)": "views_per_subscriber",
        "Views per Upload (efficiency)": "views_per_upload",
    }
    w_metric = pn.widgets.Select(name="Efficiency metric", options=list(metrics), value=list(metrics)[0])
    w_topn = pn.widgets.IntSlider(name="Top N channels", start=5, end=30, step=1, value=15)

    def _plot(metric_name: str, topn: int):
        ycol = metrics[metric_name]
        d = df.dropna(subset=["youtuber", "country", "subscribers", ycol]).copy()
        d = d[(d["subscribers"] > 0) & (d[ycol] > 0)]
        d = d[np.isfinite(d["subscribers"]) & np.isfinite(d[ycol])]

        min_subs = 1_000_000
        d = d[d["subscribers"] >= min_subs]
        if len(d) < topn:
            return pn.pane.Alert(f"Not enough channels after filter (min_subs={min_subs:,}).", alert_type="warning")

        top = d.sort_values(ycol, ascending=False).head(topn).copy()
        top["label"] = top["youtuber"].astype(str) + " (" + top["country"].astype(str) + ")"
        return hv.Bars(top, kdims="label", vdims=[ycol, "subscribers"]).opts(
            title=f"Top {topn} Channels by {metric_name} (min {min_subs:,} subscribers)",
            width=950, height=520,
            xlabel="Channel (Country)",
            ylabel=metric_name,
            tools=["hover"], show_grid=False, xrotation=45,
        )

    return pn.Column(
        pn.Row(w_metric, w_topn),
        pn.bind(_plot, w_metric, w_topn.param.value_throttled),
    )


def dashboard_boxplot_group_selector(df: pd.DataFrame) -> pn.Column:
    """Interactive Plot: choose group (category/channel_type/country) and show efficiency distribution."""
    group_options = ["country"]
    if "category" in df.columns:
        group_options.insert(0, "category")
    if "channel_type" in df.columns and "channel_type" not in group_options:
        group_options.insert(0, "channel_type")

    w_group = pn.widgets.Select(name="Group by", options=group_options, value=group_options[0])

    def _plot(group_by: str):
        d = df.dropna(subset=[group_by, "views_per_subscriber", "subscribers"]).copy()
        d = d[(d["views_per_subscriber"] > 0) & (d["subscribers"] > 0)]
        d = d[np.isfinite(d["views_per_subscriber"])]

        counts = d[group_by].value_counts()
        d = d[d[group_by].isin(counts[counts >= 6].index)]

        top_groups = (
            d.groupby(group_by)["subscribers"].sum()
            .sort_values(ascending=False).head(12).index
        )
        d = d[d[group_by].isin(top_groups)]

        lo, hi = d["views_per_subscriber"].quantile([0.02, 0.98])
        d = d[(d["views_per_subscriber"] >= lo) & (d["views_per_subscriber"] <= hi)]

        return hv.BoxWhisker(d, kdims=[group_by], vdims=["views_per_subscriber"]).opts(
            title=f"Efficiency Distribution by {group_by.replace('_',' ').title()} (Top 12 by subscribers)",
            width=950, height=520,
            xlabel="",
            ylabel="Views per Subscriber (efficiency)",
            tools=["hover"], show_grid=False, xrotation=45,
            box_fill_alpha=0.35,
        )

    return pn.Column(w_group, pn.bind(_plot, w_group))


def dashboard_range_scatter(df: pd.DataFrame) -> pn.Column:
    """Interactive Plot: metric selector + subscriber range slider (throttled), no giant legend."""
    metrics = {"Views per Subscriber": "views_per_subscriber", "Views per Upload": "views_per_upload"}
    w_metric = pn.widgets.Select(name="Efficiency metric (Y)", options=list(metrics), value="Views per Upload")

    subs_max = int(df["subscribers"].quantile(0.99)) if "subscribers" in df.columns else 10_000_000
    w_range = pn.widgets.IntRangeSlider(
        name="Subscriber range",
        start=0, end=subs_max,
        value=(0, subs_max),
        step=max(100_000, subs_max // 80),
    )

    def _empty(msg: str):
        empty = pd.DataFrame({"subscribers": [], "metric_value": []})
        return hv.Points(empty, kdims=["subscribers", "metric_value"]).opts(
            title=msg, width=950, height=520,
            xlabel="Subscribers (dominance)", ylabel="Efficiency metric (Y)",
            tools=["hover"], size=6, alpha=0.55,
            show_grid=False, show_legend=False,
        )

    def _plot(metric_name: str, sub_range):
        metric_col = metrics[metric_name]
        lo, hi = sub_range

        d = df.dropna(subset=["subscribers", metric_col, "country"]).copy()
        d = d[(d["subscribers"] >= lo) & (d["subscribers"] <= hi)]
        d = d[(d["subscribers"] > 0) & (d[metric_col] > 0)]
        d = d[np.isfinite(d["subscribers"]) & np.isfinite(d[metric_col])]

        if len(d) < 30:
            return _empty("Too few channels in this subscriber range — expand the range.")

        d["metric_value"] = d[metric_col].astype(float)

        ylo, yhi = d["metric_value"].quantile([0.02, 0.98])
        if not np.isfinite(ylo) or not np.isfinite(yhi) or ylo >= yhi:
            return _empty("Metric values unstable in this range — expand range or switch metric.")

        d = d[(d["metric_value"] >= ylo) & (d["metric_value"] <= yhi)]
        if len(d) < 30:
            return _empty("Too few channels after trimming outliers — expand the range.")

        d = d.sample(min(2500, len(d)), random_state=18)

        return hv.Points(d, kdims=["subscribers", "metric_value"], vdims=["youtuber", "country"]).opts(
            title=f"Efficiency vs Dominance (Linear) — {metric_name} by Subscriber Range",
            width=950, height=520,
            xlabel="Subscribers (dominance)",
            ylabel=metric_name,
            tools=["hover"], size=6, alpha=0.55,
            color="country",
            show_grid=False,
            show_legend=False,
        )

    return pn.Column(
        pn.Row(w_metric, w_range),
        pn.bind(_plot, w_metric, w_range.param.value_throttled),
    )


def dashboard_tap_country_summary(df: pd.DataFrame) -> pn.Row:
    """Interactive Plot: click a country point to see summary table (no sliders/dropdowns)."""
    need = ["subscribers", "views_per_subscriber", "country", "youtuber"]
    d0 = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    d0 = d0[(d0["subscribers"] > 0) & (d0["views_per_subscriber"] > 0)]
    d0 = d0[np.isfinite(d0["subscribers"]) & np.isfinite(d0["views_per_subscriber"])]

    top_countries = (
        d0.groupby("country")["subscribers"].sum()
        .sort_values(ascending=False).head(12).index
    )
    d0["country_grp"] = np.where(d0["country"].isin(top_countries), d0["country"], "Other")

    centroids = (
        d0.groupby("country_grp")
        .agg(
            subscribers_med=("subscribers", "median"),
            eff_med=("views_per_subscriber", "median"),
            n=("youtuber", "size"),
        )
        .reset_index()
    )

    channels = hv.Points(
        d0.sample(min(2500, len(d0)), random_state=21),
        kdims=["subscribers", "views_per_subscriber"],
        vdims=["youtuber", "country_grp"],
    ).opts(
        title="Efficiency vs Dominance — click a country point to inspect (no sliders/dropdowns)",
        width=950, height=520,
        xlabel="Subscribers (dominance)",
        ylabel="Views per Subscriber (efficiency)",
        tools=["hover"], size=5, alpha=0.20,
        color="country_grp", show_grid=False, show_legend=False,
    )

    country_pts = hv.Points(
        centroids,
        kdims=["subscribers_med", "eff_med"],
        vdims=["country_grp", "n"],
    ).opts(tools=["tap", "hover"], size=12, alpha=0.9)

    tap = streams.Selection1D(source=country_pts)

    def summary(index):
        if not index:
            return pn.pane.Markdown(
                "### Selection\nClick one of the **large country points** to see its summary here.",
                sizing_mode="stretch_width",
            )
        i = index[0]
        sel = centroids.iloc[i]["country_grp"]
        dd = d0[d0["country_grp"] == sel].copy()
        q25, q75 = dd["views_per_subscriber"].quantile([0.25, 0.75])
        out = pd.DataFrame([{
            "Country group": sel,
            "Channels (n)": int(len(dd)),
            "Median subscribers": float(dd["subscribers"].median()),
            "Median views/subscriber": float(dd["views_per_subscriber"].median()),
            "IQR views/subscriber (25–75%)": float(q75 - q25),
        }])
        return pn.pane.DataFrame(out, index=False, sizing_mode="stretch_width")

    return pn.Row(
        channels * country_pts,
        pn.Column(pn.bind(summary, tap.param.index), sizing_mode="stretch_width", width=360),
    )


def dashboard_search_highlight_channel(df: pd.DataFrame) -> pn.Column:
    """Interactive Plot: TextInput search highlights channel(s) on scatter."""
    need = ["youtuber", "subscribers", "views_per_subscriber", "country"]
    d = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    d = d[(d["subscribers"] > 0) & (d["views_per_subscriber"] > 0)]
    d = d[np.isfinite(d["subscribers"]) & np.isfinite(d["views_per_subscriber"])]

    bg = d.sample(min(3500, len(d)), random_state=33)
    w = pn.widgets.TextInput(name="Search a channel (exact or partial)", placeholder="e.g., MrBeast")

    def view(search_text: str):
        base = hv.Points(bg, kdims=["subscribers", "views_per_subscriber"], vdims=["youtuber", "country"]).opts(
            title="Efficiency vs Dominance — search and highlight a channel",
            width=950, height=520,
            xlabel="Subscribers (dominance)",
            ylabel="Views per Subscriber (efficiency)",
            tools=["hover"], size=5, alpha=0.25,
            color="country",
            show_grid=False, show_legend=False,
        )
        s = (search_text or "").strip()
        if not s:
            return base

        m = d[d["youtuber"].astype(str).str.contains(s, case=False, na=False)].copy()
        if len(m) == 0:
            note = hv.Text(0.5, 0.05, f"No match for: {s!r}").opts(text_font_size="12pt")
            return base * note

        m = m.sort_values("subscribers", ascending=False).head(8)
        hi = hv.Points(m, kdims=["subscribers", "views_per_subscriber"], vdims=["youtuber", "country"]).opts(
            size=12, alpha=0.95, line_width=2, tools=["hover"]
        )
        return base * hi

    return pn.Column(w, pn.bind(view, w))
