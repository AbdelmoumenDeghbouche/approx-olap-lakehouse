"""Stage 7: turn results/*.json into 4 charts and results/RESULTS.md. Needs no Spark."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from lakehouse import config  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"            # validated pair (colour-blind safe, 3:1 on the surface)
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
})
CHARTS = config.RESULTS / "charts"
PERCENT = FuncFormatter(lambda v, _: f"{v:g} %")


def _load(name):
    return json.loads((config.RESULTS / f"{name}.json").read_text())


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / f"{name}.png", dpi=160)
    plt.close(fig)
    return f"charts/{name}.png"


def chart_cube(cube):
    sizes = cube["cuboid_rows"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    names = list(sizes)
    ax.barh(names, [sizes[n] for n in names], color=BLUE, height=0.55)
    ax.set_xscale("log")
    ax.axvline(cube["base_rows"], color=MUTED, linewidth=1, linestyle="--")
    ax.text(cube["base_rows"] / 1.15, 0, f"base table:\n{cube['base_rows']:,} rows", color=MUTED, fontsize=8,
            ha="right", va="center")
    for i, n in enumerate(names):
        ax.text(sizes[n] * 1.15, i, f"{sizes[n]:,}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("rows in the cuboid (log scale)")
    ax.set_title(f"The 8 cuboids hold {cube['cube_rows_total']:,} rows - more than the data itself")
    ax.set_xlim(0.5, 3e6)
    ax.grid(axis="y", visible=False)
    return _save(fig, "cube_sizes")


def chart_sampling(sampling):
    u = sampling["uniform"]
    pct = [r["fraction"] * 100 for r in u]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(pct, [r["avg_ci_half_width"] for r in u], marker="o", color=BLUE, label="promised: 95 % CI half-width")
    ax.plot(pct, [r["mean_abs_error"] for r in u], marker="o", color=ORANGE, label="measured: mean absolute error")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(pct, [f"{p:g} %\nCI right in {r['ci_coverage']:.1%} of runs" for p, r in zip(pct, u)])
    ax.minorticks_off()
    ax.set_xlabel("sample size (share of 568,173 reviews)")
    ax.set_ylabel("error in AVG(score), stars")
    ax.set_title("10x more sample = about 3x less error (1/sqrt n)")
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, "sampling_error")


def chart_group_by(sampling):
    rows = sampling["group_by_year"]["per_year"]
    years = [r["year"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [3, 2]})
    a.plot(years, [100 * (r["uniform_mean_rel_error"] or 0) for r in rows], marker="o", color=ORANGE,
           label="uniform 1 % sample")
    a.plot(years, [100 * r["stratified_mean_rel_error"] for r in rows], marker="o", color=BLUE,
           label="stratified, same budget")
    a.set_ylabel("mean relative error of the year's AVG, %")
    a.set_title("Error per year")
    a.legend(fontsize=8)
    b.bar(years, [100 * r["uniform_runs_missing"] / sampling["runs"] for r in rows], color=ORANGE, width=0.6)
    b.set_ylabel("% of runs where the year is MISSING")
    b.set_title("Uniform sample loses small years")
    b.set_ylim(0, 100)
    for ax in (a, b):
        ax.set_xticks(years[::2], [str(y)[2:] for y in years[::2]])
        ax.set_xlabel("year (19xx / 20xx)")
    return _save(fig, "group_by_year")


def chart_range(rng):
    titles = {"uniform_over_time": "Queries spread evenly over time",
              "follows_the_data": "Queries follow the data (busy periods)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for ax, (wl, title) in zip(axes, titles.items()):
        rows = rng["workloads"][wl]["histograms"]
        for method, color, label in (("equi_width", BLUE, "equal-width buckets"),
                                     ("equi_depth", ORANGE, "equal-count buckets")):
            r = [x for x in rows if x["method"] == method]
            ax.plot([100 * x["share_of_full_cube"] for x in r], [100 * x["median_rel_error"] for x in r],
                    marker="o", color=color, label=label)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_major_formatter(PERCENT); ax.yaxis.set_major_formatter(PERCENT)
        ax.set_title(title)
        ax.set_xlabel("storage, share of the full cube")
    axes[0].set_ylabel("median relative error")
    axes[0].legend(fontsize=8)
    return _save(fig, "range_tradeoff")


def _coverage_noise(runs):
    """95 % band of a coverage rate measured over `runs` repeats, if the true rate is 95 %."""
    return 1.96 * (0.95 * 0.05 / runs) ** 0.5


def _table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def run(_spark=None):
    CHARTS.mkdir(parents=True, exist_ok=True)
    ing, qual, cube, smp, sk, rng = (_load(n) for n in ("ingest", "quality", "cube", "sampling", "sketches", "range"))
    charts = [chart_cube(cube), chart_sampling(smp), chart_group_by(smp), chart_range(rng)]
    p, d, c = ing["pruning"], sk["distinct_users"], sk["count_min"]

    md = ["# Results", "", "Generated by `python run.py` (stage `report`) from the JSON files in this folder.", "",
          "## 1. The lake", "",
          _table(["layer", "what", "size"], [
              ["raw file", "finefoods.txt.gz", f"{ing['raw_file_bytes']:,} bytes"],
              ["bronze", f"{ing['bronze_counts']['reviews']:,} reviews, all 8 fields as text",
               f"{ing['bronze']['bytes']:,} bytes"],
              ["silver", f"{ing['silver_rows']:,} reviews ({ing['exact_copies_dropped']} exact copies dropped), "
                         f"6 typed columns, {ing['silver']['files']} year partitions", f"{ing['silver']['bytes']:,} bytes"]]),
          "", "Partition pruning, read from Iceberg's own scan counters:", "",
          _table(["query", "files read", "files skipped", "rows read"], [
              ["AVG(score), all years", p["avg_score_all_years"]["files_read"],
               p["avg_score_all_years"]["files_skipped"], f"{p['avg_score_all_years']['rows_read']:,}"],
              ["AVG(score), 2012 only", p["avg_score_2012_only"]["files_read"],
               p["avg_score_2012_only"]["files_skipped"], f"{p['avg_score_2012_only']['rows_read']:,}"]]),
          "", "## 2. Data quality", "",
          _table(["check", "rule", "rows breaking it", "result"],
                 [[q["check"], q["rule"], f"{q['bad_rows']:,}", q["status"]] for q in qual["checks"]]),
          "", f"The FIX ran as an Iceberg UPDATE: {qual['fix']['data_files_rewritten']} of "
              f"{qual['fix']['data_files_total']} data files rewritten. Bad rows now: {qual['fix']['bad_rows_now']}; "
              f"reading the table at the snapshot before the fix (time travel) still shows "
              f"{qual['fix']['bad_rows_when_read_at_old_snapshot']}.",
          "", "## 3. The exact cube", "", f"![cube sizes]({charts[0]})", "",
          _table(["question", "from", "files read", "bytes read", "rows read", "same answer"],
                 [[name, src, m["files_read"], f"{m['bytes_read']:,}", f"{m['rows_read']:,}", q["same_answer"]]
                  for name, q in cube["questions"].items()
                  for src, m in (("base table", q["from_base_table"]), ("cube", q["from_cube"]))]),
          "", "## 4. Sampling", "", f"![sampling]({charts[1]})", "",
          _table(["sample", "rows", "mean abs error", "95 % CI half-width", "CI contained the truth"],
                 [[f"{r['fraction']:.1%}", f"{r['avg_sample_rows']:,}", r["mean_abs_error"],
                   r["avg_ci_half_width"], f"{r['ci_coverage']:.1%}"] for r in smp["uniform"]]),
          "", f"True AVG(score) = {smp['true_avg_score']}. Each size was sampled {smp['runs']:,} times. A coverage "
              f"measured over {smp['runs']:,} runs is itself uncertain by about +-{_coverage_noise(smp['runs']):.1%}, "
              "so anything in that band around 95 % means the interval keeps its promise.",
          "", f"![group by year]({charts[2]})", "",
          f"GROUP BY year with a {smp['group_by_year']['budget_rows']:,}-row budget: the uniform sample misses "
          f"{smp['group_by_year']['uniform_avg_years_missing']} of 14 years on average; the stratified one misses none.",
          "", "## 5. Sketches", "",
          _table(["question", "exact", "sketch", "error", "sketch size"], [
              ["distinct users (our HyperLogLog)", f"{d['exact']:,}", f"{d['our_hll']:,}", f"{d['our_hll_error']:+.2%}",
               f"{d['hll_bytes']:,} bytes"],
              ["distinct users (Spark approx_count_distinct)", f"{d['exact']:,}",
               f"{d['spark_approx_count_distinct']:,}", f"{d['spark_error']:+.2%}", "-"],
              ["distinct users 2011+2012 (two merged yearly sketches)", f"{sk['merge_by_year']['exact']:,}",
               f"{sk['merge_by_year']['merged_hll']:,}", f"{sk['merge_by_year']['error']:+.2%}", "2 x 2,048 bytes"]]),
          "", f"Count-Min ({c['depth']} x {c['width']}, {c['bytes']:,} bytes) over {c['products']:,} products: never "
              f"under-counts ({c['never_under']}); mean over-count {c['mean_over_count']}, max {c['max_over_count']}, "
              f"guaranteed bound {c['bound']:,} with probability {c['bound_probability']:.1%} - "
              f"{c['share_within_bound']:.1%} of products were inside it. For the "
              f"{c['single_review_products']['count']:,} products with ONE review it answers "
              f"{c['single_review_products']['mean_estimate']} on average: Count-Min is for frequent items only.",
          "", "## 6. Range queries over the (day x score) cube", "", f"![range trade-off]({charts[3]})", "",
          f"{rng['days']:,} days x 5 scores = {rng['cells']:,} cells. Average cells read per query: "
          + ", ".join(f"{k} {v:,}" for k, v in rng["work_per_query"]["avg_cells_read"].items()) + ".", ""]
    for wl, v in rng["workloads"].items():
        md += [f"Workload `{wl}` ({v['queries_scored']} of {rng['queries_per_workload']} queries match "
               f">= {rng['min_true_count_scored']} reviews and are scored):", "",
               _table(["buckets", "method", "storage", "median error", "90th pct error", "within 10 %"],
                      [[h["buckets"], h["method"], f"{h['share_of_full_cube']:.1%}", f"{h['median_rel_error']:.2%}",
                        f"{h['p90_rel_error']:.1%}", f"{h['share_within_10pct']:.1%}"] for h in v["histograms"]]), ""]
    (config.RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    return {"charts": charts, "results_md": "results/RESULTS.md"}
