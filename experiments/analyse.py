"""Turns the run summaries in data/logs/ into result tables and charts.

    python experiments/analyse.py

Writes experiments/results.md and three charts next to it.
"""
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "data", "logs")
OUT = os.path.join(ROOT, "experiments")
SCENARIOS = ("light", "normal", "heavy")
STRATEGIES = ("S0", "S1", "S2", "S3")
NAMES = {"S0": "S0 no checkpoints", "S1": "S1 checkpoint every 20 s", "S2": "S2 battery rule", "S3": "S3 predictor"}
COLOURS = {"S0": "#9aa1ac", "S1": "#1e7bef", "S2": "#e8a33d", "S3": "#137333"}


def load(pattern):
    summaries = []
    for path in sorted(glob.glob(os.path.join(LOGS, pattern, "summary.json"))):
        with open(path) as f:
            summaries.append(json.load(f))
    return summaries


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main_table(runs):
    rows = ["| Scenario | Strategy | Runs | Finished | Time (s) | Lost images | Outages | Checkpoints | Migrations "
            "(unneeded) | Missing / duplicates | Accuracy |", "|" + "---|" * 11]
    stats = {}
    for scenario in SCENARIOS:
        for strategy in STRATEGIES:
            group = [r for r in runs if r["scenario"] == scenario and r["strategy"] == strategy]
            if not group:
                continue
            time_m, time_sd = mean_sd([r["elapsed_s"] for r in group if r["finished"]])
            lost_m, lost_sd = mean_sd([r["lost_images"] for r in group])
            stats[scenario, strategy] = (time_m, time_sd, lost_m, lost_sd)
            finished = sum(r["finished"] for r in group)
            broken = sum(r["check"]["missing"] + r["check"]["duplicates"] for r in group if r["finished"])
            accuracy = {r["accuracy"] for r in group if r["accuracy"] is not None}
            rows.append(
                f"| {scenario} | {NAMES[strategy]} | {len(group)} | {finished} | "
                f"{'-' if time_m is None else f'{time_m:.0f} ± {time_sd:.0f}'} | {lost_m:.0f} ± {lost_sd:.0f} | "
                f"{statistics.mean(r['offline_events'] for r in group):.1f} | "
                f"{statistics.mean(r['checkpoints'] for r in group):.1f} | "
                f"{statistics.mean(r['migrations'] for r in group):.1f} "
                f"({statistics.mean(r['unnecessary_migrations'] for r in group):.1f}) | {broken} | "
                f"{', '.join(f'{a:.4f}' for a in sorted(accuracy))} |")
    return rows, stats


def bar_chart(stats, index, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.2
    for i, strategy in enumerate(STRATEGIES):
        xs, heights, errors = [], [], []
        for j, scenario in enumerate(SCENARIOS):
            if (scenario, strategy) in stats and stats[scenario, strategy][index] is not None:
                xs.append(j + (i - 1.5) * width)
                heights.append(stats[scenario, strategy][index])
                errors.append(stats[scenario, strategy][index + 1])
        ax.bar(xs, heights, width, yerr=errors, capsize=3, label=NAMES[strategy], color=COLOURS[strategy])
    ax.set_xticks(range(len(SCENARIOS)), [f"{s} cuts" for s in SCENARIOS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=150)
    plt.close(fig)


def speedup(runs):
    times = {len(r["tasks_per_worker"]): r["elapsed_s"] for r in runs if r["finished"]}
    if 1 not in times:
        return []
    rows = ["| Workers | Time (s) | Speedup | Efficiency |", "|---|---|---|---|"]
    for n in sorted(times):
        rows.append(f"| {n} | {times[n]:.0f} | {times[1] / times[n]:.2f} | {times[1] / times[n] / n:.0%} |")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(sorted(times), sorted(times), "--", color="#9aa1ac", label="ideal")
    ax.plot(sorted(times), [times[1] / times[n] for n in sorted(times)], "o-", color="#1e7bef", label="measured")
    ax.set_xticks(sorted(times))
    ax.set_xlabel("Worker containers")
    ax.set_ylabel("Speedup over one worker")
    ax.set_title("Speedup without power cuts")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speedup.png"), dpi=150)
    plt.close(fig)
    return rows


def main():
    global SCENARIOS
    runs = load("main-*")
    SCENARIOS = tuple(s for s in SCENARIOS if any(r["scenario"] == s for r in runs))
    rows, stats = main_table(runs)
    bar_chart(stats, 0, "Seconds to finish (mean ± sd)", "Job completion time", "completion_time.png")
    bar_chart(stats, 2, "Images classified again (mean ± sd)", "Work lost to power cuts", "lost_work.png")
    lines = ["# Experiment results", "", "Generated by `experiments/analyse.py` from `data/logs/`.", "",
             "## Strategies under power cuts", "", *rows, "",
             "![Completion time](completion_time.png)", "", "![Lost work](lost_work.png)", ""]
    speed = speedup(load("speedup-*"))
    if speed:
        lines += ["## Speedup", "", *speed, "", "![Speedup](speedup.png)", ""]
    predictor = os.path.join(ROOT, "ml", "predictor", "results.json")
    if os.path.exists(predictor):
        with open(predictor) as f:
            report = json.load(f)
        lines += ["## Failure predictor (test runs)", "", "| Model | Threshold | Precision | Recall | F1 | Average precision |",
                  "|---|---|---|---|---|---|"]
        for name, result in report["models"].items():
            t = result["test"]
            lines.append(f"| {name.replace('_', ' ')} | {result['threshold']} | {t['precision']} | {t['recall']} | "
                         f"{t['f1']} | {t['average_precision']} |")
        b = report["battery_rule_test"]
        lines += [f"| battery rule (S2) | - | {b['precision']} | {b['recall']} | {b['f1']} | - |", "",
                  f"Chosen on the validation runs: **{report['chosen'].replace('_', ' ')}**.", ""]
    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
