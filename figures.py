from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

import config
from utils import set_plot_style

BOY_COLOR = "#425c88"
GIRL_COLOR = "#a74c62"
IDEATION_COLORS = {
    "none": "#d0d1e6",
    "sometimes": "#9e9ac8",
    "often": "#756bb1",
}


def _with_plot_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gender_label"] = out["gender"].map({"male": "Boy", "female": "Girl"})
    out["suicide_any"] = out["suicidal_ideation_past_12m"].map({"none": 0, "sometimes": 1, "often": 1}).astype(int)
    out["parental_violence_high"] = (out["parental_abuse_verbal_or_physical"] >= 3).astype(int)
    out["peer_violence_high"] = (out["peer_violence_exposure"] >= 3).astype(int)
    out["online_violence_high"] = (out["online_violence_exposure"] >= 3).astype(int)
    return out


def _gender_legend(fig) -> None:
    boy_patch = Rectangle((0, 0), 1, 1, facecolor=BOY_COLOR, edgecolor="black", linewidth=1)
    girl_patch = Rectangle((0, 0), 1, 1, facecolor=GIRL_COLOR, edgecolor="black", linewidth=1, hatch="..")
    fig.legend(
        [boy_patch, girl_patch],
        ["Boy", "Girl"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=True,
        title="Gender",
    )


def make_figure_1(df: pd.DataFrame) -> None:
    ideation_order = ["none", "sometimes", "often"]
    ideation_labels = {"none": "None", "sometimes": "Sometimes", "often": "Often"}
    genders = ["Girl", "Boy"]

    counts = (
        df.groupby(["gender_label", "suicidal_ideation_past_12m"])
        .size()
        .reset_index(name="n")
    )
    counts["total"] = counts.groupby("gender_label")["n"].transform("sum")
    counts["prop"] = counts["n"] / counts["total"]
    pivot = (
        counts.pivot(index="gender_label", columns="suicidal_ideation_past_12m", values="prop")
        .reindex(index=genders, columns=ideation_order)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(6, 3), dpi=600)
    left = np.zeros(len(genders))
    y_pos = np.arange(len(genders))

    for ideation in ideation_order:
        values = pivot[ideation].values
        bars = ax.barh(
            y_pos,
            values,
            left=left,
            label=ideation_labels[ideation],
            color=IDEATION_COLORS[ideation],
        )
        for bar, value in zip(bars, values):
            if value >= 0.01:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        left += values

    ax.set_yticks(y_pos)
    ax.set_yticklabels(genders)
    ax.set_xlabel("Proportion")
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xticklabels([f"{value * 100:.0f}%" for value in np.linspace(0, 1, 6)])
    ax.xaxis.grid(True, linestyle=":", linewidth=0.8)
    ax.yaxis.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Suicidal ideation", loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "figure_1_suicidal_ideation_by_gender.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _binary_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = (
        df.dropna(subset=[column, "gender_label"])
        .groupby([column, "gender_label"])["suicide_any"]
        .mean()
        .reset_index()
    )
    grouped[column] = grouped[column].map({0: "Low", 1: "High"})
    return grouped


def _plot_binary_grouped_bar(ax, data: pd.DataFrame, x_column: str, title: str, max_prop: float) -> None:
    x_order = ["Low", "High"]
    x = np.arange(len(x_order))
    width = 0.35
    boy = data[data["gender_label"] == "Boy"].set_index(x_column).reindex(x_order)["suicide_any"].fillna(0)
    girl = data[data["gender_label"] == "Girl"].set_index(x_column).reindex(x_order)["suicide_any"].fillna(0)

    boy_bars = ax.bar(x - width / 2, boy.values, width=width, color=BOY_COLOR, edgecolor="black", linewidth=1)
    girl_bars = ax.bar(
        x + width / 2,
        girl.values,
        width=width,
        color=GIRL_COLOR,
        edgecolor="black",
        linewidth=1,
        hatch="..",
    )

    for bars in [boy_bars, girl_bars]:
        for rect in bars:
            height = rect.get_height()
            if height >= 0.03:
                ax.text(rect.get_x() + rect.get_width() / 2, height, f"{height * 100:.0f}%", ha="center", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(x_order)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Exposure level")
    ax.set_ylim(0, max_prop * 1.15 if max_prop > 0 else 1)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def make_figure_2(df: pd.DataFrame) -> None:
    groups = {
        "parental_violence_high": "A. Parental verbal/physical abuse",
        "peer_violence_high": "B. Peer violence",
        "online_violence_high": "C. Online violence",
    }
    grouped = {column: _binary_group(df, column) for column in groups}
    max_prop = max((table["suicide_any"].max() for table in grouped.values()), default=1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=600)
    for ax, (column, title) in zip(axes, groups.items()):
        _plot_binary_grouped_bar(ax, grouped[column], column, title, max_prop)

    axes[0].set_ylabel("Proportion with suicidal ideation")
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))
    _gender_legend(fig)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(config.FIGURES_DIR / "figure_2_violence_exposure.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _prop_by_gender(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.dropna(subset=[column, "gender_label"])
        .groupby([column, "gender_label"])["suicide_any"]
        .mean()
        .reset_index()
    )


def _plot_grouped_bar(ax, data: pd.DataFrame, x_column: str, x_order: list[str], title: str, xlabel: str, max_prop: float):
    x = np.arange(len(x_order))
    width = 0.35
    boy = data[data["gender_label"] == "Boy"].set_index(x_column).reindex(x_order)["suicide_any"].fillna(0)
    girl = data[data["gender_label"] == "Girl"].set_index(x_column).reindex(x_order)["suicide_any"].fillna(0)

    boy_bars = ax.bar(x - width / 2, boy.values, width=width, color=BOY_COLOR, edgecolor="black", linewidth=1)
    girl_bars = ax.bar(
        x + width / 2,
        girl.values,
        width=width,
        color=GIRL_COLOR,
        edgecolor="black",
        linewidth=1,
        hatch="..",
    )

    for bars in [boy_bars, girl_bars]:
        for rect in bars:
            height = rect.get_height()
            if height >= 0.03:
                ax.text(rect.get_x() + rect.get_width() / 2, height, f"{height * 100:.0f}%", ha="center", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(x_order)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, max_prop * 1.15 if max_prop > 0 else 1)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def make_figure_3(df: pd.DataFrame) -> None:
    plot_df = df.copy()
    exercise_labels = {1.0: "Never", 2.0: "1-2/month", 3.0: "1-2/week", 4.0: "3+/week"}
    exercise_order = ["Never", "1-2/month", "1-2/week", "3+/week"]
    leisure_labels = {
        "very_dissatisfied": "Not\nsatisfied\nat all",
        "somewhat_dissatisfied": "Not\nsatisfied",
        "somewhat_satisfied": "Satisfied",
        "very_satisfied": "Very\nsatisfied",
    }
    leisure_order = ["Not\nsatisfied\nat all", "Not\nsatisfied", "Satisfied", "Very\nsatisfied"]
    ideation_order = ["none", "sometimes", "often"]
    ideation_labels = {"none": "None", "sometimes": "Sometimes", "often": "Often"}

    plot_df["exercise_label"] = pd.to_numeric(plot_df["weekly_exercise_minutes_outside_pe"], errors="coerce").map(
        exercise_labels
    )
    plot_df["free_time_label"] = plot_df["leisure_satisfaction_past_12m"].map(leisure_labels)

    exercise_group = _prop_by_gender(plot_df, "exercise_label")
    leisure_group = _prop_by_gender(plot_df, "free_time_label")
    max_prop = max(exercise_group["suicide_any"].max(), leisure_group["suicide_any"].max())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=600)

    positions = []
    box_data = []
    colors = []
    hatches = []
    base_positions = np.arange(len(ideation_order))
    for i, ideation in enumerate(ideation_order):
        for j, (gender, color, hatch) in enumerate([("Boy", BOY_COLOR, ""), ("Girl", GIRL_COLOR, "..")]):
            subset = plot_df[
                (plot_df["suicidal_ideation_past_12m"] == ideation)
                & (plot_df["gender_label"] == gender)
            ]["avg_sleep_hours"].dropna()
            if subset.empty:
                continue
            positions.append(base_positions[i] + (j - 0.5) * 0.18)
            box_data.append(subset.values)
            colors.append(color)
            hatches.append(hatch)

    if box_data:
        bp = axes[0].boxplot(box_data, positions=positions, widths=0.3, patch_artist=True, showfliers=False)
        for patch, color, hatch in zip(bp["boxes"], colors, hatches):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
            patch.set_hatch(hatch)
            patch.set_edgecolor("#444444")
        for median in bp["medians"]:
            median.set_color("#222222")

    axes[0].set_xticks(base_positions)
    axes[0].set_xticklabels([ideation_labels[value] for value in ideation_order])
    axes[0].set_xlabel("Suicidal ideation")
    axes[0].set_ylabel("Average sleep duration (hours)")
    axes[0].set_title("A. Average sleep duration", fontweight="bold")
    axes[0].yaxis.grid(True, linestyle=":", linewidth=0.7)
    axes[0].spines[["top", "right"]].set_visible(False)

    _plot_grouped_bar(
        axes[1],
        exercise_group,
        "exercise_label",
        exercise_order,
        "B. Physical activity outside school",
        "Frequency",
        max_prop,
    )
    axes[1].set_ylabel("Proportion with suicidal ideation")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))

    _plot_grouped_bar(
        axes[2],
        leisure_group,
        "free_time_label",
        leisure_order,
        "C. Free time satisfaction",
        "Free time satisfaction",
        max_prop,
    )
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))

    _gender_legend(fig)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(config.FIGURES_DIR / "figure_3_sleep_activity_leisure.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def make_figure_4(df: pd.DataFrame) -> None:
    likert_map = {"strongly_disagree": 1, "disagree": 2, "agree": 3, "strongly_agree": 4}
    items = [
        "self_lonely_without_reason",
        "self_anxious_without_reason",
        "self_sad_or_depressed_without_reason",
        "self_feels_worthy_person",
        "self_has_many_strengths",
        "self_little_to_be_proud_of_r",
    ]
    item_labels = {
        "self_lonely_without_reason": "Lonely without reason",
        "self_anxious_without_reason": "Anxious without reason",
        "self_sad_or_depressed_without_reason": "Sad/depressed without reason",
        "self_feels_worthy_person": "Feels worthy",
        "self_has_many_strengths": "Has many strengths",
        "self_little_to_be_proud_of_r": "Little to be proud of",
    }

    plot_df = df.copy()
    for item in items:
        plot_df[f"{item}_num"] = plot_df[item].map(likert_map)

    means = []
    for item in items:
        grouped = (
            plot_df.dropna(subset=[f"{item}_num", "gender_label"])
            .groupby("gender_label")[f"{item}_num"]
            .mean()
            .reset_index()
        )
        grouped["item"] = item
        means.append(grouped)
    mean_df = pd.concat(means, ignore_index=True)

    item_order = items[::-1]
    y_pos = np.arange(len(item_order))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=600)

    for i, item in enumerate(item_order):
        sub = mean_df[mean_df["item"] == item]
        boy_mean = float(sub.loc[sub["gender_label"] == "Boy", f"{item}_num"].iloc[0])
        girl_mean = float(sub.loc[sub["gender_label"] == "Girl", f"{item}_num"].iloc[0])
        ax.plot([min(boy_mean, girl_mean), max(boy_mean, girl_mean)], [y_pos[i], y_pos[i]], color="#bdbdbd", linewidth=2)
        ax.scatter(boy_mean, y_pos[i], color=BOY_COLOR, marker="o", s=70, edgecolors="black", linewidths=0.8)
        ax.scatter(girl_mean, y_pos[i], color=GIRL_COLOR, marker="^", s=70, edgecolors="black", linewidths=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([item_labels[item] for item in item_order])
    ax.set_xlim(1, 4)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["Strongly\ndisagree", "Disagree", "Agree", "Strongly\nagree"])
    ax.set_xlabel("Mean response (1 = strongly disagree, 4 = strongly agree)")
    ax.xaxis.grid(True, linestyle=":", linewidth=0.8)
    ax.yaxis.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BOY_COLOR, markeredgecolor="black", label="Boy"),
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=GIRL_COLOR, markeredgecolor="black", label="Girl"),
        ],
        loc="lower right",
        frameon=True,
        title="Gender",
    )
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "figure_4_gender_item_means.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def make_all_figures(english_df: pd.DataFrame) -> None:
    set_plot_style()
    df = _with_plot_columns(english_df)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    make_figure_1(df)
    make_figure_2(df)
    make_figure_3(df)
    make_figure_4(df)
