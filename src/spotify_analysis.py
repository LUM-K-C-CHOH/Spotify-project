"""
spotify_analysis.py

Animated + pretty version ✨

- Static plots (beautiful, presentation-ready)
- Animated bar chart for popularity by release month
- Animated scatter for rank vs popularity

Uses:
- Spotify dataset: universal_top_spotify_songs.csv
- Saves static plots to: ../report/graphs/
- Saves animations (GIF) to: ../report/animations/
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import animation
import numpy as np


# ============
# PATHS & THEME
# ============

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "universal_top_spotify_songs.csv"
GRAPHS_DIR = ROOT / "report" / "graphs"
ANIM_DIR = ROOT / "report" / "animations"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
ANIM_DIR.mkdir(parents=True, exist_ok=True)

# Theme: bright, clean, Spotify-inspired
SPOTIFY_GREEN = "#1DB954"
DARK_GREEN = "#15803d"
PURPLE = "#7C3AED"
BLUE = "#2563EB"
LIGHT_BG = "#FFFFFF"
GRID_COLOR = "#E5E7EB"
TEXT_COLOR = "#111827"

sns.set_theme(style="whitegrid")

plt.rcParams.update(
    {
        "figure.facecolor": LIGHT_BG,
        "axes.facecolor": LIGHT_BG,
        "axes.edgecolor": "#D1D5DB",
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    }
)


# =====================
# COLUMN NAME SHORTCUTS
# =====================

COL_TRACK_ID = "spotify_id"
COL_TRACK_NAME = "name"
COL_ARTIST_NAME = "artists"
COL_DAILY_RANK = "daily_rank"
COL_DAILY_MOVEMENT = "daily_movement"
COL_WEEKLY_MOVEMENT = "weekly_movement"
COL_COUNTRY = "country"
COL_SNAPSHOT_DATE = "snapshot_date"
COL_POPULARITY = "popularity"
COL_IS_EXPLICIT = "is_explicit"
COL_DURATION_MS = "duration_ms"
COL_ALBUM_NAME = "album_name"
COL_RELEASE_DATE = "album_release_date"

# Audio features
COL_DANCEABILITY = "danceability"
COL_ENERGY = "energy"
COL_KEY = "key"
COL_LOUDNESS = "loudness"
COL_MODE = "mode"
COL_SPEECHINESS = "speechiness"
COL_ACOUSTICNESS = "acousticness"
COL_INSTRUMENTALNESS = "instrumentalness"
COL_LIVENESS = "liveness"
COL_VALENCE = "valence"
COL_TEMPO = "tempo"
COL_TIME_SIGNATURE = "time_signature"


def load_data(path: Path) -> pd.DataFrame:
    """Load and clean the CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find CSV at: {path}")

    df = pd.read_csv(path)

    print("Columns in your CSV:")
    print(df.columns.tolist())
    print()

    required = [
        COL_TRACK_NAME,
        COL_ARTIST_NAME,
        COL_POPULARITY,
        COL_DURATION_MS,
        COL_RELEASE_DATE,
        COL_DAILY_RANK,
        COL_COUNTRY,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"The following expected columns are missing: {missing}\n"
            "Edit the COL_* names at the top of spotify_analysis.py if needed."
        )

    # Convert dates
    df[COL_RELEASE_DATE] = pd.to_datetime(df[COL_RELEASE_DATE], errors="coerce")
    df[COL_SNAPSHOT_DATE] = pd.to_datetime(df[COL_SNAPSHOT_DATE], errors="coerce")

    df["release_year"] = df[COL_RELEASE_DATE].dt.year
    df["release_month"] = df[COL_RELEASE_DATE].dt.month

    # Duration in minutes
    df[COL_DURATION_MS] = pd.to_numeric(df[COL_DURATION_MS], errors="coerce")
    df["duration_min"] = df[COL_DURATION_MS] / 60000.0

    # Numeric conversions
    for col in [
        COL_POPULARITY,
        COL_DAILY_RANK,
        COL_DAILY_MOVEMENT,
        COL_WEEKLY_MOVEMENT,
        COL_DANCEABILITY,
        COL_ENERGY,
        COL_LOUDNESS,
        COL_SPEECHINESS,
        COL_ACOUSTICNESS,
        COL_INSTRUMENTALNESS,
        COL_LIVENESS,
        COL_VALENCE,
        COL_TEMPO,
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Explicit flag
    if COL_IS_EXPLICIT in df.columns:
        df[COL_IS_EXPLICIT] = df[COL_IS_EXPLICIT].astype(bool)

    # Clean strings
    for col in [COL_TRACK_NAME, COL_ARTIST_NAME, COL_ALBUM_NAME, COL_COUNTRY]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df


# ==========
# STATIC PLOTS
# ==========

def popularity_distribution(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.histplot(
        df[COL_POPULARITY].dropna(),
        bins=20,
        kde=True,
        color=SPOTIFY_GREEN,
        edgecolor="none",
    )
    plt.title("Distribution of Track Popularity")
    plt.xlabel("Popularity (0–100)")
    plt.ylabel("Number of Observations")
    plt.tight_layout()
    out = GRAPHS_DIR / "popularity_distribution.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def duration_vs_popularity(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="duration_min",
        y=COL_POPULARITY,
        alpha=0.25,
        s=15,
        color=BLUE,
        edgecolor=None,
    )
    plt.title("Duration vs Popularity")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Popularity (0–100)")
    plt.tight_layout()
    out = GRAPHS_DIR / "duration_vs_popularity.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def audio_features_vs_popularity(df: pd.DataFrame):
    features = [
        COL_DANCEABILITY,
        COL_ENERGY,
        COL_SPEECHINESS,
        COL_ACOUSTICNESS,
        COL_INSTRUMENTALNESS,
        COL_LIVENESS,
        COL_VALENCE,
        COL_TEMPO,
    ]
    present = [f for f in features if f in df.columns]
    if not present:
        print("No audio feature columns found, skipping audio_features_vs_popularity.")
        return

    melted = df[[COL_POPULARITY] + present].dropna().melt(
        id_vars=[COL_POPULARITY],
        value_vars=present,
        var_name="feature",
        value_name="value",
    )

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=melted,
        x="value",
        y=COL_POPULARITY,
        hue="feature",
        palette="Spectral",
        alpha=0.3,
        s=10,
    )
    plt.title("Audio Features vs Popularity")
    plt.xlabel("Feature Value")
    plt.ylabel("Popularity (0–100)")
    plt.legend(title="", loc="lower right", fontsize=8)
    plt.tight_layout()
    out = GRAPHS_DIR / "audio_features_vs_popularity.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def audio_feature_correlation(df: pd.DataFrame):
    features = [
        COL_DANCEABILITY,
        COL_ENERGY,
        COL_LOUDNESS,
        COL_SPEECHINESS,
        COL_ACOUSTICNESS,
        COL_INSTRUMENTALNESS,
        COL_LIVENESS,
        COL_VALENCE,
        COL_TEMPO,
        COL_POPULARITY,
        "duration_min",
    ]
    present = [f for f in features if f in df.columns]
    corr = df[present].corr()

    plt.figure(figsize=(8, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Correlation of Audio Features & Popularity")
    plt.tight_layout()
    out = GRAPHS_DIR / "audio_feature_correlation.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def popularity_by_release_month(df: pd.DataFrame):
    if "release_month" not in df.columns:
        print("No release_month column, skipping popularity_by_release_month.")
        return

    month_stats = (
        df.dropna(subset=["release_month"])
        .groupby("release_month")[COL_POPULARITY]
        .mean()
        .reindex(range(1, 13))
    )

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x=month_names,
        y=month_stats.values,
        color=SPOTIFY_GREEN,
    )
    plt.title("Average Popularity by Release Month")
    plt.xlabel("Release Month")
    plt.ylabel("Average Popularity")
    plt.tight_layout()
    out = GRAPHS_DIR / "popularity_by_release_month.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def top_artists_by_popularity(df: pd.DataFrame, top_n: int = 15, min_tracks: int = 5):
    artist_group = df.groupby(COL_ARTIST_NAME)[COL_POPULARITY]
    artist_stats = artist_group.agg(["mean", "count"])
    artist_stats = artist_stats[artist_stats["count"] >= min_tracks]
    artist_stats = artist_stats.sort_values("mean", ascending=False).head(top_n)

    plt.figure(figsize=(8, 6))
    sns.barplot(
        x=artist_stats["mean"].values,
        y=artist_stats.index,
        color=PURPLE,
    )
    plt.title(f"Top {top_n} Artists by Average Popularity\n(min {min_tracks} tracks)")
    plt.xlabel("Average Popularity")
    plt.ylabel("Artist")
    plt.tight_layout()
    out = GRAPHS_DIR / "top_artists_by_popularity.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def popularity_by_country(df: pd.DataFrame, top_n: int = 15):
    if COL_COUNTRY not in df.columns:
        print("No country column, skipping popularity_by_country.")
        return

    country_stats = (
        df.groupby(COL_COUNTRY)[COL_POPULARITY]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(8, 6))
    sns.barplot(
        x=country_stats.values,
        y=country_stats.index,
        color=BLUE,
    )
    plt.title(f"Top {top_n} Countries by Average Track Popularity")
    plt.xlabel("Average Popularity")
    plt.ylabel("Country")
    plt.tight_layout()
    out = GRAPHS_DIR / "popularity_by_country.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def explicit_vs_clean_popularity(df: pd.DataFrame):
    if COL_IS_EXPLICIT not in df.columns:
        print("No is_explicit column, skipping explicit_vs_clean_popularity.")
        return

    exp_stats = (
        df.groupby(COL_IS_EXPLICIT)[COL_POPULARITY]
        .mean()
        .rename(index={True: "Explicit", False: "Clean"})
    )

    plt.figure(figsize=(6, 5))
    sns.barplot(
        x=exp_stats.index,
        y=exp_stats.values,
        palette=[SPOTIFY_GREEN, DARK_GREEN],
    )
    plt.title("Average Popularity: Explicit vs Clean Tracks")
    plt.xlabel("Track Type")
    plt.ylabel("Average Popularity")
    plt.tight_layout()
    out = GRAPHS_DIR / "explicit_vs_clean_popularity.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def rank_vs_popularity(df: pd.DataFrame):
    if COL_DAILY_RANK not in df.columns:
        print("No daily_rank column, skipping rank_vs_popularity.")
        return

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x=COL_DAILY_RANK,
        y=COL_POPULARITY,
        alpha=0.25,
        s=15,
        color=SPOTIFY_GREEN,
        edgecolor=None,
    )
    plt.title("Daily Chart Rank vs Popularity")
    plt.xlabel("Daily Rank (1 = Best)")
    plt.ylabel("Popularity (0–100)")
    plt.gca().invert_xaxis()
    plt.tight_layout()
    out = GRAPHS_DIR / "rank_vs_popularity.png"
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def movement_distributions(df: pd.DataFrame):
    if COL_DAILY_MOVEMENT in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(
            df[COL_DAILY_MOVEMENT].dropna(),
            bins=30,
            color=SPOTIFY_GREEN,
            edgecolor="none",
        )
        plt.title("Distribution of Daily Movement (Chart Positions)")
        plt.xlabel("Change in Rank (negative = moved up)")
        plt.ylabel("Number of Observations")
        plt.tight_layout()
        out = GRAPHS_DIR / "daily_movement_distribution.png"
        plt.savefig(out, dpi=300)
        plt.close()
        print(f"Saved: {out}")

    if COL_WEEKLY_MOVEMENT in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(
            df[COL_WEEKLY_MOVEMENT].dropna(),
            bins=30,
            color=PURPLE,
            edgecolor="none",
        )
        plt.title("Distribution of Weekly Movement (Chart Positions)")
        plt.xlabel("Change in Rank (negative = moved up)")
        plt.ylabel("Number of Observations")
        plt.tight_layout()
        out = GRAPHS_DIR / "weekly_movement_distribution.png"
        plt.savefig(out, dpi=300)
        plt.close()
        print(f"Saved: {out}")


# ==========
# ANIMATIONS
# ==========

def animate_popularity_by_month(df: pd.DataFrame):
    """Animated bar chart that reveals average popularity by month over time."""
    if "release_month" not in df.columns:
        print("No release_month column, skipping animate_popularity_by_month.")
        return

    month_stats = (
        df.dropna(subset=["release_month"])
        .groupby("release_month")[COL_POPULARITY]
        .mean()
        .reindex(range(1, 13))
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(month_names, [0] * 12, color=SPOTIFY_GREEN)
    ax.set_ylim(0, month_stats.max() * 1.1)
    ax.set_title("Average Popularity by Release Month (Animated)")
    ax.set_xlabel("Release Month")
    ax.set_ylabel("Average Popularity")

    def init():
        for bar in bars:
            bar.set_height(0)
        return bars

    def update(frame):
        for i, bar in enumerate(bars):
            if i <= frame:
                bar.set_height(month_stats.values[i])
        return bars

    anim = animation.FuncAnimation(
        fig, update, frames=12, init_func=init, blit=False, repeat=False
    )

    out = ANIM_DIR / "popularity_by_month.gif"
    anim.save(out, writer="pillow", fps=2)
    plt.close(fig)
    print(f"Saved animation: {out}")


def animate_rank_vs_popularity(df: pd.DataFrame, max_points: int = 1000):
    """Animated scatter that gradually reveals rank vs popularity points."""
    if COL_DAILY_RANK not in df.columns:
        print("No daily_rank column, skipping animate_rank_vs_popularity.")
        return

    # Sample for speed
    sample = df.dropna(subset=[COL_DAILY_RANK, COL_POPULARITY]).sample(
        min(max_points, len(df)), random_state=42
    ).sort_values(COL_DAILY_RANK)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(sample[COL_DAILY_RANK].max() + 1, sample[COL_DAILY_RANK].min() - 1)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Daily Rank (1 = Best)")
    ax.set_ylabel("Popularity (0–100)")
    ax.set_title("Daily Rank vs Popularity (Animated Reveal)")

    scat = ax.scatter([], [], s=15, color=SPOTIFY_GREEN, alpha=0.4)

    def init():

        scat.set_offsets(np.empty((0, 2)))
        return scat,

    def update(frame):
        subset = sample.iloc[: frame + 1]
        offsets = subset[[COL_DAILY_RANK, COL_POPULARITY]].values
        scat.set_offsets(offsets)
        return scat,

    anim = animation.FuncAnimation(
        fig, update, frames=len(sample), init_func=init,
        blit=True, interval=10, repeat=False
    )

    out = ANIM_DIR / "rank_vs_popularity.gif"
    anim.save(out, writer="pillow", fps=30)
    plt.close(fig)
    print(f"Saved animation: {out}")


def main():
    print(f"Loading data from: {DATA_PATH}")
    df = load_data(DATA_PATH)

    print(f"Total rows: {len(df)}")
    print(df[[COL_TRACK_NAME, COL_ARTIST_NAME, COL_COUNTRY, COL_POPULARITY]].head(), "\n")

    # Static plots
    popularity_distribution(df)
    duration_vs_popularity(df)
    audio_features_vs_popularity(df)
    audio_feature_correlation(df)
    popularity_by_release_month(df)
    top_artists_by_popularity(df)
    popularity_by_country(df)
    explicit_vs_clean_popularity(df)
    rank_vs_popularity(df)
    movement_distributions(df)

    # Animations
    animate_popularity_by_month(df)
    animate_rank_vs_popularity(df)

    print("\nDone!")
    print("Static graphs in:", GRAPHS_DIR)
    print("Animations in:", ANIM_DIR)


if __name__ == "__main__":
    main()