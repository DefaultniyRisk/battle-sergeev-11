import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from functions import FUNCTIONS
from run import METHODS, run_once, EPS

LABELS = {
    "hybrid": "ABC + NM",
    "abc": "ABC",
    "nm": "Нелдер–Мид"
}
COLORS = {
    "hybrid": "seagreen",
    "abc": "royalblue",
    "nm": "darkorange"
}
ROOT = Path(__file__).resolve().parent
IMG = ROOT / "img"
FLOOR = 1e-16

def save_figure(fig, filename):
    IMG.mkdir(exist_ok=True)
    path = IMG / filename
    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("График сохранён:", path.name)

def build_grid(data, resolution=250):
    bounds = data["bounds"]
    f = data["f"]
    f_star = data["f_star"]
    x = np.linspace(*bounds[0], resolution)
    y = np.linspace(*bounds[1], resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.array([
        f(np.array([a, b]))
        for a, b in zip(X.ravel(), Y.ravel())
    ]).reshape(X.shape)
    Z = np.log10(
        1 + np.maximum(Z - f_star, 0)
    )
    return X, Y, Z

def draw_contour(ax, grid):
    X, Y, Z = grid
    surface = ax.contourf(
        X, Y, Z,
        levels=35,
        cmap="viridis"
    )
    ax.contour(
        X, Y, Z,
        levels=15,
        colors="black",
        linewidths=0.3,
        alpha=0.25
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal", adjustable="box")

    return surface

def plot_convergence(results, f_star, seed):
    fig, ax = plt.subplots(figsize=(12, 6))
    for method, result in results.items():
        history = np.asarray(result["history"])

        errors = np.maximum(
            np.abs(history - f_star),
            FLOOR
        )
        ax.semilogy(
            np.arange(1, len(errors) + 1),
            errors,
            label=LABELS[method],
            color=COLORS[method],
            linewidth=1.7
        )
    first = {"ABC": True, "NM": True}
    for switch in results["hybrid"]["switches"]:
        nfe = switch["nfe"]
        method = switch["method"]
        if nfe == 0:
            continue
        color = (
            "darkorange" if method == "NM"
            else "royalblue"
        )
        ax.axvline(
            nfe,
            color=color,
            linestyle=":",
            alpha=0.35,
            linewidth=0.9,
            label=(
                f"Переход к {method}"
                if first[method] else None
            )
        )
        first[method] = False
    ax.axhline(
        EPS,
        color="red",
        linestyle="--",
        label="Порог успешности"
    )
    ax.set_title(f"Сходимость алгоритмов, seed={seed}")
    ax.set_xlabel("Количество вычислений функции (NFE)")
    ax.set_ylabel("Абсолютная ошибка")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    save_figure(fig, "convergence.png")

def load_errors(method, func_name, runs, seed, max_nfe):
    path = ROOT / "results" / f"{func_name}_{method}.csv"
    if path.exists():
        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:
            rows = list(csv.DictReader(file))
        if (
            len(rows) == runs
            and [int(r["seed"]) for r in rows]
            == list(range(seed, seed + runs))
            and all(
                int(r["nfe"]) == max_nfe
                for r in rows
            )
        ):
            print("Используем сохранённые результаты:", path.name)

            return np.array([
                float(r["error"]) for r in rows
            ])
    print("Выполняем серию экспериментов:", method)
    run_once(method, func_name, max_nfe, seed)
    return np.array([
        run_once(method, func_name, max_nfe, s)["error"]
        for s in range(seed, seed + runs)
    ])

def plot_boxplot(func_name, runs, seed, max_nfe):
    methods = ["abc", "nm", "hybrid"]
    errors = [
        np.maximum(
            load_errors(
                method,
                func_name,
                runs,
                seed,
                max_nfe
            ),
            FLOOR
        )
        for method in methods
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    boxes = ax.boxplot(
        errors,
        tick_labels=[LABELS[m] for m in methods],
        patch_artist=True,
        showmeans=True
    )
    for patch, method in zip(boxes["boxes"], methods):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.5)
    ax.set_yscale("log")
    ax.axhline(
        EPS,
        color="red",
        linestyle="--",
        label="Порог успешности"
    )
    ax.set_title(f"Сравнение ошибок: {runs} запусков")
    ax.set_ylabel("Абсолютная ошибка")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend()
    save_figure(fig, "boxplot.png")

def plot_trajectories(results, grid, seed):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5),
        constrained_layout=True
    )
    for ax, (method, result) in zip(
        axes, results.items()
    ):
        surface = draw_contour(ax, grid)
        points = np.array([
            item["x"]
            for item in result["trajectory"]
        ])
        ax.plot(
            points[:, 0],
            points[:, 1],
            color="white",
            linewidth=1.2,
            marker=".",
            markersize=4,
            label="Траектория"
        )
        ax.scatter(
            *points[0],
            color="cyan",
            edgecolors="black",
            s=65,
            label="Начало"
        )
        ax.scatter(
            *result["x"],
            color="red",
            marker="*",
            edgecolors="white",
            s=180,
            zorder=5,
            label="Лучшее решение"
        )
        ax.set_title(
            f"{LABELS[method]}\nf = {result['f']:.10g}"
        )
        ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(
        surface,
        ax=axes,
        shrink=0.8,
        label="log10(1 + max(f - f*, 0))"
    )
    fig.suptitle(f"Траектории поиска, seed={seed}")
    save_figure(fig, "trajectories.png")

def plot_snapshots(method, result, grid, seed):
    snapshots = result["snapshots"]
    if not snapshots:
        return
    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10),
        constrained_layout=True
    )
    axes = axes.ravel()
    for ax, snapshot in zip(axes, snapshots):
        surface = draw_contour(ax, grid)
        population = snapshot["population"]
        current_method = snapshot["method"]
        ax.scatter(
            population[:, 0],
            population[:, 1],
            color="white",
            edgecolors="black",
            s=35,
            zorder=4
        )
        if current_method == "NM" and len(population) == 3:
            triangle = np.vstack([
                population,
                population[0]
            ])
            ax.plot(
                triangle[:, 0],
                triangle[:, 1],
                color="orange",
                linewidth=2
            )
        past = [
            item for item in result["trajectory"]
            if item["nfe"] <= snapshot["nfe"]
        ]
        if past:
            ax.scatter(
                *past[-1]["x"],
                color="red",
                edgecolors="white",
                marker="*",
                s=160,
                zorder=5
            )
        ax.set_title(
            f"{current_method}, "
            f"NFE = {snapshot['nfe']}"
        )
    for ax in axes[len(snapshots):]:
        ax.set_visible(False)

    fig.colorbar(
        surface,
        ax=axes,
        shrink=0.75,
        label="log10(1 + max(f - f*, 0))"
    )

    fig.suptitle(
        f"{LABELS[method]}: этапы поиска, seed={seed}"
    )

    save_figure(
        fig,
        f"snapshots_{method}.png"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--func",
        choices=list(FUNCTIONS),
        default="goldstein_price"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--max-nfe",
        type=int,
        default=10000
    )

    args = parser.parse_args()
    if args.runs < 1 or args.max_nfe < 1 or args.seed < 0:
        parser.error("Некорректные параметры")
    data = FUNCTIONS[args.func]
    print("ПОСТРОЕНИЕ ГРАФИКОВ")
    print("Функция:", args.func)
    print("Seed:", args.seed)
    results = {}
    for method, optimizer in METHODS.items():
        print("Получаем траекторию:", method)
        results[method] = optimizer(
            data["f"],
            data["bounds"],
            max_nfe=args.max_nfe,
            seed=args.seed
        )
    print("Построение линий уровня")
    grid = build_grid(data)

    plot_convergence(
        results,
        data["f_star"],
        args.seed
    )

    plot_boxplot(
        args.func,
        args.runs,
        args.seed,
        args.max_nfe
    )

    plot_trajectories(
        results,
        grid,
        args.seed
    )
    for method, result in results.items():
        plot_snapshots(
            method,
            result,
            grid,
            args.seed
        )
    print("\nВсе графики построены")

if __name__ == "__main__":
    main()
