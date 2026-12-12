import argparse
import csv
import time
from pathlib import Path
import numpy as np
from functions import FUNCTIONS
from optimizer import optimize, optimize_abc, optimize_nm

METHODS = {
    "hybrid": optimize,
    "abc": optimize_abc,
    "nm": optimize_nm
}

EPS = 1e-4

def run_once(method, func_name, max_nfe, seed):
    data = FUNCTIONS[func_name]
    f = data["f"]
    bounds = data["bounds"]
    f_star = data["f_star"]
    actual_nfe = 0

    def counted_function(x):
        nonlocal actual_nfe
        if actual_nfe >= max_nfe:
            raise RuntimeError("Превышен бюджет NFE")
        actual_nfe += 1

        return f(x)
    start = time.perf_counter()
    result = METHODS[method](
        counted_function,
        bounds,
        max_nfe=max_nfe,
        seed=seed
    )
    elapsed = time.perf_counter() - start
    x = np.asarray(result["x"], dtype=float)
    limits = np.asarray(bounds, dtype=float)
    if x.shape != (2,) or not np.all(np.isfinite(x)):
        raise RuntimeError("Некорректная точка решения")
    if np.any(x < limits[:, 0]) or np.any(x > limits[:, 1]):
        raise RuntimeError("Решение за пределами области")
    if actual_nfe != result["nfe"]:
        raise RuntimeError("Несовпадение счётчиков NFE")
    if len(result["history"]) != actual_nfe:
        raise RuntimeError("Некорректная история сходимости")
    value = float(f(x))
    if not np.isclose(
        value, result["f"], rtol=1e-10, atol=1e-10
    ):
        raise RuntimeError("Некорректное значение функции")
    error = abs(value - f_star)

    return {
        "seed": seed,
        "x1": float(x[0]),
        "x2": float(x[1]),
        "f": value,
        "error": error,
        "nfe": actual_nfe,
        "time_s": elapsed,
        "success": error <= EPS
    }

def print_result(result):
    status = "успех" if result["success"] else "неуспех"
    print(
        f"seed={result['seed']:2d} | "
        f"x=({result['x1']:.10f}, "
        f"{result['x2']:.10f}) | "
        f"f={result['f']:.12g} | "
        f"error={result['error']:.4e} | "
        f"NFE={result['nfe']} | "
        f"time={result['time_s']:.4f} s | "
        f"{status}"
    )

def summarize(results):
    values = np.array([r["f"] for r in results])
    errors = np.array([r["error"] for r in results])
    times = np.array([r["time_s"] for r in results])
    nfe = np.array([r["nfe"] for r in results])

    return {
        "best_f": float(np.min(values)),
        "median_f": float(np.median(values)),
        "worst_f": float(np.max(values)),
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(errors)),
        "success_rate": 100 * np.mean([
            r["success"] for r in results
        ]),
        "mean_time": float(np.mean(times)),
        "mean_nfe": float(np.mean(nfe))
    }

def print_summary(summary):
    print("\nОБОБЩЁННЫЕ РЕЗУЛЬТАТЫ")
    print(f"Лучшее f: {summary['best_f']:.12g}")
    print(f"Медиана f: {summary['median_f']:.12g}")
    print(f"Худшее f: {summary['worst_f']:.12g}")
    print(f"Средняя ошибка: {summary['mean_error']:.6e}")
    print(f"Медианная ошибка: {summary['median_error']:.6e}")
    print(f"Доля успехов: {summary['success_rate']:.2f}%")
    print(f"Среднее время: {summary['mean_time']:.6f} сек.")
    print(f"Среднее NFE: {summary['mean_nfe']:.2f}")

def save_csv(results, filename):
    filename = Path(filename)
    filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with filename.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--func",
        choices=list(FUNCTIONS),
        default="goldstein_price"
    )

    parser.add_argument(
        "--method",
        choices=["hybrid", "abc", "nm", "all"],
        default="hybrid"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max-nfe",
        type=int,
        default=10000
    )
    args = parser.parse_args()
    if args.runs < 1 or args.max_nfe < 1 or args.seed < 0:
        parser.error("Некорректные параметры запуска")
    methods = (
        list(METHODS)
        if args.method == "all"
        else [args.method]
    )
    summaries = []
    for method in methods:
        print("\n" + "=" * 70)
        print("Функция:", args.func)
        print("Метод:", method.upper())
        print("Бюджет:", args.max_nfe)
        print("Количество запусков:", args.runs)
        print("=" * 70)
        if args.runs > 1:
            run_once(
                method,
                args.func,
                args.max_nfe,
                args.seed
            )
        results = []
        for seed in range(args.seed, args.seed + args.runs):
            result = run_once(
                method,
                args.func,
                args.max_nfe,
                seed
            )
            results.append(result)
            print_result(result)
        summary = summarize(results)
        print_summary(summary)
        summaries.append({
            "method": method,
            **summary
        })
        if args.runs > 1:
            filename = (
                f"results/{args.func}_{method}.csv"
            )
            save_csv(results, filename)
            print("Результаты сохранены:", filename)
    if args.runs > 1:
        filename = f"results/{args.func}_summary.csv"
        save_csv(summaries, filename)
        print("\nСводная таблица:", filename)
    if len(summaries) > 1:
        print("\nСРАВНЕНИЕ МЕТОДОВ")
        print(
            f"{'Метод':<10} "
            f"{'Успех, %':>10} "
            f"{'Мед. ошибка':>15} "
            f"{'Время, с':>12} "
            f"{'NFE':>10}"
        )
        for s in summaries:
            print(
                f"{s['method']:<10} "
                f"{s['success_rate']:>10.2f} "
                f"{s['median_error']:>15.6e} "
                f"{s['mean_time']:>12.6f} "
                f"{s['mean_nfe']:>10.2f}"
            )

if __name__ == "__main__":
    main()
