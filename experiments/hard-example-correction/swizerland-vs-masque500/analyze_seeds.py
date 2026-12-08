#!/usr/bin/env python3
"""Statistics workbook for fc_uniform_lr2e5 over independent base-head seeds.

Each run (= one Kaggle kernel tung-fc-seed<N>) trains its own base head with seed N and then runs
the correction phase 5 times (seeds 42..46).  The statistical unit is the run: the mean over its
repeats.  Seed 42 (earlier run, first 5 repeats) is listed as a reference and also reported in a
second block (n + 1).

    python analyze_seeds.py [--seeds 43 44 45 46 47] [--output outputs/son_tung_fc_uniform_seed_statistics.xlsx]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_benchmark_report as gbr  # noqa: E402  (styles and collect())

METHOD = "fc_uniform_lr2e5"
CONTROL = "uniform_finetune"
REFERENCE_SEED = 42
REFERENCE_GLOB = "outputs/e100_unfreeze-fc-enc2_v2/**/summary.json"
REPEATS_PER_RUN = 5

# (label, key, number format, direction)
METRICS = (
    ("Test Balanced Accuracy", "test_bacc", gbr.PCT, "up"),
    ("Test Accuracy", "test_accuracy", gbr.PCT, "up"),
    ("Known Recall (Swizerland)", "test_known_recall", gbr.PCT, "up"),
    ("Unknown Recall (Masque 500)", "test_unknown_recall", gbr.PCT, "up"),
    ("Precision (UNKNOWN positive)", "test_precision", gbr.PCT, "up"),
    ("F1 (UNKNOWN positive)", "test_f1", gbr.PCT, "up"),
    ("FP: KNOWN dự đoán UNKNOWN", "test_fp", gbr.NUM, "down"),
    ("FN: UNKNOWN dự đoán KNOWN", "test_fn", gbr.NUM, "down"),
    ("Tổng lỗi test (FP + FN)", "test_errors", gbr.NUM, "down"),
    ("Validation Balanced Accuracy", "val_bacc", gbr.PCT, "up"),
    ("Train accuracy", "train_accuracy", gbr.PCT, "up"),
    ("Sửa lỗi (baseline-hard được sửa)", "correction_rate", gbr.PCT, "up"),
    ("Giữ mẫu đúng (retention)", "retention_rate", gbr.PCT, "up"),
    ("Lỗi mới (mẫu đúng bị làm sai)", "new_error_count", gbr.NUM, "down"),
    ("Lỗi train còn lại", "current_hard_count", gbr.NUM, "down"),
    ("Số vòng thực chạy", "rounds_run", "0.00", "info"),
    ("Vòng được chọn", "selected_round", "0.00", "info"),
    ("Thời gian mỗi repeat (s)", "runtime_seconds", gbr.NUM, "down"),
)

# Two-sided 97.5% quantiles of Student's t, df = 1..30 (95% confidence intervals).
T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


# ----------------------------------------------------------------------------- statistics
def mean(values):
    return sum(values) / len(values)


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def t_critical(df: int) -> float:
    return T975[df - 1] if 1 <= df <= len(T975) else 1.96


def _betacf(a: float, b: float, x: float) -> float:
    tiny, qab, qap, qam = 1e-30, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def sign_flip_p(diffs: list[float]) -> tuple[float, float]:
    """Exact two-sided sign-flip test on the mean difference, and the smallest attainable p."""
    n = len(diffs)
    observed = abs(sum(diffs))
    hits = sum(
        1 for signs in itertools.product((1, -1), repeat=n)
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-12
    )
    return hits / 2 ** n, 2.0 / 2 ** n


def describe(values: list[float]) -> dict[str, float]:
    n = len(values)
    m, s = mean(values), sd(values)
    se = s / math.sqrt(n) if n > 1 else float("nan")
    half = t_critical(n - 1) * se if n > 1 else float("nan")
    return {
        "n": n, "mean": m, "sd": s, "se": se, "min": min(values), "median": statistics.median(values),
        "max": max(values), "range": max(values) - min(values),
        "ci_low": m - half, "ci_high": m + half, "cv": (s / abs(m) * 100.0) if n > 1 and m else float("nan"),
    }


def paired(a: list[float], b: list[float]) -> dict[str, float]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    m, s = mean(diffs), sd(diffs)
    se = s / math.sqrt(n)
    t = m / se if se > 0 else float("inf")
    p_sign, p_min = sign_flip_p(diffs)
    half = t_critical(n - 1) * se
    return {
        "n": n, "mean": m, "sd": s, "ci_low": m - half, "ci_high": m + half, "t": t, "df": n - 1,
        "p_t": t_two_sided_p(t, n - 1) if se > 0 else 0.0, "p_sign": p_sign, "p_min": p_min,
        "dz": m / s if s > 0 else float("inf"), "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
    }


# ----------------------------------------------------------------------------- loading
def load_run(summary_path: str, seed: int, first_repeats: int | None = None) -> dict:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    baseline, per_mode = gbr.collect(summary)
    runs_by_mode = {}
    for mode in (CONTROL, METHOD):
        runs = per_mode[mode]["runs"]
        runs_by_mode[mode] = runs[:first_repeats] if first_repeats else runs
    means = {
        mode: {k: mean([r[k] for r in runs]) for k in runs[0]} for mode, runs in runs_by_mode.items()
    }
    return {
        "seed": seed, "baseline": baseline, "means": means, "runs": runs_by_mode,
        "threshold": summary["threshold"], "encoder": summary["encoder"]["sha256"][:8],
        "hard_count": summary["initial_hard_manifest"]["count"], "status": summary["experiment"]["status"],
        "elapsed_h": summary["experiment"]["elapsed_seconds"] / 3600.0,
    }


def find_summary(folder: Path) -> str | None:
    found = sorted(glob.glob(str(folder / "**" / "summary.json"), recursive=True))
    return found[0] if found else None


def collect_runs(seeds: list[int]) -> tuple[list[dict], dict | None, list[int]]:
    runs, missing = [], []
    for seed in seeds:
        path = find_summary(HERE / "outputs" / f"fc_seed{seed}")
        if path is None:
            missing.append(seed)
            continue
        run = load_run(path, seed)
        if run["status"] != "complete":
            missing.append(seed)
            continue
        runs.append(run)
    reference = None
    found = sorted(glob.glob(str(HERE / REFERENCE_GLOB), recursive=True))
    if found:
        reference = load_run(found[0], REFERENCE_SEED, first_repeats=REPEATS_PER_RUN)
    return runs, reference, missing


def value(run: dict, mode: str, key: str) -> float:
    return run["baseline"][key] if mode == "baseline" else run["means"][mode][key]


# ----------------------------------------------------------------------------- workbook
def table(ws, row: int, headers, rows, formats=None, widths=None) -> int:
    gbr.style_header(ws, row, 1, headers)
    ws.row_dimensions[row].height = 30
    for i, values in enumerate(rows):
        for j, v in enumerate(values, start=1):
            cell = ws.cell(row=row + 1 + i, column=j, value=v)
            gbr.style_body(cell, i, formats[j - 1] if formats and j - 1 < len(formats) else None)
    return row + 1 + len(rows)


def section(ws, row: int, text: str) -> int:
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = gbr.LABEL_FONT
    return row + 1


def sheet_parameters(ws, runs, reference, missing):
    gbr.write_title(
        ws, "Tham số của thí nghiệm: fc_uniform_lr2e5",
        "Encoder v2 + head BinaryMLP; phần encoder được train: lớp fc. Mỗi lần chạy = một seed train head baseline khác.",
    )
    row = 5
    blocks = (
        ("Bài toán và dữ liệu", (
            ("Lớp positive", "UNKNOWN = masque-500-extracted (nhãn 1); KNOWN = swizerland-extracted (nhãn 0)"),
            ("Train / Val / Test", "68.000 / 12.000 / 20.000 mẫu (val tách ngẫu nhiên từ train; test là file test gốc, 10.000/lớp)"),
            ("Seed chia dữ liệu", "42 (cố định cho mọi lần chạy)"),
            ("Ngưỡng quyết định", "chọn trên val cho head baseline rồi giữ cố định (theo từng seed, xem sheet 'Từng lần chạy')"),
        )),
        ("Encoder", (
            ("Kiến trúc", "RawPacketEncoder (kiểu DF): 4 khối conv + lớp fc Linear 10.240 → 256"),
            ("Huấn luyện", "SupCon, chỉ Swizerland: 70 dòng/lớp × 500 lớp, 200 epoch, batch 32, SGD lr 0,1 (cosine), T = 0,1"),
            ("1-NN trên 500 lớp trang web", "91,22%"),
            ("SHA-256 (8 ký tự đầu)", runs[0]["encoder"] if runs else "2cfaa8b1"),
        )),
        ("Head BinaryMLP", (
            ("Cấu trúc", "Linear 256→256 → BatchNorm → ReLU → Dropout 0,3 → Linear 256→2"),
            ("Số tham số", "66.818"),
            ("Train baseline", "Adam lr 1e-3, 100 epoch tối đa, batch 128 cân bằng hai lớp, dừng sớm patience 15 theo val BAcc"),
        )),
        ("Giai đoạn sửa lỗi (chung)", (
            ("Số vòng tối đa × epoch/vòng", "25 × 2; dừng sớm sau 5 vòng không tiến bộ"),
            ("Dữ liệu", "toàn bộ tập train; mẫu khó chỉ dùng để theo dõi"),
            ("Chọn checkpoint", "tỉ lệ sửa lỗi cao nhất trong các vòng có val BAcc ≥ val BAcc baseline − 0,002"),
            ("Cắt gradient", "5,0"),
        )),
        ("Mode fc_uniform_lr2e5", (
            ("Hàm loss", "cross-entropy thường, mọi mẫu trọng số 1; không có số hạng phạt"),
            ("Tham số được train", "head (Adam lr 3e-4, weight decay 1e-4) và lớp fc của encoder (lr 2e-5, không weight decay; 2.621.696 tham số)"),
            ("Phần đóng băng", "4 khối conv của encoder (đầu ra làm phẳng 10.240 chiều lưu cache fp16); BatchNorm ở chế độ eval"),
            ("Đối chứng ghép cặp", "uniform_finetune: như trên nhưng fc đóng băng"),
        )),
        ("Thiết kế thống kê", (
            ("Đơn vị thống kê", f"một lần chạy (một kernel, một seed baseline) = trung bình {REPEATS_PER_RUN} repeat sửa lỗi (seed 42..46)"),
            ("Seed baseline đã hoàn thành", ", ".join(str(r["seed"]) for r in runs) or "(chưa có)"),
            ("Seed chưa có kết quả", ", ".join(str(s) for s in missing) or "không"),
            ("Seed tham khảo", f"{REFERENCE_SEED} (lượt trước, {REPEATS_PER_RUN} repeat đầu) — chỉ ở khối 'cả seed {REFERENCE_SEED}'" if reference else "không có"),
            ("Ngẫu nhiên thay đổi giữa các lần chạy", "khởi tạo và thứ tự batch của head baseline; còn lại cố định"),
        )),
    )
    for title, items in blocks:
        row = section(ws, row, title)
        row = table(ws, row, ("Tham số", "Giá trị"), items)
        row += 1
    row = section(ws, row, "Các thước đo thống kê (định nghĩa)")
    defs = (
        ("n", "số lần chạy độc lập"),
        ("Mean", "trung bình cộng giữa các lần chạy"),
        ("SD", "độ lệch chuẩn mẫu (chia n − 1)"),
        ("SE", "sai số chuẩn của trung bình = SD / √n"),
        ("Min / Median / Max / Range", "giá trị nhỏ nhất, trung vị, lớn nhất, khoảng biến thiên"),
        ("CI 95%", "mean ± t(0,975; n−1) × SE (phân phối Student; n nhỏ nên khoảng rộng)"),
        ("CV (%)", "hệ số biến thiên = SD / |Mean| × 100"),
        ("Δ ghép cặp", "hiệu hai mode trong cùng một lần chạy (cùng head baseline), rồi lấy thống kê trên các hiệu"),
        ("t, df, p (t-test)", "kiểm định t ghép cặp, hai phía, giả thuyết H0: trung bình hiệu = 0"),
        ("p (hoán vị dấu)", "kiểm định hoán vị dấu chính xác, hai phía; giá trị nhỏ nhất đạt được = 2 / 2^n"),
        ("Cohen's dz", "cỡ hiệu ứng ghép cặp = mean(Δ) / SD(Δ)"),
        ("W / L", "số lần chạy mà mode thứ nhất cao hơn / thấp hơn mode thứ hai"),
    )
    table(ws, row, ("Thước đo", "Ý nghĩa"), defs)
    gbr.set_widths(ws, (40, 120))


def sheet_runs(ws, runs, reference):
    gbr.write_title(
        ws, "Kết quả từng lần chạy (mỗi dòng = một seed baseline)",
        f"Giá trị của mode = trung bình {REPEATS_PER_RUN} repeat. Δ = fc_uniform_lr2e5 trừ mode so sánh trong cùng lần chạy.",
    )
    headers = (
        "Seed baseline", "Baseline test BAcc", "uniform_finetune test BAcc", "fc_uniform test BAcc",
        "Δ fc − uniform", "Δ fc − baseline", "fc Known Recall", "fc Unknown Recall", "fc FP", "fc FN", "fc Tổng lỗi",
        "baseline Tổng lỗi", "fc Sửa lỗi", "fc Giữ mẫu đúng", "fc Lỗi mới", "fc Train acc", "fc Val BAcc",
        "fc Vòng chạy", "fc Vòng chọn", "Ngưỡng", "fc Thời gian/repeat (s)", "Trạng thái",
    )
    formats = (
        "0", gbr.PCT, gbr.PCT, gbr.PCT, "+0.00%;-0.00%", "+0.00%;-0.00%", gbr.PCT, gbr.PCT, gbr.NUM, gbr.NUM, gbr.NUM,
        gbr.NUM, gbr.PCT, gbr.PCT, gbr.NUM, gbr.PCT, gbr.PCT, "0.00", "0.00", "0.00", gbr.NUM, None,
    )

    def line(run, tag):
        f, u, b = run["means"][METHOD], run["means"][CONTROL], run["baseline"]
        return (
            run["seed"], b["test_bacc"], u["test_bacc"], f["test_bacc"], f["test_bacc"] - u["test_bacc"],
            f["test_bacc"] - b["test_bacc"], f["test_known_recall"], f["test_unknown_recall"], f["test_fp"], f["test_fn"],
            f["test_errors"], b["test_errors"], f["correction_rate"], f["retention_rate"], f["new_error_count"],
            f["train_accuracy"], f["val_bacc"], f["rounds_run"], f["selected_round"], run["threshold"],
            f["runtime_seconds"], tag,
        )

    rows = [line(r, "hoàn thành") for r in runs]
    if reference:
        rows.append(line(reference, "tham khảo (lượt trước)"))
    table(ws, 5, headers, rows, formats)
    ws.freeze_panes = "B6"
    gbr.set_widths(ws, (13,) + (17,) * 20 + (24,))


def stats_block(ws, row, title, runs):
    row = section(ws, row, title)
    headers = ("Nhóm", "Metric", "Mode", "n", "Mean", "SD", "SE", "Min", "Median", "Max", "Range", "CI95% dưới", "CI95% trên", "CV (%)")
    out = []
    for label, key, fmt, _ in METRICS:
        for mode in ("baseline", CONTROL, METHOD):
            if mode == "baseline" and key in ("rounds_run", "selected_round", "runtime_seconds"):
                continue
            d = describe([value(r, mode, key) for r in runs])
            out.append((label, key, mode, d["n"], d["mean"], d["sd"], d["se"], d["min"], d["median"], d["max"], d["range"],
                        d["ci_low"], d["ci_high"], d["cv"], fmt))
    gbr.style_header(ws, row, 1, headers)
    ws.row_dimensions[row].height = 28
    for i, item in enumerate(out):
        fmt = item[-1]
        for j, v in enumerate(item[:-1], start=1):
            cell = ws.cell(row=row + 1 + i, column=j, value=v)
            number = "0" if j == 4 else ("0.00" if j == 14 else (fmt if 5 <= j <= 13 else None))
            gbr.style_body(cell, i, number)
    return row + 1 + len(out) + 1


def sheet_stats(ws, runs, reference):
    gbr.write_title(
        ws, "Thống kê mô tả giữa các lần chạy",
        f"Khối 1: {len(runs)} seed mới hoàn thành. Khối 2: cộng thêm seed {REFERENCE_SEED} (lượt trước).",
    )
    row = stats_block(ws, 5, f"Khối 1 — {len(runs)} lần chạy (seed {', '.join(str(r['seed']) for r in runs)})", runs)
    if reference:
        all_runs = runs + [reference]
        stats_block(ws, row, f"Khối 2 — {len(all_runs)} lần chạy (thêm seed {REFERENCE_SEED})", all_runs)
    ws.freeze_panes = "D6"
    gbr.set_widths(ws, (34, 22, 20, 5, 12, 12, 12, 12, 12, 12, 12, 13, 13, 9))


def sheet_paired(ws, runs, reference):
    gbr.write_title(
        ws, "Kiểm định ghép cặp giữa các mode (theo lần chạy)",
        "Mỗi cặp so hai mode trong cùng lần chạy. p chưa hiệu chỉnh đa so sánh; xem sheet 'Tham số' cho định nghĩa.",
    )
    pairs = ((METHOD, CONTROL), (METHOD, "baseline"), (CONTROL, "baseline"))
    keys = (("test_bacc", "Test Balanced Accuracy", gbr.PCT), ("test_errors", "Tổng lỗi test", gbr.NUM),
            ("test_known_recall", "Known Recall", gbr.PCT), ("test_unknown_recall", "Unknown Recall", gbr.PCT))
    headers = ("Metric", "Mode A", "Mode B", "n", "Mean(A−B)", "SD(A−B)", "CI95% dưới", "CI95% trên", "t", "df",
               "p (t-test)", "p (hoán vị dấu)", "p nhỏ nhất đạt được", "Cohen's dz", "W (A>B)", "L (A<B)")
    row = 5
    for title, group in ((f"Khối 1 — {len(runs)} lần chạy", runs),
                         (f"Khối 2 — thêm seed {REFERENCE_SEED}", runs + [reference] if reference else None)):
        if group is None or len(group) < 2:
            continue
        row = section(ws, row, title)
        rows = []
        for key, label, fmt in keys:
            for a, b in pairs:
                res = paired([value(r, a, key) for r in group], [value(r, b, key) for r in group])
                rows.append((label, a, b, res["n"], res["mean"], res["sd"], res["ci_low"], res["ci_high"], res["t"], res["df"],
                             res["p_t"], res["p_sign"], res["p_min"], res["dz"], res["wins"], res["losses"], fmt))
        gbr.style_header(ws, row, 1, headers)
        ws.row_dimensions[row].height = 30
        for i, item in enumerate(rows):
            fmt = item[-1]
            for j, v in enumerate(item[:-1], start=1):
                cell = ws.cell(row=row + 1 + i, column=j, value=v)
                number = {4: "0", 5: fmt, 6: fmt, 7: fmt, 8: fmt, 9: "0.00", 10: "0", 11: "0.0000", 12: "0.0000",
                          13: "0.0000", 14: "0.00", 15: "0", 16: "0"}.get(j)
                if fmt == gbr.PCT and j in (5, 6, 7, 8):
                    number = "+0.0000%;-0.0000%"
                gbr.style_body(cell, i, number)
        row += len(rows) + 3
    gbr.set_widths(ws, (26, 20, 20, 5, 13, 13, 13, 13, 9, 5, 12, 14, 14, 11, 9, 9))


def sheet_repeats(ws, runs, reference):
    gbr.write_title(ws, "Chi tiết từng repeat", "Mỗi dòng = một repeat sửa lỗi của một seed baseline và một mode.")
    headers = ("Seed baseline", "Mode", "Repeat", "Test BAcc", "Known Recall", "Unknown Recall", "Tổng lỗi", "Sửa lỗi",
               "Giữ mẫu đúng", "Lỗi mới", "Train acc", "Val BAcc", "Vòng chọn", "Thời gian (s)")
    rows = []
    for run in runs + ([reference] if reference else []):
        for mode in (CONTROL, METHOD):
            for repeat, r in enumerate(run["runs"][mode]):
                rows.append((run["seed"], mode, repeat, r["test_bacc"], r["test_known_recall"], r["test_unknown_recall"],
                             r["test_errors"], r["correction_rate"], r["retention_rate"], r["new_error_count"],
                             r["train_accuracy"], r["val_bacc"], r["selected_round"], r["runtime_seconds"]))
    table(ws, 5, headers, rows, ("0", None, "0", gbr.PCT, gbr.PCT, gbr.PCT, gbr.NUM, gbr.PCT, gbr.PCT, gbr.NUM, gbr.PCT,
                                 gbr.PCT, "0", gbr.NUM))
    ws.freeze_panes = "A6"
    gbr.set_widths(ws, (13, 20, 8) + (14,) * 11)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47])
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "son_tung_fc_uniform_seed_statistics.xlsx")
    args = parser.parse_args()
    runs, reference, missing = collect_runs(args.seeds)
    if len(runs) < 2:
        raise SystemExit(f"need at least 2 completed runs, found {len(runs)}")
    workbook = Workbook()
    sheet_parameters(workbook.active, runs, reference, missing)
    workbook.active.title = "Tham số"
    sheet_runs(workbook.create_sheet("Từng lần chạy"), runs, reference)
    sheet_stats(workbook.create_sheet("Thống kê"), runs, reference)
    sheet_paired(workbook.create_sheet("Kiểm định ghép cặp"), runs, reference)
    sheet_repeats(workbook.create_sheet("Repeat chi tiết"), runs, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(args.output)
    print(f"Saved: {args.output} | runs: {[r['seed'] for r in runs]} | missing: {missing} | reference: {bool(reference)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
