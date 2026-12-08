"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from fractions import Fraction
import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là số nguyên.")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    num = math.comb(n - c, k)
    den = math.comb(n, k)
    try:
        ratio = num / den
    except OverflowError:
        ratio = float(Fraction(num, den))
    return float(1.0 - ratio)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là số nguyên dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là số nguyên.")

    keys_a = set(a.keys())
    if not keys_a or keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b và families phải khác rỗng và có cùng tập ID.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in keys_a:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là chuỗi khác rỗng.")
        if not (_is_finite_number(a[task_id]) and _is_finite_number(b[task_id])):
            raise ValueError(f"Giá trị của a và b phải là số hữu hạn: {task_id}")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ phải là chuỗi khác rỗng: {task_id}")
        by_family[fam].append(task_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family):
        group: list[float] = []
        for task_id in sorted(by_family[fam]):
            delta = float(a[task_id]) - float(b[task_id])
            group.append(delta)
            all_deltas.append(delta)
        family_deltas.append(group)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_deltas:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = min(iters - 1, max(0, math.ceil(0.025 * iters) - 1))
    hi_idx = min(iters - 1, max(0, math.ceil(0.975 * iters) - 1))
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(task_entries: list[tuple[list[dict], dict]], ks: list[int]) -> dict:
    num_tasks = len(task_entries)
    metrics: dict[str, float] = {}
    for k in ks:
        total_pass = 0.0
        for regular_rows, _ in task_entries:
            n = len(regular_rows)
            c = sum(row["correct"] for row in regular_rows)
            total_pass += pass_at_k(n, c, k)
        metrics[f"pass_at_{k}"] = total_pass / num_tasks

    metrics["greedy_accuracy"] = sum(greedy["correct"] for _, greedy in task_entries) / num_tasks

    all_rows = [row for regular_rows, greedy in task_entries for row in (*regular_rows, greedy)]
    total_rows = len(all_rows)
    metrics["format_rate"] = sum(1 for row in all_rows if row["formatted"]) / total_rows
    metrics["truncation_rate"] = sum(1 for row in all_rows if row["truncated"]) / total_rows
    metrics["mean_length"] = sum(row["length"] for row in all_rows) / total_rows
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy số nguyên dương.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải duyệt được.") from exc
    if any(not _is_strict_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải chứa các số nguyên dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list các bản ghi.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là chuỗi khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là số nguyên không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là số nguyên không âm.")

        key = (checkpoint, task_id)
        entry = pairs.get(key)
        if entry is None:
            entry = {"family": family, "indices": set(), "regular": [], "greedy": []}
            pairs[key] = entry
        elif entry["family"] != family:
            raise ValueError(f"Cặp {key} có nhiều họ bài khác nhau.")

        if sample_idx in entry["indices"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} trong cặp {key}.")
        entry["indices"].add(sample_idx)

        if greedy:
            entry["greedy"].append(row)
        else:
            entry["regular"].append(row)

    by_checkpoint: dict[str, list[tuple[str, list[dict], dict]]] = defaultdict(list)
    for (checkpoint, task_id), entry in sorted(pairs.items()):
        regular_rows = entry["regular"]
        greedy_rows = entry["greedy"]
        if not regular_rows:
            raise ValueError(f"Cặp {(checkpoint, task_id)} thiếu mẫu thường.")
        if len(greedy_rows) != 1:
            raise ValueError(f"Cặp {(checkpoint, task_id)} phải có đúng một mẫu greedy.")
        for k in ks:
            if k > len(regular_rows):
                raise ValueError(f"k={k} vượt quá số mẫu thường ({len(regular_rows)}) của {(checkpoint, task_id)}.")
        by_checkpoint[checkpoint].append((entry["family"], regular_rows, greedy_rows[0]))

    result: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        entries = by_checkpoint[checkpoint]
        all_tasks = [(regular_rows, greedy_row) for _, regular_rows, greedy_row in entries]
        summary = _aggregate_group(all_tasks, ks)

        by_family_tasks: dict[str, list[tuple[list[dict], dict]]] = defaultdict(list)
        for family, regular_rows, greedy_row in entries:
            by_family_tasks[family].append((regular_rows, greedy_row))

        summary["by_family"] = {
            family: _aggregate_group(by_family_tasks[family], ks)
            for family in sorted(by_family_tasks)
        }
        result[checkpoint] = summary

    return result
