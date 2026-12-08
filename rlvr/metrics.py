"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in (n, c, k)):
        raise ValueError("n, c, and k must be integers")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid pass_at_k parameters")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("inputs must be dictionaries")
    if (not a or set(a) != set(b) or set(a) != set(families)
            or any(not isinstance(task_id, str) or not task_id for task_id in a)):
        raise ValueError("inputs must have the same nonempty string IDs")
    if any(not _finite_number(value) for value in a.values()) or any(
            not _finite_number(value) for value in b.values()):
        raise ValueError("scores must be finite numbers")
    if any(not isinstance(family, str) or not family for family in families.values()):
        raise ValueError("family names must be nonempty strings")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    deltas = {task_id: a[task_id] - b[task_id] for task_id in a}
    ids_by_family = {}
    for task_id in sorted(deltas):
        ids_by_family.setdefault(families[task_id], []).append(task_id)
    rng = random.Random(seed)
    estimates = []
    ordered_families = sorted(ids_by_family)
    for _ in range(iters):
        sampled = []
        for family in ordered_families:
            ids = ids_by_family[family]
            size = len(ids)
            sampled.extend(deltas[ids[rng.randrange(size)]] for _ in range(size))
        estimates.append(sum(sampled) / len(sampled))
    estimates.sort()
    lo = estimates[math.ceil(0.025 * iters) - 1]
    hi = estimates[math.ceil(0.975 * iters) - 1]
    mean = sum(deltas[task_id] for task_id in sorted(deltas)) / len(deltas)
    return mean, lo, hi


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a list or tuple")
    if (any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list must contain unique positive integers")
    if not rows:
        return {}

    grouped = {}
    samples_seen = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        checkpoint, family, task_id = (row.get("checkpoint"), row.get("family"), row.get("id"))
        if any(not isinstance(value, str) or not value
               for value in (checkpoint, family, task_id)):
            raise ValueError("checkpoint, family, and id must be nonempty strings")
        sample_idx, length, correct = row.get("sample_idx"), row.get("length"), row.get("correct")
        if (isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0
                or isinstance(length, bool) or not isinstance(length, int) or length < 0
                or type(correct) is not int or correct not in (0, 1)
                or type(row.get("greedy")) is not bool
                or type(row.get("formatted")) is not bool
                or type(row.get("truncated")) is not bool):
            raise ValueError("invalid completion row values")
        key = (checkpoint, task_id)
        if key in grouped and grouped[key][0]["family"] != family:
            raise ValueError("one checkpoint/id pair cannot have multiple families")
        sample_key = (checkpoint, task_id, sample_idx)
        if sample_key in samples_seen:
            raise ValueError("duplicate sample_idx in checkpoint/id pair")
        samples_seen[sample_key] = True
        grouped.setdefault(key, []).append(row)

    for group_rows in grouped.values():
        ordinary = sum(not row["greedy"] for row in group_rows)
        greedy = sum(row["greedy"] for row in group_rows)
        if ordinary < 1 or greedy != 1 or any(k > ordinary for k in k_list):
            raise ValueError("each checkpoint/id needs samples and exactly one greedy row")

    def summarize_rows(subset):
        ids = {}
        for row in subset:
            ids.setdefault(row["id"], []).append(row)
        result = {}
        for k in k_list:
            estimates = []
            for task_rows in ids.values():
                ordinary = [row for row in task_rows if not row["greedy"]]
                estimates.append(pass_at_k(len(ordinary), sum(row["correct"] for row in ordinary), k))
            result[f"pass_at_{k}"] = sum(estimates) / len(estimates)
        greedy_rows = [row for row in subset if row["greedy"]]
        result["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
        result["format_rate"] = sum(row["formatted"] for row in subset) / len(subset)
        result["truncation_rate"] = sum(row["truncated"] for row in subset) / len(subset)
        result["mean_length"] = sum(row["length"] for row in subset) / len(subset)
        return result

    checkpoints = {}
    checkpoint_names = sorted({checkpoint for checkpoint, _ in grouped})
    for checkpoint in checkpoint_names:
        checkpoint_rows = [row for (name, _), values in grouped.items()
                           if name == checkpoint for row in values]
        summary = summarize_rows(checkpoint_rows)
        families = {}
        for family in sorted({row["family"] for row in checkpoint_rows}):
            families[family] = summarize_rows([row for row in checkpoint_rows if row["family"] == family])
        summary["by_family"] = families
        checkpoints[checkpoint] = summary
    return checkpoints
