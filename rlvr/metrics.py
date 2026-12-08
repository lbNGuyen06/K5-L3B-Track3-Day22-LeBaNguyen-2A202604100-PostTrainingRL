"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool)")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"ngoài miền: n={n}, c={c}, k={k}")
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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng")
    for key in ids:
        if not _is_name(key):
            raise ValueError(f"ID không hợp lệ: {key!r}")
        for value in (a[key], b[key]):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"giá trị của {key!r} phải là số hữu hạn")
        if not _is_name(families[key]):
            raise ValueError(f"họ của {key!r} không hợp lệ")

    delta = {key: a[key] - b[key] for key in ids}
    groups: dict[str, list[float]] = {}
    for key in sorted(ids):
        groups.setdefault(families[key], []).append(delta[key])
    ordered = [groups[name] for name in sorted(groups)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for values in ordered:
            m = len(values)
            for _ in range(m):
                acc += values[rng.randrange(m)]
        means.append(acc / total)
    means.sort()

    point = sum(delta[key] for key in sorted(ids)) / total
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


_STR_FIELDS = ("checkpoint", "family", "id")
_BOOL_FIELDS = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for field in _STR_FIELDS:
        if not _is_name(row.get(field)):
            raise ValueError(f"{field} phải là str khác rỗng")
    for field in _BOOL_FIELDS:
        if not isinstance(row.get(field), bool):
            raise ValueError(f"{field} phải là bool")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm")


def _mean(values) -> float:
    return sum(values) / len(values)


def _block(rows: list[dict], k_list) -> dict:
    """Các khóa số cho một nhóm dòng (cả checkpoint hoặc một họ)."""
    sampled: dict[str, list[int]] = {}
    for row in rows:
        if not row["greedy"]:
            sampled.setdefault(row["id"], []).append(row["correct"])
    result = {}
    for k in k_list:
        result[f"pass_at_{k}"] = _mean([pass_at_k(len(v), sum(v), k) for _, v in sorted(sampled.items())])
    result["greedy_accuracy"] = _mean([row["correct"] for row in rows if row["greedy"]])
    result["format_rate"] = _mean([1 if row["formatted"] else 0 for row in rows])
    result["truncation_rate"] = _mean([1 if row["truncated"] else 0 for row in rows])
    result["mean_length"] = _mean([row["length"] for row in rows])
    return result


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
    try:
        k_list = tuple(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương") from error
    if not k_list or any(not _is_int(k) or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương, không trùng")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _validate_row(row)
        key = (row["checkpoint"], row["id"])
        info = pairs.setdefault(key, {"family": row["family"], "indices": set(), "sampled": 0, "greedy": 0})
        if info["family"] != row["family"]:
            raise ValueError(f"cặp {key} có nhiều hơn một họ")
        if row["sample_idx"] in info["indices"]:
            raise ValueError(f"cặp {key} trùng sample_idx {row['sample_idx']}")
        info["indices"].add(row["sample_idx"])
        info["greedy" if row["greedy"] else "sampled"] += 1
    for key, info in pairs.items():
        if info["greedy"] != 1:
            raise ValueError(f"cặp {key} phải có đúng một dòng greedy")
        if info["sampled"] < 1:
            raise ValueError(f"cặp {key} phải có ít nhất một mẫu thường")
        if max(k_list) > info["sampled"]:
            raise ValueError(f"k lớn hơn số mẫu thường của cặp {key}")

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)

    summary = {}
    for checkpoint in sorted(by_checkpoint):
        group = by_checkpoint[checkpoint]
        block = _block(group, k_list)
        by_family: dict[str, list[dict]] = {}
        for row in group:
            by_family.setdefault(row["family"], []).append(row)
        block["by_family"] = {name: _block(by_family[name], k_list) for name in sorted(by_family)}
        summary[checkpoint] = block
    return summary
