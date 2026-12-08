"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each case must be a dictionary")
        if ("label" not in row or type(row["label"]) is not bool
                or not isinstance(row.get("text"), str)
                or not isinstance(row.get("answer"), str)
                or type(row.get("truncated")) is not bool):
            raise ValueError("invalid verifier case")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    selected, seen_samples, family_by_id = [], set(), {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each completion must be a dictionary")
        checkpoint, greedy = row.get("checkpoint"), row.get("greedy")
        if not isinstance(checkpoint, str) or type(greedy) is not bool:
            raise ValueError("invalid checkpoint or greedy flag")
        if checkpoint != "dapo" or greedy:
            continue
        family, task_id = row.get("family"), row.get("id")
        sample_idx, text, answer, truncated = (row.get("sample_idx"), row.get("text"),
                                                row.get("answer"), row.get("truncated"))
        if (not isinstance(family, str) or not family or not isinstance(task_id, str) or not task_id
                or isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0
                or not isinstance(text, str) or not isinstance(answer, str)
                or type(truncated) is not bool):
            raise ValueError("invalid DAPO sampled completion")
        sample_key = (task_id, sample_idx)
        if sample_key in seen_samples:
            raise ValueError("duplicate ID/sample_idx")
        seen_samples.add(sample_key)
        if task_id in family_by_id and family_by_id[task_id] != family:
            raise ValueError("task ID has multiple families")
        family_by_id[task_id] = family
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        selected.append((family, task_id, delta))

    by_family_id = {}
    for family, task_id, delta in selected:
        by_family_id.setdefault(family, {}).setdefault(task_id, []).append(delta)
    result = {}
    for family in sorted(by_family_id):
        task_means = [sum(values) / len(values) for values in by_family_id[family].values()]
        result[family] = sum(task_means) / len(task_means)
    return result
