"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math
import re

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    # Restrict the source language before passing it to Python's parser.  This
    # excludes names, decimals, unicode digits, underscores, and other syntax.
    if not expr or re.fullmatch(r"[0-9()+*\-\s]+", expr, flags=re.ASCII) is None:
        raise ValueError("invalid expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise ValueError("invalid expression") from exc

    def canonical(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int):
            return str(-node.operand.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            left, right = canonical(node.left), canonical(node.right)
            if op in {"+", "*"} and right < left:
                left, right = right, left
            return f"({left}{op}{right})"
        raise ValueError("unsupported expression")

    return canonical(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("invalid split inputs")
    if any(not isinstance(f, str) or not f for f in heldout_families) or len(set(heldout_families)) != len(heldout_families):
        raise ValueError("invalid heldout families")
    rank = {"train_pool": 0, "dev": 1, "heldout": 2}
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row must be dict")
        if (not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("family"), str) or not row["family"]
                or not isinstance(row.get("expr"), str)
                or not isinstance(row.get("prompt"), list)
                or not isinstance(row.get("split"), str) or row["split"] not in rank):
            raise ValueError("invalid row")
        if any(not isinstance(message, dict)
               or not isinstance(message.get("role"), str)
               or not isinstance(message.get("content"), str)
               for message in row["prompt"]):
            raise ValueError("invalid prompt")
        # Validate the expression and the prompt shape through their canonicalizers.
        fingerprint = expr_fingerprint(row["expr"])
        try:
            phash = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid prompt") from exc
        target = "heldout" if row["family"] in heldout_families else row["split"]
        canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        normalized.append((row["id"], -rank[target], canonical_row, row, phash, fingerprint, target))
    normalized.sort(key=lambda item: (item[0], item[1], item[2]))
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    result = {"train_pool": [], "dev": [], "heldout": []}
    for task_id, _, _, row, phash, fingerprint, target in normalized:
        if task_id in seen_ids or phash in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
        seen_exprs.add(fingerprint)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or (isinstance(p, float) and not math.isfinite(p)) or not 0 <= p <= 1):
        raise ValueError("p must be finite and in [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive integer")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    for value, label in ((n, "n"), (lo, "lo"), (hi, "hi")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must be int")
    if n < 0 or not (0 <= lo <= hi <= 8) or not isinstance(per_family, bool):
        raise ValueError("invalid selection parameters")
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    eligible = []
    ids = set()
    for row in passrates:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("invalid passrate row")
        if row["id"] in ids:
            raise ValueError("duplicate id")
        ids.add(row["id"])
        family, c, samples = row.get("family"), row.get("c"), row.get("n", 8)
        if not isinstance(family, str) or not family or isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid passrate values")
        if isinstance(samples, bool) or not isinstance(samples, int) or samples != 8:
            raise ValueError("n must be 8")
        if lo <= c <= hi:
            eligible.append(row)
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if n == 0:
        return []
    if len(eligible) < n:
        raise ValueError("not enough eligible rows")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    selected = []
    offsets = {family: 0 for family in by_family}
    families = sorted(by_family)
    while len(selected) < n:
        for family in families:
            offset = offsets[family]
            if offset < len(by_family[family]):
                selected.append(by_family[family][offset])
                offsets[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not isinstance(passrates, list) or not isinstance(ids, list):
        raise ValueError("passrates and ids must be lists")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive integer")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("invalid passrate row")
        if row["id"] in by_id:
            raise ValueError("duplicate passrate id")
        c = row.get("c")
        if not isinstance(row.get("family"), str) or not row["family"] or isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid passrate values")
        samples = row.get("n", 8)
        if isinstance(samples, bool) or not isinstance(samples, int) or samples != 8:
            raise ValueError("n must be 8")
        by_id[row["id"]] = c
    if any(not isinstance(task_id, str) for task_id in ids):
        raise ValueError("requested ids must be strings")
    if len(set(ids)) != len(ids) or any(task_id not in by_id for task_id in ids):
        raise ValueError("missing or duplicate requested id")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id] / 8, G) for task_id in ids) / len(ids)
