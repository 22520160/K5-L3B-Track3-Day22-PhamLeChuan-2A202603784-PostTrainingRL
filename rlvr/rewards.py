"""Conversational reward callbacks for TRL."""

from .verifiers import is_truncated, parse_final_line, verify_final_line


def _completion_text(completion):
    if not isinstance(completion, list) or len(completion) != 1 or not isinstance(completion[0], dict):
        raise ValueError("each completion must contain one message")
    text = completion[0].get("content")
    if not isinstance(text, str):
        raise ValueError("completion content must be str")
    return text


def _completion_batch(completions):
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    return [_completion_text(completion) for completion in completions]


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    # Pseudo-code
    # 1. Kiểm tra ba list cùng độ dài và cấu trúc completion -> ValueError.
    # 2. eos = hợp của eos_token_id và eos_token_ids trong kwargs (bỏ None).
    # 3. Với mỗi (completion, ans, ids):
    #        text = completion[0]["content"]
    #        truncated = len(ids) >= max_len và không có EOS nào trong ids
    #        điểm = verify_final_line(text, ans, truncated)
    # 4. return list điểm (float), đúng thứ tự batch.
    texts = _completion_batch(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list) or not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("batch lengths must match")
    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len must be positive int")
    eos_values = []
    if "eos_token_id" in kwargs and kwargs["eos_token_id"] is not None:
        eos_values.append(kwargs["eos_token_id"])
    eos_list = kwargs.get("eos_token_ids")
    if eos_list is not None:
        if not isinstance(eos_list, list):
            raise ValueError("eos_token_ids must be a list or None")
        eos_values.extend(eos_list)
    if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in eos_values):
        raise ValueError("EOS ids must be nonnegative integers")
    result = []
    for text, ans, ids in zip(texts, answer, completion_ids):
        if not isinstance(ans, str):
            raise ValueError("answers must be strings")
        # With no EOS metadata, no EOS can be observed and the sequence is
        # considered truncated when it reaches the generation limit.
        truncated = len(ids) >= max_len and not any(token in ids for token in eos_values) if isinstance(ids, list) else False
        if not isinstance(ids, list):
            raise ValueError("completion token IDs must be lists")
        if eos_values:
            truncated = is_truncated(ids, eos_values[0], max_len) and not any(token in ids for token in eos_values)
        else:
            # Validate all token IDs with a sentinel EOS that cannot be present.
            is_truncated(ids, max(ids, default=0) + 1, max_len)
        result.append(verify_final_line(text, ans, truncated))
    return result


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    # Pseudo-code
    # 1. Kiểm tra cấu trúc completion như correctness_reward.
    # 2. Mỗi completion: 0.1 nếu parse_final_line(content) không phải None, ngược lại 0.0
    texts = _completion_batch(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra max_len, cache, token ID -> ValueError.
    # 2. start = max_len - cache
    # 3. Với mỗi list ids, L = len(ids):
    #        L <= start      -> 0.0
    #        start < L < max_len -> giảm tuyến tính từ 0 về -1
    #        L >= max_len    -> -1.0
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    if (isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1
            or isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len):
        raise ValueError("invalid length parameters")
    lengths = []
    for ids in completion_ids:
        if not isinstance(ids, list) or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids):
            raise ValueError("invalid completion token IDs")
        lengths.append(len(ids))
    start = max_len - cache
    return [0.0 if length <= start else max(-1.0, -(length - start) / cache) for length in lengths]
