"""终局答卷逐项误差。只在封存后查看漏项、误增和顺序错误，不替代整题判分。"""

from collections import Counter

from .qa import normalized_answer


def _items(key, value):
    if key == "q011":
        if not isinstance(value, dict):
            return None
        counts = Counter()
        for word, n in value.items():
            token = normalized_answer(word)
            if type(n) is not int or n <= 0 or token in counts:
                return None
            counts[token] = n
        return counts
    if not isinstance(value, list):
        return None
    tokens = Counter()
    for order, entry in enumerate(value):
        if key == "q001":
            if not isinstance(entry, list) or len(entry) != 2 or not all(isinstance(s, str) for s in entry):
                return None
            tokens[tuple(normalized_answer(entry))] += 1
        elif key in ("q006", "q008"):
            # 同一人衣着内部忽略排列，不能把另一个人的单品挪过来补足。
            if entry is None:
                continue
            if not isinstance(entry, str):
                return None
            tokens.update((order, normalized_answer(s)) for s in entry.split("、"))
        elif isinstance(entry, str):
            tokens[normalized_answer(entry)] += 1
        else:
            return None
    return tokens


def memory_diagnostics(sheet, answers):
    """逐对门牌、逐起异常、逐人单品与分动作人次，重复项只能与真值一一匹配。"""
    result = {}
    for q in sheet["questions"]:
        key = q["id"]
        if key not in ("q001", "q004", "q006", "q008", "q011") or not q.get("scorable", True):
            continue
        expected = _items(key, q["answer"])
        response = _items(key, answers.get(key))
        status = "missing" if key not in answers else "invalid" if response is None else "compared"
        row = dict(status=status, expected=sum(expected.values()))
        if response is not None:
            matched = sum((expected & response).values())
            row.update(matched=matched, omitted=row["expected"]-matched, extra=sum(response.values())-matched)
        result[key] = row
    return result
