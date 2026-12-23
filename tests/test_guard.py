from mini_agent.guard import LoopGuard


def feed(guard, calls, failed=False):
    reason = None
    for name, arguments, result in calls:
        guard.record_call(name, arguments, result)
        reason = guard.end_step(failed)
    return reason


def test_same_call_same_result():
    assert "连续 3 次" in feed(LoopGuard(), [("t", '{"a":1,"b":2}', "x"), ("t", '{"b":2, "a":1}', "x"), ("t", '{"a":1,"b":2}', "x")])


def test_polling_with_changing_result_is_progress():
    assert feed(LoopGuard(), [("status", "{}", f"{i}%") for i in range(10)]) is None


def test_two_step_cycle():
    pair = [("a", "{}", "1"), ("b", "{}", "2")]
    assert feed(LoopGuard(), pair * 2) is None
    assert "来回循环" in feed(LoopGuard(), pair * 3)


def test_consecutive_errors_and_reset():
    guard = LoopGuard()
    assert feed(guard, [("t", str(i), "错") for i in range(4)], failed=True) is None
    assert feed(guard, [("t", "ok", "好")]) is None
    assert feed(guard, [("t", str(i), "错") for i in range(4)], failed=True) is None
    assert "全部出错" in feed(guard, [("t", "9", "错")], failed=True)
