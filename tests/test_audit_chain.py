import copy
import json

from yubi_pm.audit import AuditLog


def make_log(n=20):
    log = AuditLog()
    for i in range(n):
        log.append("fill" if i % 2 else "reject", {"i": i, "x": i * 1.5})
    return log


def test_valid_chain_verifies():
    assert AuditLog.verify(make_log().entries) == (True, None)


def test_modifying_an_entry_is_detected():
    e = copy.deepcopy(make_log().entries)
    e[7]["data"]["x"] = 0.0
    assert AuditLog.verify(e) == (False, 7)


def test_deleting_an_entry_is_detected():
    e = copy.deepcopy(make_log().entries)
    del e[5]
    ok, idx = AuditLog.verify(e)
    assert not ok and idx == 5


def test_reordering_is_detected():
    e = copy.deepcopy(make_log().entries)
    e[3], e[4] = e[4], e[3]
    assert not AuditLog.verify(e)[0]


def test_recomputed_hash_after_edit_still_breaks_next_link():
    log = make_log()
    e = copy.deepcopy(log.entries)
    e[4]["data"]["x"] = -1
    from yubi_pm.audit import _digest
    e[4]["hash"] = _digest({k: e[4][k] for k in ("seq", "kind", "data", "prev")})
    assert AuditLog.verify(e) == (False, 5)       # attacker must rewrite the whole suffix


def test_truncation_changes_head_hash():
    log = make_log()
    short = AuditLog()
    for e in log.entries[:-1]:
        short.append(e["kind"], e["data"])
    assert short.head != log.head                  # head hash pinned externally => truncation visible


def test_jsonl_roundtrip(tmp_path):
    log = make_log()
    p = tmp_path / "a.jsonl"
    log.dump_jsonl(str(p))
    assert AuditLog.verify(AuditLog.load_jsonl(str(p))) == (True, None)
    lines = p.read_text().splitlines()
    d = json.loads(lines[2]); d["data"]["i"] = 999; lines[2] = json.dumps(d)
    p.write_text("\n".join(lines))
    assert not AuditLog.verify(AuditLog.load_jsonl(str(p)))[0]
