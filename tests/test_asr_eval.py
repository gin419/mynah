"""scripts/asr_eval.py: the benchmark's metric, sampling, TextGrid and manifest code.

No model weights, no network, no MLX: only the pure parts that decide what is
measured and how it is scored.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("asr_eval", ROOT / "scripts" / "asr_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["asr_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load()


# --------------------------------------------------------------------------- metric
def test_tokens_mixed_text_is_cjk_chars_plus_latin_words():
    assert ev.aq.tokens("我用 GitHub Actions 跑CI。") == ["我", "用", "github", "actions", "跑", "ci"]
    assert ev.aq.tokens("[UNK] 好的 <sil>") == ["好", "的"]


def test_utt_stats_counts_edits_against_reference_tokens():
    s = ev.utt_stats("我用 github 跑", "我用 GitHub Actions 跑 CI")
    assert s["n"] == 6 and s["edits"] == 2
    assert s["en_ref"] == 3 and s["en_hit"] == 1
    assert not s["empty"] and not s["loop"]


def test_utt_stats_flags_empty_output():
    s = ev.utt_stats("", "你好")
    assert s["empty"] and s["edits"] == 2 and s["n"] == 2


def test_utt_stats_flags_repetition_loop_but_not_a_short_laugh():
    ref = "我们明天开会"
    assert ev.utt_stats("我们明天开会" + "开会" * 20, ref)["loop"]
    assert not ev.utt_stats("哈哈哈哈", "哈哈哈")["loop"]


def test_max_run_finds_repeated_ngrams():
    assert ev.max_run(list("abcabcabcabc")) == 12
    assert ev.max_run(list("abcd")) == 0
    assert ev.max_run(list("aaaa")) == 4


def test_t2s_is_applied_to_both_sides_when_given():
    fake = {"開會": "开会"}.get
    s = ev.utt_stats("開會", "开会", t2s=lambda x: fake(x, x))
    assert s["edits"] == 0


def test_aggregate_is_corpus_level():
    a = ev.utt_stats("ab", "ab cd")        # 1 edit / 2 tokens
    b = ev.utt_stats("你好世界", "你好世界")  # 0 / 4
    agg = ev.aggregate([a, b])
    assert agg["ref_tokens"] == 6 and agg["err"] == pytest.approx(1 / 6)
    assert agg["en_recall"] == pytest.approx(1 / 2)


# --------------------------------------------------------------------------- sampling
def test_sample_key_is_stable_and_salted():
    k = ev.sample_key("ascend", "test/00000")
    assert k == ev.sample_key("ascend", "test/00000")
    assert k != ev.sample_key("yodas", "test/00000")
    assert len(k) == 40


def test_take_by_hash_is_order_independent_and_stops_at_budget():
    items = [{"utt": f"u{i}", "dur": 1.0, "session": "s"} for i in range(50)]
    a = ev.take_by_hash("x", items, 10.0)
    b = ev.take_by_hash("x", list(reversed(items)), 10.0)
    assert [i["utt"] for i in a] == [i["utt"] for i in b]
    assert len(a) == 10
    assert len(ev.take_by_hash("x", items, None)) == 50


def test_take_by_hash_is_prefix_stable_when_items_are_added():
    items = [{"utt": f"u{i}", "dur": 1.0} for i in range(40)]
    more = items + [{"utt": f"v{i}", "dur": 1.0} for i in range(40)]
    small = {i["utt"] for i in ev.take_by_hash("x", items, 40.0)}
    picked = [i["utt"] for i in ev.take_by_hash("x", more, None)]
    order = [u for u in picked if u in small]
    assert order == [i["utt"] for i in ev.take_by_hash("x", items, None)]


def test_take_per_session_gives_each_session_an_equal_share():
    items = [{"utt": f"{s}-{i}", "dur": 1.0, "session": s} for s in "abcd" for i in range(30)]
    out = ev.take_per_session("x", items, 20.0)
    per = {s: sum(1 for i in out if i["session"] == s) for s in "abcd"}
    assert per == {"a": 5, "b": 5, "c": 5, "d": 5}


def test_split_sessions_pools_are_disjoint_and_cover_everything():
    sessions = [f"R{i:04d}" for i in range(20)]
    long_, near, far = ev.split_sessions("alimeeting", sessions, 2)
    assert len(long_) == 2 and len(near) == 9 and len(far) == 9
    assert not (set(long_) & set(near)) and not (set(near) & set(far)) and not (set(long_) & set(far))
    assert set(long_) | set(near) | set(far) == set(sessions)


# --------------------------------------------------------------------------- TextGrid
TG = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 10
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "SPK1"
        xmin = 0
        xmax = 10
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 1.5
            text = ""
        intervals [2]:
            xmin = 1.5
            xmax = 4.0
            text = "今天开会"
        intervals [3]:
            xmin = 4.0
            xmax = 10
            text = "说一下 ""API"" 的事"
    item [2]:
        class = "IntervalTier"
        name = "SPK2"
        xmin = 0
        xmax = 10
        intervals: size = 2
        intervals [1]:
            xmin = 3.0
            xmax = 5.0
            text = "好"
        intervals [2]:
            xmin = 5.0
            xmax = 6.0
            text = "<%>"
'''


def test_parse_textgrid_keeps_labelled_intervals_per_tier():
    tiers = ev.parse_textgrid(TG.replace("\n", "\r\n"))
    assert list(tiers) == ["SPK1", "SPK2"]
    assert tiers["SPK1"] == [(1.5, 4.0, "今天开会"), (4.0, 10.0, '说一下 "API" 的事')]
    assert tiers["SPK2"][0] == (3.0, 5.0, "好")


def test_overlap_ignores_marker_only_intervals():
    tiers = ev.parse_textgrid(TG)
    assert ev.overlap_seconds(tiers, "SPK1", 1.5, 4.0) == pytest.approx(1.0)
    assert ev.overlap_seconds(tiers, "SPK1", 4.0, 10.0) == pytest.approx(1.0)  # "<%>" at 5-6 s is not speech
    assert ev.overlap_seconds(tiers, "SPK2", 3.0, 5.0) == pytest.approx(2.0)


def test_session_reference_is_time_ordered():
    tiers = ev.parse_textgrid(TG)
    assert ev.session_reference(tiers).split(" ")[:3] == ["今天开会", "好", "说一下"]


def test_read_text_any_handles_bom_and_utf16():
    assert ev.read_text_any("好".encode("utf-8-sig")) == "好"
    assert ev.read_text_any("好".encode("utf-16")) == "好"


# --------------------------------------------------------------------------- manifest
def _row(**kw):
    row = {"id": "cs_ascend/test_00000", "subset": "cs_ascend", "source": "ascend", "utt": "test/00000",
           "dur": 1.5, "ref_sha256": ev.ref_sha("好的")}
    row.update(kw)
    return row


def test_load_manifest_reads_rows(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [_row(), _row(id="cs_ascend/x", utt="x")]) + "\n")
    rows = ev.load_manifest(p)
    assert [r["id"] for r in rows] == ["cs_ascend/test_00000", "cs_ascend/x"]
    assert ev.manifest_hours(rows) == {"cs_ascend": pytest.approx(3.0 / 3600)}


@pytest.mark.parametrize("bad, why", [
    ({"ref_sha256": None}, "missing"),
    ({"subset": "nope"}, "unknown"),
    ({"subset": "read_fleurs"}, "does not belong"),
])
def test_load_manifest_rejects_bad_rows(tmp_path, bad, why):
    row = _row(**bad)
    if bad.get("ref_sha256", 1) is None:
        del row["ref_sha256"]
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match=why):
        ev.load_manifest(p)


def test_load_manifest_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(_row()) + "\n" + json.dumps(_row()) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_manifest(p)


def test_committed_manifest_is_valid_and_ids_only():
    """The shipped manifest loads, matches its source list and carries no transcripts."""
    if not ev.MANIFEST.exists():
        pytest.skip("manifest not committed yet")
    rows = ev.load_manifest(ev.MANIFEST)
    assert rows and all("ref" not in r for r in rows)
    meta = json.loads(ev.SOURCES_FILE.read_text())
    assert meta["utterances"] == len(rows)
    for name in {r["source"] for r in rows}:
        assert meta["sources"][name]["licence"] == ev.SOURCES[name]["licence"]
    total_h = sum(r["dur"] for r in rows) / 3600
    assert 10.0 <= total_h <= 15.0


def test_make_id_is_filesystem_safe():
    assert ev.make_id("mtg_ali_far", "R8002_M8002:far:SPK 1:12.340") == "mtg_ali_far/R8002_M8002_far_SPK_1_12.340"


def test_wav_roundtrip_and_cut_are_deterministic(tmp_path):
    pcm = bytes(range(256)) * 125  # 16000 samples = 1 s
    blob = ev.wav_bytes(pcm)
    assert ev.wav_bytes(pcm) == blob and ev.pcm_if_native(blob) == pcm
    p = tmp_path / "a.wav"
    p.write_bytes(blob)
    assert ev.wav_info(p) == pytest.approx(1.0)
    assert ev.cut_pcm(p, 0.25, 0.5) == pcm[8000:16000]
    assert ev.cut_pcm(p, 0.9, 5.0) == pcm[28800:]
