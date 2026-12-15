from unittest.mock import MagicMock

from scripts.backtag_memory import apply_updates, plan_updates, summarize


def _row(**kw):
    base = {"id": "4:abc:1", "labels": ["Memory"], "name": None, "type": None, "title": None,
            "content": None, "user_message": None, "frost_reply": None,
            "observations": None, "tags": None, "search_text": None}
    base.update(kw)
    return base


def test_plan_updates_tags_mcp_memory_nodes():
    rows = [_row(name="IBM", type="Company",
                 observations=["2026-12-07: sent a coding test", "recruiter is Chaithra"])]
    [u] = plan_updates(rows)
    assert u["id"] == "4:abc:1"
    assert "interview" in u["tags"]
    assert "coding test" in u["search_text"] and u["search_text"].endswith(" ".join(u["tags"]))


def test_plan_updates_skips_unchanged_nodes():
    first = plan_updates([_row(content="leetcode dsa")])[0]
    again = plan_updates([_row(content="leetcode dsa", tags=first["tags"],
                               search_text=first["search_text"])])
    assert again == []


def test_plan_updates_keeps_existing_valid_tags():
    [u] = plan_updates([_row(content="leetcode", tags=["decision", "junk"])])
    assert u["tags"] == ["decision", "dsa"]


def test_plan_updates_still_sets_search_text_without_tags():
    [u] = plan_updates([_row(name="Mango", type="Pet")])
    assert u["tags"] == [] and "Mango" in u["search_text"]


def test_apply_updates_batches():
    session = MagicMock()
    updates = [{"id": str(i), "tags": [], "search_text": "x", "label": "Memory", "name": "n"}
               for i in range(5)]
    assert apply_updates(session, updates, batch_size=2) == 5
    assert session.run.call_count == 3
    sent = session.run.call_args_list[0].kwargs["rows"]
    assert sent == [{"id": "0", "tags": [], "search_text": "x"},
                    {"id": "1", "tags": [], "search_text": "x"}]


def test_summarize_reports_counts():
    out = summarize(3, [{"tags": ["dsa"], "label": "Memory", "name": "a"},
                        {"tags": [], "label": "Memory", "name": "b"}])
    assert "Nodes scanned: 3" in out and "dsa=1" in out and "no matching tag: 1" in out
