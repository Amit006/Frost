from tools.content_tool import ContentTool


def _make_tool():
    return ContentTool(db_path=":memory:")


def test_add_and_list_content():
    ct = _make_tool()
    ct.add_idea(platform="instagram", channel="channel_1", idea="morning routine reel")
    items = ct.list_ideas(platform="instagram")
    assert any(i["idea"] == "morning routine reel" for i in items)


def test_mark_published():
    ct = _make_tool()
    item_id = ct.add_idea(platform="youtube", channel="main", idea="day in my life")
    ct.mark_published(item_id)
    published = ct.list_ideas(platform="youtube", status="published")
    assert any(i["id"] == item_id for i in published)


def test_list_pending_only_by_default():
    ct = _make_tool()
    id1 = ct.add_idea(platform="linkedin", channel="personal", idea="post about AI")
    id2 = ct.add_idea(platform="linkedin", channel="personal", idea="post about startups")
    ct.mark_published(id1)
    pending = ct.list_ideas(platform="linkedin")
    ids = [i["id"] for i in pending]
    assert id1 not in ids
    assert id2 in ids
