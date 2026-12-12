from tools.video_tracker import VideoTracker


def _make_tracker():
    return VideoTracker(db_path=":memory:")


def test_add_and_list_video():
    vt = _make_tracker()
    vt.add_video("vlog_ep1.mp4", status="wip")
    videos = vt.list_videos()
    assert any(v["filename"] == "vlog_ep1.mp4" for v in videos)


def test_update_status():
    vt = _make_tracker()
    vid_id = vt.add_video("reel_01.mp4", status="wip")
    vt.update_status(vid_id, "needs_rendering")
    videos = vt.list_videos(status="needs_rendering")
    assert any(v["id"] == vid_id for v in videos)


def test_list_by_status():
    vt = _make_tracker()
    vt.add_video("done_one.mp4", status="done")
    vt.add_video("wip_one.mp4", status="wip")
    done = vt.list_videos(status="done")
    wip = vt.list_videos(status="wip")
    assert len(done) == 1 and done[0]["filename"] == "done_one.mp4"
    assert len(wip) == 1 and wip[0]["filename"] == "wip_one.mp4"
