import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from ui.overlay import OrbWidget
from ui.overlay_state import set_state


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.mark.parametrize("state", ["idle", "listening", "thinking", "speaking"])
def test_orb_widget_renders_each_state(app, state):
    set_state(state)
    widget = OrbWidget()
    widget.resize(136, 136)
    widget.show()
    app.processEvents()

    image = widget.grab()

    assert not image.isNull()
    assert image.width() == 136
    assert image.height() == 136
    widget.close()
