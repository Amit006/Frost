def test_contains_name():
    from core.prompts import get_system_prompt
    p = get_system_prompt()
    assert "Amit" in p and "Frost" in p


def test_stressed_is_concise():
    from core.prompts import get_system_prompt
    stressed = get_system_prompt("stressed")
    assert "brief" in stressed.lower() or "concise" in stressed.lower() or "short" in stressed.lower()


def test_tools_listed_in_prompt():
    from core.prompts import get_system_prompt
    p = get_system_prompt()
    assert "read_emails" in p and "launch_app" in p and "system_power" in p
