from unittest.mock import patch, MagicMock


def _make_tool_with_mock_service():
    mock_service = MagicMock()
    # Fake inbox response
    mock_service.users().messages().list().execute.return_value = {
        "messages": [{"id": "abc123"}]
    }
    mock_service.users().messages().get().execute.return_value = {
        "id": "abc123",
        "snippet": "Hello Amit",
        "payload": {"headers": [
            {"name": "Subject", "value": "Test Subject"},
            {"name": "From", "value": "sender@example.com"},
        ]}
    }

    with patch("tools.email_tool.build", return_value=mock_service), \
         patch("tools.email_tool.Credentials") as mock_creds_cls:
        mock_creds = MagicMock()
        mock_creds.valid = True
        mock_creds_cls.from_authorized_user_file.return_value = mock_creds
        from tools.email_tool import EmailTool
        tool = EmailTool.__new__(EmailTool)
        tool._service = mock_service
    return tool, mock_service


def test_list_inbox_returns_messages():
    tool, service = _make_tool_with_mock_service()
    messages = tool.list_inbox(max_results=1)
    assert len(messages) == 1
    assert messages[0]["id"] == "abc123"
    assert messages[0]["subject"] == "Test Subject"


def test_send_email_calls_service():
    tool, service = _make_tool_with_mock_service()
    service.users().messages().send().execute.return_value = {"id": "sent123"}
    result = tool.send_email("to@example.com", "Hello", "Body text")
    assert result is True


def test_email_tool_graceful_when_no_credentials(tmp_path):
    with patch("tools.email_tool.Path.exists", return_value=False):
        from tools.email_tool import EmailTool
        tool = EmailTool(credentials_path=str(tmp_path / "creds.json"),
                         token_path=str(tmp_path / "token.json"))
    assert tool._service is None
