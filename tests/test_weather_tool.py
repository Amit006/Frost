"""Tests for tools.weather_tool — Open-Meteo weather lookup."""
from unittest.mock import patch, MagicMock
import requests

from tools.weather_tool import WeatherTool


def _mock_response(json_data, status_ok=True):
    resp = MagicMock()
    resp.json.return_value = json_data
    if status_ok:
        resp.raise_for_status.return_value = None
    else:
        resp.raise_for_status.side_effect = requests.RequestException("boom")
    return resp


def test_get_weather_with_named_city():
    wt = WeatherTool()
    geocode_resp = _mock_response({"results": [{"latitude": 12.9, "longitude": 77.6, "name": "Bengaluru"}]})
    forecast_resp = _mock_response({"current": {
        "temperature_2m": 24.5, "relative_humidity_2m": 60,
        "weather_code": 1, "wind_speed_10m": 10.2,
    }})
    with patch("tools.weather_tool.requests.get", side_effect=[geocode_resp, forecast_resp]):
        result = wt.get_weather("Bengaluru")
    assert "Bengaluru" in result
    assert "mostly clear" in result
    assert "24.5" in result


def test_get_weather_auto_detects_location_when_none_given():
    wt = WeatherTool()
    ip_resp = _mock_response({"latitude": 28.6, "longitude": 77.2, "city": "Delhi"})
    forecast_resp = _mock_response({"current": {
        "temperature_2m": 18.0, "relative_humidity_2m": 40,
        "weather_code": 0, "wind_speed_10m": 5.0,
    }})
    with patch("tools.weather_tool.requests.get", side_effect=[ip_resp, forecast_resp]):
        result = wt.get_weather("")
    assert "Delhi" in result
    assert "clear sky" in result


def test_get_weather_falls_back_to_second_ip_geo_provider():
    wt = WeatherTool()
    ip_resp = requests.RequestException("rate limited")
    fallback_resp = _mock_response({"lat": 12.9, "lon": 77.6, "city": "Bengaluru"})
    forecast_resp = _mock_response({"current": {
        "temperature_2m": 25.0, "relative_humidity_2m": 55,
        "weather_code": 2, "wind_speed_10m": 8.0,
    }})
    with patch("tools.weather_tool.requests.get", side_effect=[ip_resp, fallback_resp, forecast_resp]):
        result = wt.get_weather("")
    assert "Bengaluru" in result
    assert "partly cloudy" in result


def test_unknown_city_returns_friendly_message():
    wt = WeatherTool()
    geocode_resp = _mock_response({"results": []})
    with patch("tools.weather_tool.requests.get", return_value=geocode_resp):
        result = wt.get_weather("Nowhereville")
    assert "Couldn't find" in result


def test_request_failure_returns_friendly_message():
    wt = WeatherTool()
    with patch("tools.weather_tool.requests.get", side_effect=requests.RequestException("down")):
        result = wt.get_weather("Bengaluru")
    assert "Couldn't reach" in result
