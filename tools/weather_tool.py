"""Weather lookup via Open-Meteo — no API key required.

Flow:
  1. If a location name is given, geocode it to lat/lon (Open-Meteo geocoding).
  2. If no location is given, auto-detect lat/lon from the machine's public IP
     (ipapi.co — free, no key).
  3. Fetch current conditions for those coordinates (Open-Meteo forecast).
"""
import requests

from core.logging_setup import get_logger

logger = get_logger(__name__)

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_IP_GEO_URL = "https://ipapi.co/json/"
_IP_GEO_FALLBACK_URL = "http://ip-api.com/json/"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT = 5

_WEATHER_CODES = {
    0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "light rain", 63: "moderate rain", 65: "heavy rain",
    71: "light snow", 73: "moderate snow", 75: "heavy snow",
    80: "light rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with light hail", 99: "thunderstorm with heavy hail",
}


class WeatherTool:
    def _geocode_city(self, city: str):
        resp = requests.get(_GEOCODE_URL, params={"name": city, "count": 1}, timeout=_TIMEOUT)
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return None
        top = results[0]
        return top["latitude"], top["longitude"], top.get("name", city)

    def _geolocate_ip(self):
        try:
            resp = requests.get(_IP_GEO_URL, timeout=_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            return data["latitude"], data["longitude"], data.get("city", "your location")
        except (requests.RequestException, KeyError) as exc:
            logger.warning("Primary IP geolocation failed (%s), trying fallback", exc)
            resp = requests.get(_IP_GEO_FALLBACK_URL, timeout=_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            return data["lat"], data["lon"], data.get("city", "your location")

    def _fetch_current(self, lat: float, lon: float):
        resp = requests.get(
            _FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            },
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("current", {})

    def get_weather(self, location: str = "") -> str:
        try:
            if location.strip():
                geo = self._geocode_city(location.strip())
                if geo is None:
                    return f"Couldn't find a location named '{location}'."
                lat, lon, place = geo
            else:
                lat, lon, place = self._geolocate_ip()

            current = self._fetch_current(lat, lon)
            if not current:
                return f"Weather data unavailable for {place}."

            temp = current.get("temperature_2m")
            humidity = current.get("relative_humidity_2m")
            wind = current.get("wind_speed_10m")
            code = current.get("weather_code")
            condition = _WEATHER_CODES.get(code, "unknown conditions")

            return (
                f"{place}: {condition}, {temp}°C, humidity {humidity}%, "
                f"wind {wind} km/h."
            )
        except requests.RequestException as exc:
            logger.error("WeatherTool request failed: %s", exc)
            return "Couldn't reach the weather service right now."
        except Exception as exc:
            logger.error("WeatherTool error: %s", exc)
            return "Something went wrong looking up the weather."
