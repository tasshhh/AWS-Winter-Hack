import logging

# httpx logs every request URL at INFO, and the OpenWeather URL carries the API key. Keep these quiet in every
# entry point (Lambda sets the root logger to INFO).
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)
