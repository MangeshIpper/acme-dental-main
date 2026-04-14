"""Debug helper to inspect Calendly event type configuration.

Run:
  uv run python -m src.debug_calendly

It prints the chosen event type and any detectable location configuration.
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv

from src.calendly_client import get_calendly_client_from_env
from src.tools import CalendlyTools


def main() -> None:
    load_dotenv()
    calendly_url = os.getenv("CALENDLY_URL", "https://calendly.com/acme-dental-18")
    client = get_calendly_client_from_env()
    tools = CalendlyTools(client, calendly_url=calendly_url)

    print("Chosen event type:")
    print("  name:", tools.event_type_name)
    print("  uri:", tools.event_type_uri)
    print("  duration_minutes:", tools.duration_minutes)
    print("  detected location kind:", tools.location_kind)
    print("  env override CALENDLY_LOCATION_KIND:", os.getenv("CALENDLY_LOCATION_KIND"))

    uuid = tools.event_type_uri.rstrip("/").rsplit("/", 1)[-1]
    full = client.get_event_type(event_type_uuid=uuid)
    print("\nRaw GET /event_types/{uuid} response (trimmed):")
    # Avoid printing huge blobs; redact token not present anyway.
    print(json.dumps(full, indent=2)[:4000])


if __name__ == "__main__":
    main()
