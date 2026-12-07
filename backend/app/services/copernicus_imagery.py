"""Copernicus Data Space Sentinel-2 previews."""
import base64
import json
import os
from datetime import datetime, timedelta
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE = "https://sh.dataspace.copernicus.eu"
TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
RGB = """//VERSION=3
function setup() {
  return {input: ["B04", "B03", "B02", "dataMask"], output: {bands: 4}};
}
function evaluatePixel(s) {
  return [s.B04 / 0.3, s.B03 / 0.3, s.B02 / 0.3, s.dataMask];
}
"""


def post(url, data, headers):
    with urlopen(Request(url, data=data, headers=headers), timeout=45) as response:
        return response.read()


def preview(bounds, start, end):
    client_id = os.environ["CDSE_CLIENT_ID"]
    secret = os.environ["CDSE_CLIENT_SECRET"]
    credentials = urlencode({
        "grant_type": "client_credentials", "client_id": client_id, "client_secret": secret,
    }).encode()
    token = json.loads(post(TOKEN, credentials, {
        "Content-Type": "application/x-www-form-urlencoded",
    }))["access_token"]
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    query = {
        "bbox": bounds, "collections": ["sentinel-2-l2a"], "limit": 100,
        "datetime": f"{start}T00:00:00Z/{end - timedelta(days=1)}T23:59:59Z",
    }
    catalog = json.loads(post(f"{BASE}/catalog/v1/search", json.dumps(query).encode(), headers))
    scenes = [feature["properties"] for feature in catalog["features"]
              if feature["properties"].get("eo:cloud_cover", 100) <= 30]
    if not scenes:
        return None
    selected = min(scenes, key=lambda scene: scene["eo:cloud_cover"])
    capture = datetime.fromisoformat(selected["datetime"].replace("Z", "+00:00"))
    one_minute = timedelta(minutes=1)
    body = {
        "input": {"bounds": {"bbox": bounds}, "data": [{
            "type": "sentinel-2-l2a",
            "dataFilter": {"timeRange": {
                "from": (capture - one_minute).isoformat(),
                "to": (capture + one_minute).isoformat(),
            }},
        }]},
        "output": {"width": 512, "height": 512, "responses": [
            {"identifier": "default", "format": {"type": "image/png"}},
        ]},
        "evalscript": RGB,
    }
    image = post(f"{BASE}/process/v1", json.dumps(body).encode(), {**headers, "Accept": "image/png"})
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid image from Copernicus.")
    return {
        "source": "Copernicus Data Space · Sentinel-2",
        "capture_date": capture.date().isoformat(),
        "image_url": "data:image/png;base64," + base64.b64encode(image).decode(),
    }
