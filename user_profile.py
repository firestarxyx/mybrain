import json
from pathlib import Path

_PROFILE_PATH = Path("user_profile.json")

def load_user_profile():
    if not _PROFILE_PATH.exists():
        raise RuntimeError(
            "user_profile.json not found. Please create it to configure user identity."
        )

    with open(_PROFILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


USER_PROFILE = load_user_profile()
