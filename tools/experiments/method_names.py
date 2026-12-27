from collections.abc import Collection

DISPLAY_NAMES = {
    "RL + AMP": "AMP",
    "RL + Motion Teacher (Ours)": "RL + Motion Guidance",
    "RL + Teacher takeover": "RL + Teacher Takeover",
}
for weight in ("0.1", "0.3"):
    guidance = f"RL + Motion Guidance ({weight})"
    DISPLAY_NAMES[f"RL + Teacher {weight}"] = guidance
    DISPLAY_NAMES[f"Teacher {weight}"] = guidance
    DISPLAY_NAMES[f"Teacher {weight} + heading"] = f"{guidance} + Heading"


def display_name(method: str, peers: Collection[str] = ()) -> str:
    # In the component ablation the full method is shown by its accumulated components.
    if method == "Ours" and "RL + Motion Guidance" in peers:
        return "RL + Motion Guidance + Heading"
    return DISPLAY_NAMES.get(method, method)
