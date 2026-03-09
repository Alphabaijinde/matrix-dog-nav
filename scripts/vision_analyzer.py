import os
import cv2
import base64
import json
import anthropic


class VisionAnalyzer:
    def __init__(self, config_path):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = "claude-haiku-4-5-20251001"

    def _encode_image(self, image):
        _, buffer = cv2.imencode(".jpg", image)
        return base64.b64encode(buffer).decode("utf-8")

    def locate_target(self, image, target_description):
        """
        Uses Claude vision to locate the target in the image.
        Returns bounding box [x_min, y_min, x_max, y_max] normalized (0-1)
        or None if not found.
        """
        base64_image = self._encode_image(image)

        prompt = f"""Find the "{target_description}" in the image.
If found, return its bounding box as normalized coordinates (0.0=top-left, 1.0=bottom-right).
Return ONLY a JSON object, no other text:
{{"found": true, "box": [x_min, y_min, x_max, y_max]}}
If not found:
{{"found": false}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=150,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64_image,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            result = json.loads(text)

            if result.get("found") and "box" in result:
                return result["box"]
            return None

        except Exception as e:
            print(f"Vision API error: {e}")
            return None
