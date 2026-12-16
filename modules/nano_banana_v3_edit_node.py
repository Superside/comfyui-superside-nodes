"""Nano Banana 3 Edit: google/nano-banana-3/edit.

Same input shape as Nano Banana 2 / 2.1 (up to six reference images, one prompt,
aspect ratio, resolution, thinking level) plus the two NB3 switches the team's
EL All Brands workflow sets: enable_image_search and background. The widget
order matches that workflow, so its saved JSON loads without re-wiring.
"""

import logging

from .nano_banana_v2_edit_node import SupersideNanoBananaV2EditNode

logger = logging.getLogger(__name__)


class SupersideNanoBananaV3EditNode(SupersideNanoBananaV2EditNode):
    """Edit images with Nano Banana 3."""

    ENDPOINT = "google/nano-banana-3/edit"

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        opt = spec["optional"]
        opt["thinking_level"] = (["none", "minimal", "high"], {"default": "high"})
        opt["enable_image_search"] = ("BOOLEAN", {"default": False})
        opt["background"] = (["auto", "opaque", "transparent"], {"default": "auto"})
        return spec

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "description")
    FUNCTION = "generate"
    DISPLAY_NAME = "Nano Banana 3 Edit"
    DESCRIPTION = (
        "Edit images using google/nano-banana-3/edit with up to 6 image "
        "inputs for context-aware image editing."
    )

    def prepare_arguments(self, client, prompt, **kwargs):
        arguments = super().prepare_arguments(client, prompt, **kwargs)
        if kwargs.get("enable_image_search"):
            arguments["enable_image_search"] = True
        background = kwargs.get("background")
        if background and background != "auto":
            arguments["background"] = background
        return arguments

    def generate(self, prompt, api_key, **kwargs):
        try:
            client = self.get_client(api_key)
            arguments = self.prepare_arguments(client, prompt, **kwargs)
            result = self.call_api(client, self.ENDPOINT, arguments)
            images = self.process_images(result)
            return (images[0], result.get("description", ""))
        except Exception as exc:
            logger.error("Nano Banana 3 edit failed: %s", exc)
            raise RuntimeError("Nano Banana 3 edit failed: %s" % exc) from exc
