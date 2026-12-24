import asyncio
import json
import os
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import httpx
from huggingface_hub.errors import HfHubHTTPError
from openai import AsyncOpenAI
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import config
from app.schemas import Concept, Fabric, RenderedConcept
from app.services.generator import HF_MODEL, MAX_PROMPT_CHARS, build_prompt, render_concepts
from app.services.pipeline import create_looks
from app.services.stylist import style_fabrics
from app.utils.image_helpers import prepare_swatch
from app.utils.share_card import build_share_card
from app.utils.swatch_library import PRESETS

ENTRY = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def swatch(color: str, size: tuple[int, int] = (32, 24)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


async def no_sleep(seconds: float) -> None:
    await asyncio.sleep(0)


def fake_hf_client(text_to_image):
    """Stand-in for huggingface_hub.AsyncInferenceClient whose renders are answered by `text_to_image`."""

    class FakeClient:
        instances: list["FakeClient"] = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            FakeClient.instances.append(self)

        async def text_to_image(self, prompt, **kwargs):
            return await text_to_image(prompt, **kwargs)

        async def close(self):
            self.closed = True

    return FakeClient


def hf_http_error(status: int) -> HfHubHTTPError:
    request = httpx.Request("POST", "https://router.huggingface.co/hf-inference/models/test")
    return HfHubHTTPError(f"{status} Client Error: Unauthorized", response=httpx.Response(status, request=request))


def chat_response(payload: dict) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": "openai",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(payload)},
        }],
    })


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def run_workflow(self, *, pollinations_key: str):
        fabrics = [
            Fabric(id="fabric_1", image_data=prepare_swatch(swatch("blue")), user_hint="Velvet"),
            Fabric(id="fabric_2", image_data=prepare_swatch(swatch("gold"))),
        ]
        first_mapping = [
            {"fabric_id": "fabric_1", "garment_parts": "Bodice"},
            {"fabric_id": "fabric_2", "garment_parts": "Dupatta"},
        ]
        drafts = {"concepts": [
            {
                "style_name": name,
                "category": category,
                "fabric_mapping": mapping,
                "why_it_works": "The swatches contrast in tone.",
                "image_prompt": f"a {name} in velvet.",
            }
            for name, category, mapping in (
                ("A-line Anarkali", "Ethnic", first_mapping),
                ("Column Gown", "Contemporary", [
                    {"fabric_id": "fabric_1", "garment_parts": "Skirt"},
                    {"fabric_id": "fabric_2", "garment_parts": "Sleeves"},
                ]),
            )
        ]}
        text_calls = 0
        hf_calls = 0
        all_started = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal text_calls
            body = await request.aread()
            if request.url.host == "text.pollinations.ai":
                text_calls += 1
                self.assertEqual(request.url.path, "/openai/v1/chat/completions")
                self.assertEqual(request.headers["authorization"], f"Bearer {pollinations_key}")
                self.assertNotIn(b"base64", body)
                payload = json.loads(body)
                self.assertEqual(payload["model"], "openai")
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                system, user = payload["messages"]
                self.assertIn('"StylistDrafts"', system["content"])
                self.assertEqual(
                    user["content"],
                    "Fabrics: fabric_1 = Velvet (royal blue); fabric_2 = unlabeled (mustard yellow). "
                    "Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format. "
                    "Return EXACTLY 3 concepts in a JSON object with key 'concepts'.",
                )
                return chat_response(drafts)

            self.assertEqual(request.url.host, "image.pollinations.ai")
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.headers["authorization"], f"Bearer {pollinations_key}")
            self.assertEqual(
                (request.url.params["width"], request.url.params["height"], request.url.params["model"],
                 request.url.params["nologo"]),
                ("832", "1216", "flux", "true"),
            )
            self.assertIn("Column Gown", unquote(request.url.path))
            return httpx.Response(429, json={"error": "Test rate limit"})

        async def text_to_image(prompt, *, model, width, height):
            nonlocal hf_calls
            self.assertEqual((model, width, height), (HF_MODEL, 832, 1216))
            self.assertTrue(prompt.startswith("Editorial catalog photograph of an Indian woman wearing a"))
            self.assertTrue(prompt.endswith("85mm lens, photorealistic, 8k resolution."))
            hf_calls += 1
            if hf_calls == 3:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=5)

            if "Column Gown" in prompt:
                self.assertIn("fabric placement: Velvet: Skirt; fabric 2: Sleeves;", prompt)
                raise hf_http_error(401)
            if "A-line Anarkali" in prompt:
                self.assertIn("fabric placement: Velvet: Bodice; fabric 2: Dupatta;", prompt)
            return Image.new("RGB", (64, 96), "blue")

        client_class = fake_hf_client(text_to_image)
        settings = config.Settings(pollinations_key, "hf_test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http, \
                AsyncOpenAI(
                    base_url=config.TEXT_BASE_URL, api_key=pollinations_key, http_client=http, max_retries=0
                ) as client:
            with mock.patch("app.services.generator._sleep", no_sleep), \
                    mock.patch("app.services.generator.AsyncInferenceClient", client_class):
                looks = await create_looks(client, http, settings, fabrics)
        self.assertEqual(text_calls, 1)
        (hf_client,) = client_class.instances
        self.assertEqual(hf_client.kwargs["provider"], "auto")
        self.assertEqual(hf_client.kwargs["api_key"], "hf_test")
        self.assertTrue(hf_client.closed)
        return looks

    async def test_parallel_renders_fall_back_to_pollinations_per_look(self):
        with self.assertLogs("app.services.generator", "WARNING") as logs:
            looks = await self.run_workflow(pollinations_key="sk_test")
        # Two stylist concepts come back, so the third look is filled from the house concepts.
        self.assertEqual(
            [look.concept.style_name for look in looks],
            ["A-line Anarkali", "Column Gown", "A-Line Embroidered Kurti Suit"],
        )
        self.assertEqual(looks[0].concept.fabric_mapping, {"fabric_1": "Bodice", "fabric_2": "Dupatta"})
        self.assertIsInstance(looks[0].image, Image.Image)
        self.assertEqual(looks[0].image.convert("RGB").getpixel((0, 0)), (0, 0, 255))
        self.assertEqual([look.provider for look in looks], ["huggingface", None, "huggingface"])
        self.assertIsNone(looks[1].image)
        self.assertIn("busy", looks[1].error or "")
        self.assertTrue(any("HfHubHTTPError (HTTP 401): 401 Client Error" in line for line in logs.output))

    async def test_stylist_accepts_alternate_shapes_and_tops_up_to_three(self):
        fabrics = [Fabric(id="fabric_1", image_data="", user_hint="Velvet")]

        def concept(name: str) -> dict:
            return {
                "style_name": name, "category": "Ethnic", "why_it_works": "Drape.", "image_prompt": f"a {name}",
                "fabric_mapping": [{"fabric_id": "fabric_1", "garment_parts": "Kurta"}],
            }

        broken = {**concept("Broken"), "fabric_mapping": [{"fabric_id": "fabric_1", "garament_parts": "Kurta"}]}
        house = ["A-Line Embroidered Kurti Suit", "Festive Anarkali with Draped Dupatta"]
        for case, reply, expected in (
            ("bare list, one valid", [concept("Sharara"), broken], ["Sharara", *house]),
            ("outfits key, four", {"outfits": [concept(n) for n in "ABCD"]}, ["A", "B", "C"]),
            ("looks key, two", {"looks": [concept("Gharara"), concept("Lehenga")]}, ["Gharara", "Lehenga", house[0]]),
        ):
            async def handler(request: httpx.Request) -> httpx.Response:
                response = chat_response({})
                body = response.json()
                body["choices"][0]["message"]["content"] = json.dumps(reply)
                return httpx.Response(200, json=body)

            with self.subTest(case), self.assertLogs("app.services.stylist", "INFO") as logs:
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http, \
                        AsyncOpenAI(base_url=config.TEXT_BASE_URL, api_key="x", http_client=http) as client:
                    concepts = await style_fabrics(client, "openai", fabrics)
                self.assertEqual([c.style_name for c in concepts], expected)
                self.assertTrue(any("Stylist returned" in line for line in logs.output))

    def test_long_prompt_is_trimmed_but_keeps_placement(self):
        concept = Concept(
            style_name="Gown", category="Contemporary", fabric_mapping={"fabric_1": "Skirt"},
            why_it_works="Drape.", image_prompt="velvet " * 600,
        )
        prompt = build_prompt(concept, [Fabric(id="fabric_1", image_data="", user_hint="Velvet")])
        self.assertLessEqual(len(prompt), MAX_PROMPT_CHARS)
        self.assertIn("fabric placement: Velvet: Skirt;", prompt)
        self.assertTrue(prompt.endswith("8k resolution."))

    async def test_busy_gateway_is_retried_until_every_look_renders(self):
        fabrics = [Fabric(id="fabric_1", image_data="", user_hint="Velvet")]
        concepts = [
            Concept(style_name=f"Look {n}", category="Ethnic", fabric_mapping={"fabric_1": "Kurta"},
                    why_it_works="Drape.", image_prompt=f"look {n}")
            for n in range(3)
        ]
        calls = 0
        delays: list[float] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            self.assertEqual(request.url.host, "image.pollinations.ai")
            self.assertNotIn("authorization", request.headers)
            calls += 1
            if calls in (2, 3):
                return httpx.Response(503, json={"error": "Busy"}, headers={"retry-after": "5"})
            return httpx.Response(200, content=swatch("red"), headers={"content-type": "image/png"})

        async def fake_sleep(seconds: float) -> None:
            delays.append(seconds)
            await asyncio.sleep(0)

        with mock.patch("app.services.generator._sleep", fake_sleep):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                looks = await render_concepts(http, fabrics, concepts, hf_token=None)
        self.assertEqual([look.error for look in looks], [None, None, None])
        self.assertTrue(all(look.image.convert("RGB").getpixel((0, 0)) == (255, 0, 0) for look in looks))
        self.assertEqual(calls, 5)
        self.assertEqual(delays, [5.0, 5.0])

    async def test_network_error_fails_only_that_look(self):
        fabrics = [Fabric(id="fabric_1", image_data="", user_hint="Velvet")]
        concepts = [
            Concept(style_name=name, category="Ethnic", fabric_mapping={"fabric_1": "Kurta"},
                    why_it_works="Drape.", image_prompt=name)
            for name in ("Good look", "Broken look")
        ]

        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.host, "image.pollinations.ai")
            if "Broken" in str(request.url):
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(200, content=swatch("red"), headers={"content-type": "image/png"})

        async def text_to_image(prompt, **kwargs):
            raise RuntimeError("No Inference Provider available for model " + "x" * 500)

        with mock.patch("app.services.generator._sleep", no_sleep), \
                mock.patch("app.services.generator.AsyncInferenceClient", fake_hf_client(text_to_image)), \
                self.assertLogs("app.services.generator") as logs:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                good, broken = await render_concepts(http, fabrics, concepts, hf_token="hf_test")
        self.assertIsInstance(good.image, Image.Image)
        self.assertEqual(good.provider, "pollinations")
        self.assertIsNone(broken.image)
        self.assertEqual(broken.error, "The image service could not render this look.")
        hf_failures = [line for line in logs.output if "Hugging Face render" in line]
        self.assertEqual(len(hf_failures), 2)
        self.assertIn("RuntimeError: No Inference Provider available", hf_failures[0])
        self.assertNotIn("x" * 300, hf_failures[0])

    async def test_text_failures_fall_back_to_house_concepts(self):
        fabrics = [
            Fabric(id="fabric_1", image_data=prepare_swatch(swatch((200, 30, 40))), user_hint="Katan Silk"),
            Fabric(id="fabric_2", image_data=prepare_swatch(swatch((205, 165, 60)))),
        ]
        invalid_drafts = {"concepts": [{
            "style_name": "Gown", "category": "Contemporary", "why_it_works": "x", "image_prompt": "x",
            "fabric_mapping": [{"fabric_id": "fabric_1", "garment_parts": "Bodice"}],
        }] * 2}
        for case, text_reply in (
            ("payload too large", httpx.Response(413, json={"error": "Request too large"})),
            ("invalid stylist reply", chat_response(invalid_drafts)),
        ):
            prompts = []

            async def handler(request: httpx.Request) -> httpx.Response:
                if request.url.host == "text.pollinations.ai":
                    return text_reply
                prompts.append(unquote(request.url.path))
                return httpx.Response(200, content=swatch("blue"), headers={"content-type": "image/png"})

            with self.subTest(case), self.assertLogs("app.services.pipeline", "WARNING"):
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http, \
                        AsyncOpenAI(
                            base_url=config.TEXT_BASE_URL, api_key="sk_test", http_client=http, max_retries=0
                        ) as client:
                    looks = await create_looks(client, http, config.Settings("sk_test"), fabrics)
                self.assertEqual([look.concept.style_name for look in looks], [
                    "A-Line Embroidered Kurti Suit",
                    "Festive Anarkali with Draped Dupatta",
                    "Contemporary Indo-Western Coord Set",
                ])
                self.assertTrue(all(look.image.convert("RGB").getpixel((0, 0)) == (0, 0, 255) for look in looks))
                for look in looks:
                    self.assertEqual(sorted(look.concept.fabric_mapping), ["fabric_1", "fabric_2"])
                self.assertEqual(len(prompts), 3)
                self.assertTrue(all("red Katan Silk" in p and "gold fabric" in p for p in prompts))

class UploadAndDisplayTest(unittest.TestCase):
    def test_resizes_swatch_and_removes_metadata(self):
        buffer = BytesIO()
        image = Image.new("RGB", (1920, 960), "blue")
        exif = Image.Exif()
        exif[305] = "test metadata"
        image.save(buffer, format="JPEG", exif=exif)
        data_url = prepare_swatch(buffer.getvalue())
        with Image.open(BytesIO(b64decode(data_url.split(",", 1)[1]))) as prepared:
            self.assertEqual(prepared.size, (1536, 768))
            self.assertNotIn(305, prepared.getexif())

    def test_invalid_photo_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "readable JPEG"):
            prepare_swatch(b"not an image")

    def test_storefront_rejects_empty_submission(self):
        app = AppTest.from_file(ENTRY).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("file_uploader")), 3)
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.warning[0].value, "Add at least one fabric photo to get started.")

    def test_preset_library_swatches_are_usable(self):
        self.assertEqual(len(PRESETS), 10)
        for preset in PRESETS:
            self.assertTrue(prepare_swatch(preset.path.read_bytes()).startswith("data:image/jpeg"))

    def test_share_card_is_whatsapp_sized(self):
        card = build_share_card(
            Image.new("RGB", (832, 1216), "blue"), "A very long royal velvet Anarkali name " * 3, "Ethnic Festive",
            [(f"Fabric {i} (Gold zari organza)", swatch(c, (400, 300))) for i, c in enumerate(("blue", "gold", "red"), 1)],
        )
        with Image.open(BytesIO(card)) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (1080, 1350)))

    def test_api_keys_prefer_secrets_then_environment(self):
        no_secrets_file = mock.Mock(get=mock.Mock(side_effect=FileNotFoundError))
        cases = (
            ({"HF_TOKEN": " hf-cloud "}, "hf-env", "hf-cloud"),
            (no_secrets_file, "hf-env", "hf-env"),
            (no_secrets_file, None, None),
        )
        for secrets, env_key, expected in cases:
            with self.subTest(expected=expected), mock.patch.dict(os.environ), \
                    mock.patch.object(config.st, "secrets", secrets), \
                    mock.patch.object(config, "load_dotenv"):
                os.environ.pop("HF_TOKEN", None)
                os.environ["POLLINATIONS_API_KEY"] = "sk-text"
                if env_key:
                    os.environ["HF_TOKEN"] = env_key
                settings = config.load_config()
                self.assertEqual(settings.hf_token, expected)
                self.assertEqual(os.environ.get("HF_TOKEN"), expected)
                self.assertEqual(settings.api_key, "sk-text")

    def test_missing_hf_token_still_generates_with_notice(self):
        async def fake_create_looks(client, http, settings, fabrics):
            self.assertIsNone(settings.hf_token)
            concept = Concept(
                style_name="Kurti", category="Ethnic", fabric_mapping={"fabric_1": "Body", "fabric_2": "Dupatta"},
                why_it_works="Contrast.", image_prompt="a kurti",
            )
            return [RenderedConcept(concept, Image.new("RGB", (64, 96), "blue"))]

        with mock.patch.dict(os.environ, {"HF_TOKEN": "", "POLLINATIONS_API_KEY": ""}), \
                mock.patch.object(config, "load_dotenv"), \
                mock.patch("app.main.create_looks", fake_create_looks):
            app = AppTest.from_file(ENTRY, default_timeout=30).run()
            app.button[0].click().run()
            app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([i.value for i in app.info], [config.MISSING_KEY_MESSAGE])
        self.assertEqual(app.header[-1].value, "Your outfit concepts")

    def test_demo_combo_submits_presets_and_offers_share_card(self):
        async def fake_create_looks(client, http, settings, fabrics):
            self.assertEqual([f.user_hint for f in fabrics], [PRESETS[0].hint, PRESETS[1].hint])
            concept = Concept(
                style_name="Velvet Anarkali", category="Ethnic",
                fabric_mapping={"fabric_1": "Body", "fabric_2": "Dupatta"},
                why_it_works="Contrast.", image_prompt="Studio photo.",
            )
            return [
                RenderedConcept(concept, Image.new("RGB", (64, 96), "blue"), provider="huggingface"),
                RenderedConcept(concept.model_copy(update={"style_name": "Gown"}), None, "Render failed."),
            ]

        with mock.patch.dict(os.environ, {"HF_TOKEN": "test-token"}), \
                mock.patch("app.main.create_looks", fake_create_looks):
            app = AppTest.from_file(ENTRY, default_timeout=30).run()
            app.button[0].click().run()
            self.assertEqual(app.selectbox[0].value, PRESETS[0].slug)
            self.assertEqual(app.selectbox[1].value, PRESETS[1].slug)
            app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual([s.value for s in app.subheader][-2:], ["Velvet Anarkali", "Gown"])
        self.assertEqual(app.warning[0].value, "Render failed.")
        self.assertIn("Provider: huggingface", [c.value for c in app.caption])
        self.assertEqual(len(app.get("download_button")), 1)
