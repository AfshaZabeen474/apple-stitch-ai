import asyncio
import json
import os
import unittest
from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import unquote

import httpx
from google.genai import errors, types
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import config
from app.schemas import Concept, Fabric, RenderedConcept
from app.services.generator import CLOUDFLARE_URL, MAX_PROMPT_CHARS, build_prompt, render_concepts
from app.services.pipeline import create_looks
from app.services.stylist import style_fabrics
from app.utils.image_helpers import prepare_swatch
from app.utils.share_card import build_share_card
from app.utils.swatch_library import PRESETS

ENTRY = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
GEMINI_PROMPT_START = "Photorealistic full-length fashion catalogue photo of a real Indian woman wearing a stitched "


def swatch(color, size: tuple[int, int] = (32, 24)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


async def no_sleep(seconds: float) -> None:
    await asyncio.sleep(0)


class FakeGemini:
    """Stand-in for google.genai.Client whose generate_content calls are answered by `handler`."""

    def __init__(self, handler):
        self.calls: list[tuple[str, list, types.GenerateContentConfig]] = []

        async def generate_content(*, model, contents, config):
            self.calls.append((model, contents, config))
            return await handler(model, contents, config)

        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def gemini_reply(*parts: types.Part, finish_reason: str | None = None) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=list(parts)), finish_reason=finish_reason,
    )])


def text_reply(payload) -> types.GenerateContentResponse:
    return gemini_reply(types.Part(text=json.dumps(payload)))


def image_reply(color) -> types.GenerateContentResponse:
    return gemini_reply(types.Part(text="Here is the look."),
                        types.Part(inline_data=types.Blob(data=swatch(color), mime_type="image/png")))


def gemini_error(code: int) -> errors.APIError:
    error_class = errors.ClientError if code < 500 else errors.ServerError
    return error_class(code, {"error": {"code": code, "message": f"Test error {code}", "status": "TEST"}})


def jpeg_size(part: types.Part) -> tuple[int, int]:
    assert part.inline_data.mime_type == "image/jpeg"
    with Image.open(BytesIO(part.inline_data.data)) as image:
        return image.size


def is_text_call(config: types.GenerateContentConfig) -> bool:
    return config.response_mime_type == "application/json"


def concepts_named(*names: str) -> list[Concept]:
    return [
        Concept(style_name=name, category="Ethnic", fabric_mapping={"fabric_1": "Kurta"},
                why_it_works="Drape.", image_prompt=f"a {name}")
        for name in names
    ]


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_styles_with_photos_and_renders_looks_in_parallel(self):
        fabrics = [
            Fabric(id="fabric_1", image_data=prepare_swatch(swatch("blue", (2000, 1000))), user_hint="Velvet"),
            Fabric(id="fabric_2", image_data=prepare_swatch(swatch("gold", (600, 900)))),
        ]
        drafts = {"concepts": [
            {
                "style_name": name, "category": "Ethnic", "why_it_works": "The swatches contrast in tone.",
                "image_prompt": f"a {name} in velvet.",
                "fabric_mapping": [
                    {"fabric_id": "fabric_1", "garment_parts": first},
                    {"fabric_id": "fabric_2", "garment_parts": second},
                ],
            }
            for name, first, second in (("A-line Anarkali", "Bodice", "Dupatta"), ("Column Gown", "Skirt", "Sleeves"))
        ]}
        started: set[str] = set()
        all_started = asyncio.Event()
        delays: list[float] = []

        async def gemini_handler(model, contents, config):
            if is_text_call(config):
                self.assertEqual(model, "gemini-2.5-flash")
                self.assertIn('"StylistDrafts"', config.system_instruction)
                self.assertEqual(contents[0], (
                    "Fabrics: fabric_1 = Velvet; fabric_2 = unlabeled. Their photos follow in the same order. "
                    "Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format. "
                    "Return EXACTLY 3 concepts in a JSON object with key 'concepts'."
                ))
                self.assertEqual(contents[1], "Photo of fabric_1 (Velvet):")
                self.assertEqual(jpeg_size(contents[2]), (768, 384))
                self.assertEqual(contents[3], "Photo of fabric_2 (unlabeled):")
                self.assertEqual(jpeg_size(contents[4]), (512, 768))
                return text_reply(drafts)

            self.assertEqual(model, "gemini-2.5-flash-image")
            self.assertEqual(config.response_modalities, ["IMAGE"])
            self.assertEqual(config.image_config.aspect_ratio, "3:4")
            prompt, *photos = contents
            self.assertTrue(prompt.startswith(GEMINI_PROMPT_START))
            self.assertIn("Not a painting, not 3D, not a mannequin.", prompt)
            self.assertTrue(all(isinstance(photo, Image.Image) for photo in photos))
            self.assertEqual([photo.size for photo in photos], [(768, 384), (512, 768)])
            name = prompt.removeprefix(GEMINI_PROMPT_START).split(". Use the attached", 1)[0]
            first_attempt = name not in started
            started.add(name)
            if len(started) == 3:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=5)

            if name == "A-line Anarkali":
                self.assertIn("exactly: fabric 1 (Velvet) = Bodice, fabric 2 = Dupatta.", prompt)
                return image_reply("blue")
            if name == "Column Gown":
                raise gemini_error(403)
            self.assertEqual(name, "A-Line Embroidered Kurti Suit")
            if first_attempt:
                raise gemini_error(429)
            return image_reply("red")

        async def http_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), CLOUDFLARE_URL.format(account_id="acct"))
            self.assertEqual(request.headers["authorization"], "Bearer cf_token")
            prompt = json.loads(await request.aread())["prompt"]
            self.assertTrue(prompt.startswith("Editorial catalog photograph of an Indian woman wearing a Column Gown"))
            self.assertIn("fabric placement: Velvet: Skirt; fabric 2: Sleeves;", prompt)
            return httpx.Response(200, json={"result": {"image": b64encode(swatch("green")).decode()}, "success": True})

        async def fake_sleep(seconds: float) -> None:
            delays.append(seconds)
            await asyncio.sleep(0)

        gemini = FakeGemini(gemini_handler)
        settings = config.Settings(api_key="gm_test", cloudflare_account_id="acct", cloudflare_api_token="cf_token")
        with mock.patch("app.services.generator._sleep", fake_sleep), \
                self.assertLogs("app.services.generator", "WARNING") as logs:
            async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as http:
                looks = await create_looks(gemini, http, settings, fabrics)

        self.assertEqual(sum(is_text_call(c) for _, _, c in gemini.calls), 1)
        # Two stylist concepts come back, so the third look is filled from the house concepts.
        self.assertEqual(
            [look.concept.style_name for look in looks],
            ["A-line Anarkali", "Column Gown", "A-Line Embroidered Kurti Suit"],
        )
        self.assertEqual(looks[0].concept.fabric_mapping, {"fabric_1": "Bodice", "fabric_2": "Dupatta"})
        self.assertEqual([look.provider for look in looks], ["gemini", "cloudflare", "gemini"])
        self.assertEqual(
            [look.image.convert("RGB").getpixel((0, 0)) for look in looks], [(0, 0, 255), (0, 128, 0), (255, 0, 0)]
        )
        self.assertEqual(delays, [5.0])
        self.assertTrue(any("'Column Gown' failed with ClientError (HTTP 403)" in line for line in logs.output))

    async def test_gemini_failures_fall_back_through_cloudflare_to_pollinations(self):
        fabrics = [Fabric(id="fabric_1", image_data=prepare_swatch(swatch("blue")), user_hint="Velvet")]
        gemini_calls: dict[str, int] = {}
        delays: list[float] = []
        http_hosts: list[str] = []

        async def gemini_handler(model, contents, config):
            name = contents[0].removeprefix(GEMINI_PROMPT_START).split(". Use the attached", 1)[0]
            gemini_calls[name] = gemini_calls.get(name, 0) + 1
            if name == "Quota look":
                raise gemini_error(429)
            if name == "Down look":
                raise gemini_error(503)
            return gemini_reply(types.Part(text="I can't draw that."), finish_reason="SAFETY")

        async def http_handler(request: httpx.Request) -> httpx.Response:
            http_hosts.append(request.url.host)
            if request.url.host == "api.cloudflare.com":
                return httpx.Response(500, json={"success": False})
            return httpx.Response(200, content=swatch("red"), headers={"content-type": "image/png"})

        async def fake_sleep(seconds: float) -> None:
            delays.append(seconds)

        for cloudflare in (("acct", "cf_token"), None):
            gemini_calls.clear(), delays.clear(), http_hosts.clear()
            with self.subTest(cloudflare=bool(cloudflare)), mock.patch("app.services.generator._sleep", fake_sleep), \
                    self.assertLogs("app.services.generator", "WARNING") as logs:
                async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as http:
                    looks = await render_concepts(
                        http, fabrics, concepts_named("Quota look", "Down look", "Blocked look"),
                        gemini=FakeGemini(gemini_handler), cloudflare=cloudflare,
                    )
                self.assertEqual([look.provider for look in looks], ["pollinations"] * 3)
                # A 429 is retried once after 5 s; other errors go straight to the next provider.
                self.assertEqual(gemini_calls, {"Quota look": 2, "Down look": 1, "Blocked look": 1})
                self.assertEqual(delays, [5.0])
                self.assertEqual(http_hosts.count("api.cloudflare.com"), 3 if cloudflare else 0)
                self.assertEqual(http_hosts.count("image.pollinations.ai"), 3)
                self.assertTrue(any("ServerError (HTTP 503)" in line for line in logs.output))
                self.assertTrue(any("Gemini returned no image (reason: FinishReason.SAFETY)" in line
                                    or "Gemini returned no image (reason: SAFETY)" in line for line in logs.output))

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
            async def handler(model, contents, config, reply=reply):
                return gemini_reply(types.Part(text=f"```json\n{json.dumps(reply)}\n```"))

            with self.subTest(case), self.assertLogs("app.services.stylist", "INFO") as logs:
                concepts = await style_fabrics(FakeGemini(handler), "gemini-2.5-flash", fabrics)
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
                looks = await render_concepts(http, fabrics, concepts_named("Look 0", "Look 1", "Look 2"))
        self.assertEqual([look.error for look in looks], [None, None, None])
        self.assertTrue(all(look.image.convert("RGB").getpixel((0, 0)) == (255, 0, 0) for look in looks))
        self.assertEqual(calls, 5)
        self.assertEqual(delays, [5.0, 5.0])

    async def test_network_error_fails_only_that_look(self):
        fabrics = [Fabric(id="fabric_1", image_data="", user_hint="Velvet")]

        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.host, "image.pollinations.ai")
            if "Broken" in str(request.url):
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(200, content=swatch("red"), headers={"content-type": "image/png"})

        async def gemini_handler(model, contents, config):
            raise RuntimeError("Model not found: " + "x" * 500)

        with mock.patch("app.services.generator._sleep", no_sleep), self.assertLogs("app.services.generator") as logs:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                good, broken = await render_concepts(
                    http, fabrics, concepts_named("Good look", "Broken look"), gemini=FakeGemini(gemini_handler)
                )
        self.assertIsInstance(good.image, Image.Image)
        self.assertEqual(good.provider, "pollinations")
        self.assertIsNone(broken.image)
        self.assertEqual(broken.error, "The image service could not render this look.")
        gemini_failures = [line for line in logs.output if "Gemini render" in line]
        self.assertEqual(len(gemini_failures), 2)
        self.assertIn("RuntimeError: Model not found", gemini_failures[0])
        self.assertNotIn("x" * 300, gemini_failures[0])

    async def test_text_failures_fall_back_to_house_concepts(self):
        fabrics = [
            Fabric(id="fabric_1", image_data=prepare_swatch(swatch((200, 30, 40))), user_hint="Katan Silk"),
            Fabric(id="fabric_2", image_data=prepare_swatch(swatch((205, 165, 60)))),
        ]
        invalid_drafts = {"concepts": [{
            "style_name": "Gown", "category": "Contemporary", "why_it_works": "x", "image_prompt": "x",
            "fabric_mapping": [{"fabric_id": "fabric_1", "garment_parts": "Bodice"}],
        }] * 2}
        for case, text_outcome in (
            ("quota exceeded", gemini_error(429)),
            ("server error", gemini_error(500)),
            ("invalid stylist reply", text_reply(invalid_drafts)),
            ("no API key", None),
        ):
            prompts = []

            async def gemini_handler(model, contents, config, text_outcome=text_outcome):
                if is_text_call(config):
                    if isinstance(text_outcome, Exception):
                        raise text_outcome
                    return text_outcome
                prompts.append(contents[0])
                return image_reply("blue")

            async def http_handler(request: httpx.Request) -> httpx.Response:
                prompts.append(unquote(request.url.path))
                return httpx.Response(200, content=swatch("blue"), headers={"content-type": "image/png"})

            gemini = None if text_outcome is None else FakeGemini(gemini_handler)
            with self.subTest(case), self.assertLogs("app.services.pipeline", "WARNING"):
                async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as http:
                    looks = await create_looks(gemini, http, config.Settings(api_key="gm"), fabrics)
                self.assertEqual([look.concept.style_name for look in looks], [
                    "A-Line Embroidered Kurti Suit",
                    "Festive Anarkali with Draped Dupatta",
                    "Contemporary Indo-Western Coord Set",
                ])
                self.assertTrue(all(look.image.convert("RGB").getpixel((0, 0)) == (0, 0, 255) for look in looks))
                self.assertEqual({look.provider for look in looks}, {"pollinations" if gemini is None else "gemini"})
                for look in looks:
                    self.assertEqual(sorted(look.concept.fabric_mapping), ["fabric_1", "fabric_2"])
                self.assertEqual(len(prompts), 3)
                if gemini is None:
                    self.assertTrue(all("red Katan Silk" in p and "gold fabric" in p for p in prompts))
                else:
                    self.assertTrue(all("fabric 1 (Katan Silk) = " in p and ", fabric 2 = " in p for p in prompts))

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
            ({"GEMINI_API_KEY": ' "gm-cloud" '}, "gm-env", "gm-cloud"),
            (no_secrets_file, " 'gm-env' ", "gm-env"),
            (no_secrets_file, None, None),
        )
        for secrets, env_key, expected in cases:
            with self.subTest(expected=expected), mock.patch.dict(os.environ), \
                    mock.patch.object(config.st, "secrets", secrets), \
                    mock.patch.object(config, "load_dotenv"), \
                    self.assertLogs("app.config", "INFO") as logs:
                for name in config.SECRET_NAMES:
                    os.environ.pop(name, None)
                os.environ["CLOUDFLARE_ACCOUNT_ID"] = "acct"
                if env_key:
                    os.environ["GEMINI_API_KEY"] = env_key
                settings = config.load_config()
                self.assertEqual(settings.api_key, expected)
                self.assertEqual(os.environ.get("GEMINI_API_KEY"), expected)
                self.assertIsNone(settings.cloudflare)
                self.assertTrue(any(f"GEMINI_API_KEY={expected is not None}" in line for line in logs.output))
                self.assertFalse(any("gm-" in line for line in logs.output))

    def test_missing_gemini_key_still_generates_with_notice(self):
        async def fake_create_looks(gemini, http, settings, fabrics):
            self.assertIsNone(gemini)
            self.assertIsNone(settings.api_key)
            concept = Concept(
                style_name="Kurti", category="Ethnic", fabric_mapping={"fabric_1": "Body", "fabric_2": "Dupatta"},
                why_it_works="Contrast.", image_prompt="a kurti",
            )
            return [RenderedConcept(concept, Image.new("RGB", (64, 96), "blue"))]

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "POLLINATIONS_API_KEY": ""}), \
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
                RenderedConcept(concept, Image.new("RGB", (64, 96), "blue"), provider="gemini"),
                RenderedConcept(concept.model_copy(update={"style_name": "Gown"}), None, "Render failed."),
            ]

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
                mock.patch("app.main.create_looks", fake_create_looks):
            app = AppTest.from_file(ENTRY, default_timeout=30).run()
            app.button[0].click().run()
            self.assertEqual(app.selectbox[0].value, PRESETS[0].slug)
            self.assertEqual(app.selectbox[1].value, PRESETS[1].slug)
            app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual([s.value for s in app.subheader][-2:], ["Velvet Anarkali", "Gown"])
        self.assertEqual(app.warning[0].value, "Render failed.")
        self.assertIn("Provider: gemini", [c.value for c in app.caption])
        self.assertEqual(len(app.get("download_button")), 1)
