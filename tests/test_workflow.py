import asyncio
import json
import os
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest import mock

import httpx
from openai import AsyncOpenAI
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import config
from app.schemas import Concept, Fabric, PipelineError, RenderedConcept
from app.services.generator import MAX_PROMPT_CHARS, build_prompt
from app.services.pipeline import create_looks
from app.utils.image_helpers import prepare_swatch
from app.utils.share_card import build_share_card
from app.utils.swatch_library import PRESETS

ENTRY = str(Path(__file__).resolve().parents[1] / "app" / "main.py")


def swatch(color: str, size: tuple[int, int] = (32, 24)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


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
    async def run_workflow(self, *, pollinations_key: str, bad_mapping: bool = False):
        fabrics = [
            Fabric(id="fabric_1", image_data=prepare_swatch(swatch("blue")), user_hint="Velvet"),
            Fabric(id="fabric_2", image_data=prepare_swatch(swatch("gold"))),
        ]
        observations = {"fabrics": [
            {
                "id": fabric.id,
                "colors": [color],
                "motifs": "Solid",
                "borders": "Not visible",
                "pattern": "Solid",
                "texture": "Smooth",
                "material_and_drape": material,
            }
            for fabric, color, material in zip(fabrics, ["blue", "gold"], ["Velvet", "Unknown"])
        ]}
        first_mapping = [
            {"fabric_id": "fabric_1", "garment_parts": "Bodice"},
            {"fabric_id": "fabric_1" if bad_mapping else "fabric_2", "garment_parts": "Dupatta"},
        ]
        drafts = {"concepts": [
            {
                "style_name": name,
                "category": category,
                "fabric_mapping": mapping,
                "why_it_works": "The swatches contrast in tone.",
                "image_prompt": f"Studio portrait of the {name}.",
            }
            for name, category, mapping in (
                ("A-line Anarkali", "Ethnic", first_mapping),
                ("Column Gown", "Contemporary", [
                    {"fabric_id": "fabric_1", "garment_parts": "Skirt"},
                    {"fabric_id": "fabric_2", "garment_parts": "Sleeves"},
                ]),
            )
        ]}
        render_count = 0
        both_started = asyncio.Event()
        rendered_photo = swatch("blue")

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal render_count
            body = await request.aread()
            if request.url.host == "text.pollinations.ai":
                self.assertEqual(request.url.path, "/openai/v1/chat/completions")
                self.assertEqual(request.headers["authorization"], f"Bearer {pollinations_key}")
                payload = json.loads(body)
                self.assertEqual(payload["model"], "openai")
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                system, user = payload["messages"]
                if '"FabricAnalysis"' in system["content"]:
                    content = user["content"]
                    self.assertEqual(len(content), 4)
                    for index, fabric in enumerate(fabrics):
                        self.assertEqual(json.loads(content[index * 2]["text"]), {
                            "id": fabric.id, "user_hint": fabric.user_hint,
                        })
                        self.assertEqual(content[index * 2 + 1]["image_url"]["url"], fabric.image_data)
                    return chat_response(observations)

                self.assertIn('"StylistDrafts"', system["content"])
                self.assertEqual(json.loads(user["content"]), {
                    "observations": observations["fabrics"],
                    "shopkeeper_hints": {"fabric_1": "Velvet", "fabric_2": ""},
                })
                return chat_response(drafts)

            self.assertFalse(bad_mapping, "Invalid placement must stop before rendering.")
            prefix = "/prompt/"
            self.assertEqual(request.url.host, "image.pollinations.ai")
            self.assertTrue(request.url.path.startswith(prefix))
            self.assertEqual(dict(request.url.params), {
                "width": "1024", "height": "1280", "model": "flux", "nologo": "true",
            })
            self.assertEqual(request.headers.get("authorization"), f"Bearer {pollinations_key}")
            self.assertNotIn(pollinations_key, str(request.url))
            prompt = request.url.path[len(prefix):]

            render_count += 1
            if render_count == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=5)

            if "Column Gown" in prompt:
                self.assertIn("Fabric placement: Velvet: Skirt; fabric 2: Sleeves.", prompt)
                return httpx.Response(402, json={"error": "Test rate limit"})
            self.assertIn("Fabric placement: Velvet: Bodice; fabric 2: Dupatta.", prompt)
            return httpx.Response(200, content=rendered_photo, headers={"content-type": "image/png"})

        settings = config.Settings(pollinations_key, "openai", "flux")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http, \
                AsyncOpenAI(
                    base_url=config.TEXT_BASE_URL, api_key=pollinations_key, http_client=http, max_retries=0
                ) as client:
            return await create_looks(client, http, settings, fabrics)

    async def test_parallel_renders_preserve_placement_and_partial_success(self):
        with self.assertLogs("app.services.generator", "WARNING"):
            looks = await self.run_workflow(pollinations_key="sk_test")
        self.assertEqual([look.concept.style_name for look in looks], ["A-line Anarkali", "Column Gown"])
        self.assertEqual(looks[0].concept.fabric_mapping, {"fabric_1": "Bodice", "fabric_2": "Dupatta"})
        self.assertEqual(looks[0].image, swatch("blue"))
        self.assertIsNone(looks[1].image)
        self.assertIn("busy or out of credits", looks[1].error or "")

    def test_long_prompt_is_trimmed_but_keeps_placement(self):
        concept = Concept(
            style_name="Gown", category="Contemporary", fabric_mapping={"fabric_1": "Skirt"},
            why_it_works="Drape.", image_prompt="velvet " * 600,
        )
        prompt = build_prompt(concept, [Fabric(id="fabric_1", image_data="", user_hint="Velvet")])
        self.assertLessEqual(len(prompt), MAX_PROMPT_CHARS)
        self.assertIn("Fabric placement: Velvet: Skirt.", prompt)

    async def test_duplicate_fabric_in_mapping_stops_before_rendering(self):
        with self.assertRaisesRegex(PipelineError, "exactly once"):
            await self.run_workflow(bad_mapping=True, pollinations_key="sk_test")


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
            swatch("blue", (1024, 1536)), "A very long royal velvet Anarkali name " * 3, "Ethnic Festive",
            [(f"Fabric {i} (Gold zari organza)", swatch(c, (400, 300))) for i, c in enumerate(("blue", "gold", "red"), 1)],
        )
        with Image.open(BytesIO(card)) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (1080, 1350)))

    def test_api_key_prefers_secrets_then_environment(self):
        no_secrets_file = mock.Mock(get=mock.Mock(side_effect=FileNotFoundError))
        cases = (
            ({"POLLINATIONS_API_KEY": " sk-cloud "}, "sk-env", "sk-cloud"),
            (no_secrets_file, "sk-env", "sk-env"),
            (no_secrets_file, None, None),
        )
        for secrets, env_key, expected in cases:
            with self.subTest(expected=expected), mock.patch.dict(os.environ), \
                    mock.patch.object(config.st, "secrets", secrets), \
                    mock.patch.object(config, "load_dotenv"):
                os.environ.pop("POLLINATIONS_API_KEY", None)
                if env_key:
                    os.environ["POLLINATIONS_API_KEY"] = env_key
                self.assertEqual(config.load_config().pollinations_api_key, expected)
                self.assertEqual(os.environ.get("POLLINATIONS_API_KEY"), expected)

    def test_missing_pollinations_key_blocks_generation(self):
        with mock.patch.dict(os.environ, {"POLLINATIONS_API_KEY": ""}), \
                mock.patch.object(config, "load_dotenv"), \
                mock.patch("app.services.pipeline.create_looks") as create_looks_mock:
            app = AppTest.from_file(ENTRY, default_timeout=30).run()
            app.button[0].click().run()
            app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual([e.value for e in app.error], [config.MISSING_KEY_MESSAGE])
        create_looks_mock.assert_not_called()

    def test_demo_combo_submits_presets_and_offers_share_card(self):
        async def fake_create_looks(client, http, settings, fabrics):
            self.assertEqual([f.user_hint for f in fabrics], [PRESETS[0].hint, PRESETS[1].hint])
            concept = Concept(
                style_name="Velvet Anarkali", category="Ethnic",
                fabric_mapping={"fabric_1": "Body", "fabric_2": "Dupatta"},
                why_it_works="Contrast.", image_prompt="Studio photo.",
            )
            return [
                RenderedConcept(concept, swatch("blue", (64, 96))),
                RenderedConcept(concept.model_copy(update={"style_name": "Gown"}), None, "Render failed."),
            ]

        with mock.patch.dict(os.environ, {"POLLINATIONS_API_KEY": "test-key"}), \
                mock.patch("app.services.pipeline.create_looks", fake_create_looks):
            app = AppTest.from_file(ENTRY, default_timeout=30).run()
            app.button[0].click().run()
            self.assertEqual(app.selectbox[0].value, PRESETS[0].slug)
            self.assertEqual(app.selectbox[1].value, PRESETS[1].slug)
            app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual([s.value for s in app.subheader][-2:], ["Velvet Anarkali", "Gown"])
        self.assertEqual(app.warning[0].value, "Render failed.")
        self.assertEqual(len(app.get("download_button")), 1)
