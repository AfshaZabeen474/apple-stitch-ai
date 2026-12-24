# Apple Stitch AI

A Streamlit boutique prototype for Apple Cut Piece Center. Upload one to three photos of matching fabric swatches, add optional fabric labels, and select **Style My Fabric**. The app analyzes the swatches, proposes three distinct women's wear outfits, and renders the looks in parallel. Each card explains the styling and where each fabric goes. If an individual render fails, its styling card still appears.

## Run locally (Windows PowerShell)

From the project directory, with Python 3.11 or newer:

```powershell
py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to a key from [Google AI Studio](https://aistudio.google.com/apikey); Google Gemini does both the styling and the images. Optionally set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (a Workers AI token) as a backup image service, and `POLLINATIONS_API_KEY` (from [enter.pollinations.ai](https://enter.pollinations.ai)) for higher limits on the final free backup. Then start the app:

`powershell
& .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The Streamlit entry point is `streamlit_app.py` at the repository root; it imports and runs `app.main.main()`. Open the localhost URL printed by Streamlit.

### Deploy to Streamlit Community Cloud

Set **Main file path** to `streamlit_app.py` and choose Python 3.11 or newer. Existing deployments that still point at `app/main.py` also work: when it is run directly, it adds the repository root to `sys.path` before importing `app`. Under **Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "AIza..."        # required for realistic looks
CLOUDFLARE_ACCOUNT_ID = "..."     # optional backup image service
CLOUDFLARE_API_TOKEN = "..."      # optional, with Workers AI permission
POLLINATIONS_API_KEY = "sk_..."   # optional
```

The app reads these from Streamlit secrets first, then from environment variables or the local `.env` file, and strips stray spaces and quotes. At startup it logs only whether each key is set (`GEMINI_API_KEY=True`), never the value. Without `GEMINI_API_KEY`, the app shows a notice, uses the house designs below, and renders with the backup services. To change models, set `GEMINI_IMAGE_MODEL` (default `gemini-2.5-flash-image`) or `GEMINI_TEXT_MODEL` (default `gemini-2.5-flash`); check the current model list in AI Studio if a name is rejected.

Each submission makes one styling call and three image calls:

- **Styling:** one `gemini-2.5-flash` call in JSON mode (`response_mime_type="application/json"`). It receives the request `Fabrics: fabric_1 = …; fabric_2 = …. Their photos follow in the same order. Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format. Return EXACTLY 3 concepts in a JSON object with key 'concepts'.` followed by each swatch photo, resized to at most 768 px and sent as a JPEG. Labels are cut to 60 characters. The app accepts the list under `concepts`, `outfits`, or `looks`, or a bare list, and checks each concept on its own, dropping any that is incomplete or doesn't place every fabric. It keeps the first three valid concepts and fills any missing slots with the house designs below, logging how many concepts were received.
- **Offline fallback:** if styling fails for any reason (quota, bad request, timeout, no key, or no valid concepts at all), the app uses three built-in house designs instead: an A-Line Embroidered Kurti Suit, a Festive Anarkali with Draped Dupatta, and a Contemporary Indo-Western Coord Set. Images are still generated.
- **Images:** every look is rendered at the same time, trying each provider in turn and captioning the image with the one that succeeded (`gemini`, `cloudflare`, or `pollinations`):
  1. **Gemini** (`gemini-2.5-flash-image`, 3:4 portrait): the prompt "Photorealistic full-length fashion catalogue photo of a real Indian woman wearing a stitched {style name}. Use the attached fabric photos exactly: fabric 1 = …, fabric 2 = …. Keep the real print, colour, border and texture of each fabric. …" followed by each swatch photo as a PIL image resized to at most 768 px. The first image in the reply is used. On HTTP 429 (quota), the app waits 5 seconds and retries once.
  2. **Cloudflare Workers AI** (only when both Cloudflare keys are set): FLUX.1-schnell with a text-only catalog prompt built from the outfit description and fabric placement.
  3. **Pollinations.ai**: `https://image.pollinations.ai/prompt/{prompt}?width=832&height=1216&model=flux&nologo=true`, retried with backoff when busy (HTTP 402, 429, or 5xx, or a network error), up to four attempts.

  Each provider failure is logged with the exception type, any HTTP status, and the first 300 characters of the message. If every provider fails, that look's card shows the error; the other looks still appear.

Keys are sent only in request headers, never in a URL.

## What leaves the app

The app accepts JPEG, PNG, and WebP still photos (up to 10 MB and 24 megapixels each) and resizes them locally. Your swatch photos (resized to 768 px, metadata removed) and labels are sent to Google Gemini for styling and rendering, subject to the Gemini API terms for your key. The Cloudflare and Pollinations backups receive only the text outfit description and fabric placement, so their looks follow the described colors and materials rather than the exact print. The app does not save generated previews to disk. This prototype is intended for local use and does not include sign-in.

Use well-lit, flat close-ups that show the print and any border, and add labels that name the material, since Gemini treats labels as the authority on material. Outputs are design illustrations, not color proofs or cutting plans.

## Shop swatch library and sharing

Each fabric tile also has a **shop roll** picker with 10 preset fabrics, including velvet, organza, Banarasi, Katan, georgette, chikankari, bandhani, block print, net, and sequin chiffon. Its photos live in `static/sample_fabrics/`. The **Quick demo combinations** buttons fill the tiles with a ready-made pairing in one click. An uploaded photo always overrides the roll in that tile, and a roll's description is used as its label unless you type one.

The bundled swatches are illustrative, generated by `python -m scripts.make_sample_fabrics`. For realistic results, replace each file with a real photo of the matching roll, keeping the same name. Edit names and labels in `app/utils/swatch_library.py`.

Every rendered look has a **Save for WhatsApp** button. It downloads a 1080×1350 JPEG card showing the look, the fabric swatches used, and the style name.

## Validate

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use synthetic swatches and a mocked Gemini client and HTTP services; no key, network, or charges are required. They confirm that styling is one Gemini JSON-mode call carrying the request text and photos of at most 768 px; that stylist replies are accepted under `concepts`, `outfits`, `looks`, or a bare list and topped up or trimmed to three; that looks render concurrently with Gemini at 3:4 using the catalogue prompt and the swatch photos as PIL images of at most 768 px; that a 429 is retried once after 5 seconds; that failures fall back per look to Cloudflare and then Pollinations; that busy Pollinations responses are retried; that a network error fails only its own look; that styling failures fall back to the house designs; that keys are cleaned and never logged; that a missing `GEMINI_API_KEY` shows a notice but still generates; and that the preset library and share card work. For a live check, upload two contrasting swatches with labels and confirm that each look reproduces the prints, places both fabrics sensibly, and the silhouettes are visibly distinct.