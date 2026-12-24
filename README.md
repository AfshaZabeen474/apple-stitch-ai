# Apple Stitch AI

A Streamlit boutique prototype for Apple Cut Piece Center. Upload one to three photos of matching fabric swatches, add optional fabric labels, and select **Style My Fabric**. The app analyzes the swatches, proposes two or three distinct women's wear outfits, and renders the looks in parallel. Each card explains the styling and where each fabric goes. If an individual render fails, its styling card still appears.

## Run locally (Windows PowerShell)

From the project directory, with Python 3.11 or newer:

```powershell
py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Optionally set `HF_TOKEN` in `.env` to a [Hugging Face access token](https://huggingface.co/settings/tokens) with permission to call Inference Providers; it renders looks with FLUX.1-schnell. Without it, or if a Hugging Face render fails, the app uses the free Pollinations.ai image service instead. Optionally set `POLLINATIONS_API_KEY` (from [enter.pollinations.ai](https://enter.pollinations.ai)) for higher Pollinations limits. The app needs no OpenAI account. Then start the app:

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app\main.py --server.address 127.0.0.1
```

Open the localhost URL printed by Streamlit.

### Deploy to Streamlit Community Cloud

Set **Main file path** to `app/main.py` and choose Python 3.11 or newer. Under **Settings → Secrets**, add:

```toml
HF_TOKEN = "hf_..."              # optional, recommended
POLLINATIONS_API_KEY = "sk_..."  # optional
```

The app reads `HF_TOKEN` and `POLLINATIONS_API_KEY` from Streamlit secrets first, then from environment variables or the local `.env` file. Without `HF_TOKEN`, the app shows a notice and renders with Pollinations.ai.

Each submission makes one text call to Pollinations.ai and two or three image calls:

- **Fabric summary:** the app reads each swatch's main colors locally and builds a short text summary such as `fabric_1 = Royal blue velvet (navy blue, purple); fabric_2 = Gold zari organza (beige, peach)`. Labels are cut to 60 characters, so the request stays under 500 characters. Swatch photos are never sent to the text API, which is what caused the earlier HTTP 413 (Pollinations' free tier allows 16,000 characters).
- **Styling:** the summary is sent as `Fabrics: … Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format.` to Pollinations' OpenAI-compatible endpoint, `https://text.pollinations.ai/openai/v1`, with the `openai` model. Replies are requested in JSON mode and validated by the app.
- **Offline fallback:** if the text call fails for any reason (request too large, bad request, timeout, rate limit, or an invalid reply), the app uses three built-in house designs instead: an A-Line Embroidered Kurti Suit, a Festive Anarkali with Draped Dupatta, and a Contemporary Indo-Western Coord Set. Their image prompts use the fabric labels and each swatch's dominant color, so images are still generated.
- **Images:** every look is rendered at the same time. Each outfit description is wrapped in a catalog prompt ("Editorial catalog photograph of an Indian woman wearing …, 85mm lens, photorealistic, 8k resolution."). With `HF_TOKEN`, the app sends `{"inputs": prompt}` (plus 832×1216 size and 4 steps) to `https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell` with a 60-second timeout and one retry. If that host can't be reached (it no longer resolves for many networks), the same request goes to Hugging Face's current address, `https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell`. If there is no token, or Hugging Face fails for a look, that look is fetched from `https://image.pollinations.ai/prompt/{prompt}?width=832&height=1216&model=flux&nologo=true`. When Pollinations is busy (HTTP 402, 429, or 5xx, or a network error), the app waits (honoring `Retry-After`) and retries, one look at a time, up to four attempts. A final failure is shown on that look's card; the other looks still appear.

Both keys are sent only as `Authorization: Bearer` headers, never in a URL.

## What leaves the app

The app accepts JPEG, PNG, and WebP still photos (up to 10 MB and 24 megapixels each) and resizes them locally. The photos never leave the app: Pollinations.ai receives only the fabric labels and named colors, and the image services receive only the text outfit description and fabric placement. Because of that, generated looks follow the described colors and materials rather than reproducing the exact print. The app does not save generated previews to disk. This prototype is intended for local use and does not include sign-in.

Use well-lit close-ups and add labels that name the material, color, and any motif or border, since the stylist works from the label and the colors only. Outputs are design illustrations, not color proofs or cutting plans.

## Shop swatch library and sharing

Each fabric tile also has a **shop roll** picker with 10 preset fabrics, including velvet, organza, Banarasi, Katan, georgette, chikankari, bandhani, block print, net, and sequin chiffon. Its photos live in `static/sample_fabrics/`. The **Quick demo combinations** buttons fill the tiles with a ready-made pairing in one click. An uploaded photo always overrides the roll in that tile, and a roll's description is used as its label unless you type one.

The bundled swatches are illustrative, generated by `python -m scripts.make_sample_fabrics`. For realistic results, replace each file with a real photo of the matching roll, keeping the same name. Edit names and labels in `app/utils/swatch_library.py`.

Every rendered look has a **Save for WhatsApp** button. It downloads a 1080×1350 JPEG card showing the look, the fabric swatches used, and the style name.

## Validate

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use synthetic swatches and mocked Pollinations and Hugging Face responses; no key, network, or charges are required. They confirm that styling is a single text-only call (no base64 images) in JSON mode, that renders go to Hugging Face concurrently at 832×1216 with the catalog prompt and fall back to the Pollinations image URL per look, that busy responses are retried until every look renders, that a network error fails only its own look, that fabric placement reaches each image prompt, that a missing `HF_TOKEN` shows a notice but still generates, and that the preset library and share card work. For a live check, upload two contrasting swatches with labels. Confirm that colors are described recognizably, each look assigns both fabrics sensibly, and the silhouettes are visibly distinct.
