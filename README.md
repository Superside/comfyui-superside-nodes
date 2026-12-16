# ComfyUI Superside Nodes

Custom ComfyUI nodes wrapping [fal.ai](https://fal.ai) models for image editing, image-to-video, upscaling, vision/language, and region selection - built for Superside production workflows.

[![Watch the installation walkthrough](docs/video_thumbnail.png)](https://youtu.be/wcp9fhMJnXA)

## Install

1. Clone this repo into your ComfyUI `custom_nodes` directory.

   **Windows:**
   ```
   cd ComfyUI_windows_portable\ComfyUI\custom_nodes
   git clone https://github.com/Superside/comfyui-superside-nodes.git
   ```

   **Mac:**
   ```
   cd ComfyUI/custom_nodes
   git clone https://github.com/Superside/comfyui-superside-nodes.git
   ```

2. Install dependencies (into whichever Python environment ComfyUI itself runs on):
   ```
   pip install -r requirements.txt
   ```
3. Restart ComfyUI. All nodes appear under the **Superside** category in the node menu.

## Updating

Pull the latest nodes from your repo folder, then **restart ComfyUI** (new nodes and widget UIs only load on restart):

```
git pull origin main
```

If `git pull` reports local changes, stash them first: `git stash` → `git pull origin main` → `git stash pop`.

### Recent updates

**2026-11-10 - Product sheet pipeline.** Four nodes for any product: Product
Research (photo to a folder of tagged photos and a PRODUCT INFO text), Product
Sheet (one 5000 x 5000 reference sheet, checked against hard gates before it is
returned), Product Sheet (one step), and Product Video Reference (short clips
of the product in use, cut by action). Folder inputs get a browse button.

**2026-11-06 - Reverse Video.** Plays a clip backwards, VIDEO in and VIDEO out,
so frame rate, audio and colour space survive. Audio can be reversed with the
picture, left alone or dropped. Runs locally, no API key.

**2026-11-05 - GPT Image 2.6 Sunburst Edit.** Subclasses the 2.5 node and adds
what 2.6 brings: `reasoning_effort`, `markup_image` (annotations instead of a
mask) and animated GIF output, whose frames come back as an image batch. Same
token prices as 2.5.

**2026-10-30 - 24 video-generation nodes: Wan 3.0, Kling 3 and 4, Seedance 2.5, MiniMax H3.**
Built from a field table generated out of fal's published schemas rather than
one hand-written file per model, so enums, ranges and defaults match fal and
`tools/refresh_video_specs.py` picks up upstream changes. All return native
VIDEO plus the URL. Prices for the 43 endpoints come from fal's own catalogue;
note the MiniMax H3 Max rates are promotional and the discount ends 2026-10-31.

- **Stitch Region: the feather no longer erases a thin mask.** A Gaussian of radius R over a structure a few pixels wide - a spectacle rim, a cable, a strap - spreads it out and drops the mask's peak far below 1: a 24px feather on an 8px rim left it at **0.125**, so the paste was 13% applied and the pasted object came through as a washed-out ghost of whatever lay underneath. The mask is now scaled back up by the lost peak, so the core stays solid while the outer falloff stays soft.
- **The result-text display no longer serialises.** `web/js/show_text.js` saved its read-only display widget into `widgets_values`, which took the slot the next widget added on the Python side would claim - a saved `""` then landed on an INT input and ComfyUI refused to run the node ("an input value has the wrong type"). The display is a view of the last run, so it is marked `serialize = false` and the load-time restore is gone. If you hit that error on a workflow saved earlier, set the affected widget back to its default once and re-save.
- **Florence-2 Smart Region Selector: parity with the retired nb2 selector.** Adds the `glasses` region type (Florence answers the bare noun `eyeglasses` far more reliably than a long description, which comes back with the front rim alone), plus `mask_blur_percent`, `detection_mode` (auto / segmentation / grounding_bbox, with auto preferring a grounding box for a face) and `upload_max_dimension`. These were the settings the working glasses try-on pipeline depended on.
- **Grok v2 Edit: `reference_max_dimension`.** Caps the reference images on upload so they cannot out-resolve the image being edited, without touching image_1.
- **Stitch Region: white-halo decontamination and mask dilation.** Ported from the retired `comfyui-inpaint-cropstitch-nb2` stitch, which had both and the Superside one did not. `decontaminate_edge` (default ON) takes the destination's own colour where the feathered mask is weak, so an editor that returns the object over a white background no longer leaks a bright halo into the seam; `mask_expand_pixels` dilates a too-tight segmentation before feathering.
- **Crop to Region can lock the crop's shape.** New `crop_aspect` (default `region (as detected)`, so nothing changes unless you set it): the crop grows on its short axis until it reaches the chosen ratio, so a small region no longer comes out square from the per-axis `min_size` floor. This ports the per-region hints the retired `comfyui-inpaint-cropstitch-nb2` pack carried - glasses want `16:9` at ~2752 px long side with ~18% context, a face wants `1:1`.
- **New: Crop to Size (anchored).** Force an image to exact pixel dimensions with a choice of anchor (center / top-center / bottom-center / middle-left / middle-right / corners), scaling by one factor first so the output always fills the target and is never distorted. Built for formats the models cannot generate - Grok Imagine has no 4:5, so take its 3:4 and crop 6% of the height with `top` to keep the head.
- **Text Preview now displays on its own.** `SupersideTextPreviewNode` exists so this repo does not depend on the sibling `superside-utility-nodes` package, but it was missing from `web/js/show_text.js`, so the incoming string never rendered on the node - it only worked if that other package happened to be installed. It is registered now.
- **Z-Image Turbo Inpaint+LoRA is now priced** ($0.02 per output megapixel, read from fal's own model page), the AnyLLM text/vision routers are registered so their calls show up in the report, and `MANUAL_PRICES` lets you record a measured per-call cost for the endpoints fal bills by GPU-second or token.
- **Grok Imagine v2 Edit is now crop-stitch safe.** New `output_size` (default `match input image_1`) returns the edit at image_1's exact pixel size with the aspect ratio preserved, so it drops into an inpaint crop-stitch graph in place of GPT Image 2 without the stitch node stretching the result.
- **New: cost tracking for every fal call.** Each fal-backed node now shows its fal.ai price on the node, every call is priced into an in-memory ledger, and the new **Superside Fal Cost Report** node prints the breakdown and the run total. See [Cost tracking](#cost-tracking).
- **New: Grok Imagine Image v2 Edit.** Wraps `xai/grok-imagine-image/v2.0/edit` — same controls as the quality endpoint (up to 3 reference images, `aspect_ratio`, `resolution` 1k/2k, `output_format`, `num_images`, `sync_mode`) plus a `quality` level (`low`/`medium`).
- **Sunburst now uses fal's queued path, and a dropped connection retries.** The endpoint was missing from `QUEUED_ENDPOINTS`, so it ran through the synchronous call and held one HTTP connection open for the whole generation. At `quality: max` that outlives fal's edge and comes back as "Server disconnected without sending a response" - which was also absent from the transient-error list, so it failed on the first try instead of retrying.
- **Sizing audit across the image nodes.** The size a node asks for and the size that comes back are now checked wherever the request carries explicit dimensions (GPT Image 2 / Sunburst, Seedream V4.5 and V5 Pro in `custom` mode, Z-Image Inpaint+LoRA with `match_input_resolution`): a reframe raises, because the picture was recomposed rather than resized; a shortfall in area only warns, since pipelines like the Z-Image skin pass deliberately generate below the source resolution and resize back afterwards. Two tooltips that claimed an `auto` preset "keeps the input's size" were corrected - it hands the choice to the model, and on Z-Image fal's auto presets land near a 512 px short side.
- **New: Prompt Variants + Prompt Slots.** A pool of interchangeable prompt fragments (`---`-separated, optionally labelled) emitted at random, cycled by seed, or fixed by index, and a template node that drops it into a `{key}` placeholder in a long prompt. For running one instruction prompt across a set of poses without copying the prompt per pose, and without losing which pose produced which image.
- **Manual Detail Sheet — boxes keep their exact geometry across a reload.** A box's width is derived from its height and the image's aspect ratio, and the restore path used to re-derive it before any image was known - against the 1.5 fallback - then persist the result. Every reopen nudged the boxes wider or narrower, and it compounded. Restoring is now verbatim; only the image the node is actually handed, a change to `aspect_ratio`, or your own drag re-derives anything.
- **Manual Detail Sheet — the box preview no longer waits for a run.** It used to look only at the node directly upstream, so behind a Normalize Product (which carries no thumbnail) it stayed blank until the graph ran, and blank again on every reload - with nothing to position the boxes against. It now walks up the chain to the nearest image it can show, marks it as a stand-in, and remembers the exact post-run image across reloads.
- **Manual Detail Sheet — selectable crop aspect ratio.** New `aspect_ratio` dropdown (`1:1`, `4:5`, `2:3`, `9:16`, `16:9`); the boxes are drawn, dragged and scroll-resized at the chosen ratio. Defaults to `1:1`, so existing saved workflows are unchanged.
- **New: Architectural Style Dial.** Prompt driver for interior / real-estate generation with three styles (`transitional`, `traditional`, `modern`) × room × realism level, described through general material/palette categories. Ships with `modules/architectural_styles_glossary.txt`.
- **Z-Image Turbo Inpaint+LoRA — stack up to 3 LoRAs.** Three generic `lora_N_url` / `lora_N_scale` slots so you can paste any HuggingFace `/resolve/…safetensors` LoRA (the Skin-Detail variant keeps its URLs hidden for cog-comfyui/Replicate).

## API key

**There is no config file and the key is never stored in this repository.** Every node has an `api_key` text input - the normal flow is to paste your key directly into that widget on each node. Ask your project lead for the key.

**Opt-in `FAL_KEY` fallback:** if the `api_key` input is left blank, the node falls back to the `FAL_KEY` environment variable. This is for automated/headless deployments (e.g. a Replicate pipeline) that would otherwise have to embed the key as literal text inside the workflow JSON - where it can leak into request logs - and can instead pass it via a redacted env var. When a key is pasted into the input, the fallback never engages, so the manual flow is unchanged. If both are blank, the node fails immediately with a clear error.

> Only rely on the env fallback in **isolated, single-tenant** deployments where whoever can submit a workflow is trusted with the key. On a **shared multi-tenant** ComfyUI backend, keep passing an explicit per-workflow `api_key` - that input requirement is the access-control gate.

## Cost tracking

Every fal-backed node reports what it costs, so a workflow can be priced before and after it runs.

**On the node.** Every fal-backed node shows its price in small green text just under the node body, e.g. `fal $0.04 (low) / $0.06 (medium) per 1K image, $0.06 / $0.08 per 2K...`, and the full text is in the node's tooltip (hover the title). Long notes are truncated to the node's width, and the line is hidden below 50% zoom. Nodes that make no fal call show nothing. The prices live in `modules/fal_pricing.py` and are attached to the node description at registration time, so there is nothing to maintain per node file; `web/js/price_note.js` draws them. It paints on the canvas rather than adding a widget on purpose - a widget would shift `widgets_values` in every saved workflow.

**After the run.** Drop a **Superside Fal Cost Report** node in the graph and it adds up everything the Superside nodes called. All nodes share one API helper, so the report covers every node in this package without any wiring per node.
- `scope`: `this run` (calls since this report node last reported) or `session (since ComfyUI started)`.
- Wire the last image of your pipeline into `after_image` (or any string into `after_text`). ComfyUI does not guarantee that an input-less node runs last, and these inputs force the ordering.
- Outputs `report` (STRING - the breakdown, also shown on the node), `total_usd` (FLOAT) and `calls` (INT).
- `clear_after_report` empties the ledger once it has reported, so the next run starts from zero.

The ledger is in memory only: it starts empty on every ComfyUI restart and nothing is written to disk.

**What is and isn't priced.** 20 of the endpoints this package calls publish a per-call price, and those are computed exactly from the request and the response (output count, resolution, quality, megapixels, video seconds, training steps). The rest are billed by GPU-second (Florence-2, Juggernaut, Bria background replace) or by token consumption (GPT Image 2, GPT Image 2.5 Sunburst, Gemini Omni Flash, the AnyLLM routers), and fal publishes no per-call figure for them. Those calls are **counted and listed separately rather than guessed at**, so the reported total is always a real lower bound and never silently wrong:

```
TOTAL        4 priced call(s)                       $0.4870 USD

1 call(s) could not be priced:
  - openai/gpt-image-2/edit
      fal bills this endpoint by token consumption, which depends on prompt
      and image size - no per-call price is published

The total above EXCLUDES those calls.
```

**Filling in the unpriced ones.** For a GPU-second or token-billed endpoint you can read the real per-request cost off fal's usage dashboard once and record it in `MANUAL_PRICES` in `modules/fal_pricing.py`:

```python
MANUAL_PRICES = {
    "fal-ai/florence-2-large/caption-to-phrase-grounding": 0.0012,
    "openrouter/router/vision": 0.004,
}
```

Those calls then count toward the total and are labelled as measured by hand rather than published by fal.

**Keeping prices current.** fal changes prices. From the repo root:

```
python -m modules.fal_pricing --check
```

That re-reads fal's live catalogue and prints any endpoint whose published amounts no longer match the snapshot in `PUBLISHED_AMOUNTS` (a reworded blurb stays quiet; a real price move shows up). Update the note, the snapshot and `SOURCE_DATE` for anything it lists. It also probes each endpoint id that is missing from fal's listing: `[UNLISTED]` means the id still resolves and is fine to call (it just has no published price - `fal-ai/topaz/upscale/image`, `fal-ai/crystal-upscaler` and `fal-ai/bytedance/seedance/v1/lite/reference-to-video` are all in this bucket, verified 2026-09-09), while `[GONE]` means fal no longer serves it and the node needs a new id.

fal is the only source of truth for what you are actually billed - treat these numbers as close estimates, not an invoice.

## Node reference

Every node's display name in ComfyUI's search/menu is prefixed with **"Superside "** (e.g. `Superside Seedream V5 Pro Edit`, `Superside Bria Background Standardizer`) - type "Superside" in the node search to see the whole set.

Nodes are grouped by task below. For every node: **Inputs** lists required inputs first, then optional ones (with defaults); **Outputs** lists the return values in order.

### Image editing & generation

#### Seedream V5 Pro Edit (`SupersideSeedreamV5ProEditNode`)
Grounded, region-precise editing with ByteDance Seedream V5 Pro - changes one element while keeping the rest of the frame intact. Up to 10 reference images.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_10`, `size_mode` (preset/custom), `image_size` (preset, default `auto_2K`), `width`/`height` (custom mode), `output_format` (jpeg/png), `num_images` (1-6), `enable_safety_checker`, `sync_mode`
- **Outputs:** `images` (IMAGE), `info` (STRING - result URL)

#### Seedream V4.5 Edit (`SupersideSeedreamV45EditNode`)
Broader multi-reference editing (up to 10 images) with higher max resolution and multi-image output.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_10`, `size_mode`, `image_size` (up to `auto_4K`), `width`/`height`, `num_images`, `max_images`, `seed` (-1 = random), `enable_safety_checker`, `sync_mode`
- **Outputs:** `images` (IMAGE), `info` (STRING)

#### Nano Banana Pro Edit (`SupersideNanoBananaProEditNode`)
Context-aware image editing, up to 6 reference images, up to 4K output.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `num_images`, `aspect_ratio`, `output_format`, `resolution` (1K/2K/4K), `sync_mode`
- **Outputs:** `images` (IMAGE), `description` (STRING)

#### Nano Banana V2 Edit (`SupersideNanoBananaV2EditNode`)

#### Nano Banana 2.1 Edit (`SupersideNanoBananaV21EditNode`)
Edits images with `google/nano-banana-2.1/edit` - note the endpoint sits under `google/`, not `fal-ai/` like 2.0 and Pro. Same input shape as Nano Banana 2 (up to six reference images, one prompt, the same aspect-ratio and resolution controls), so it subclasses that node and only changes the endpoint and the name failures are reported under.

Every widget was exercised against the live endpoint: 1 image at 2K with `thinking_level` high returned 2880x1440 in 26s, two images at 16:9 with a fixed seed returned 1376x768 in 15s, and `safety_tolerance`, `limit_generations`, `enable_web_search` and `sync_mode` were each accepted.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `num_images`, `seed` (-1 = random), `aspect_ratio`, `output_format`, `safety_tolerance`, `sync_mode`, `resolution` (0.5K/1K/2K/4K), `limit_generations`, `enable_web_search`, `thinking_level`
- **Outputs:** `images` (IMAGE), `description` (STRING)
- **Price:** not verified here. 2.0 is $0.08 per image; the ledger records 2.1 without a dollar figure rather than assume the same rate.
Same family as Pro, with extra controls: seed, safety tolerance, web search grounding, reasoning depth.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `num_images`, `seed`, `aspect_ratio`, `output_format`, `safety_tolerance`, `sync_mode`, `resolution` (0.5K-4K), `limit_generations`, `enable_web_search`, `thinking_level`
- **Outputs:** `images` (IMAGE), `description` (STRING)

#### Nano Banana 3 Edit (`SupersideNanoBananaV3EditNode`)
Edits images with `google/nano-banana-3/edit`. Same input shape as Nano Banana 2 / 2.1 (it subclasses that node), plus the two NB3 switches the team's EL All Brands workflow sets, `enable_image_search` and `background`; the widget order matches that workflow, so its saved JSON loads without re-wiring.

Tested live on 2026-12-15 in the EL try-on workflow, as the inpainting model (NB3 at 4K): 15 SKUs, 15/15 succeeded. It was the most faithful to the product's logos, emblems and rivets, and it kept the try-on's skin texture (detail 0.97-1.03x the try-on). Used on its own on a whole image it makes skin look plastic, so keep the skin pass last.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `num_images`, `seed` (-1 = random), `aspect_ratio`, `output_format`, `safety_tolerance`, `sync_mode`, `resolution` (0.5K/1K/2K/4K), `limit_generations`, `enable_web_search`, `thinking_level` (none/minimal/high), `enable_image_search`, `background` (auto/opaque/transparent)
- **Outputs:** `images` (IMAGE), `description` (STRING)
- **Price:** token-billed like 2.1, so resolution drives the cost; measured ~$0.17 per 4K edit.

#### GPT Image 2 Edit (`SupersideGPTImage2EditNode`)
OpenAI GPT Image 2 editing with mask-based inpainting. Sizing is driven by a single `size` control. Default `match input + resolution` keeps the input image's own aspect ratio (a tall portrait stays tall) and scales it to the chosen `resolution` - so you just pick 4K for the biggest output without knowing the exact ratio. Other options: `match input (original)` (sends `size=auto` and lets the model pick - this is **not** a guarantee of the input's size, a 3712x4608 input has come back at 736x896, so reach for it only when you want the model to decide), a fixed aspect ratio, or `custom pixels`. GPT Image 2 caps total output to ~8 MP, so 4K gives ~3840 px on the long edge at 16:9 (true UHD), ~2880 at 1:1; a portrait input scales to ~2528x3264. When the request carries explicit dimensions the node holds the API to them: it raises if the returned aspect ratio drifts more than 4% (the picture was reframed, not resized) or if the area falls below half what was asked for, and logs the clamp when the endpoint trims to its megapixel budget with the aspect intact. Measured: `match input + resolution` at 2K on a 3712x4608 source requests 1648x2048 and returns exactly 1648x2048. Uses fal's queued execution path internally (polls until complete).
Masking is controlled by a single `mask_mode`: `off - edit whole image` (default; ignores `mask_image`, for crop-stitch pipelines where a separate node masks), `guide model (soft)` (sends the mask so GPT focuses edits on the white area), or `lock outside mask (hard)` (also composites the result back only inside the mask so everything outside stays pixel-identical - best for standalone inpainting). `invert_mask` flips the white=edit convention.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `mask_image`, `size` (`match input + resolution` / `match input (original)` / aspect ratio / `custom pixels`), `resolution` (1K/2K/4K, used with `match input + resolution` or an aspect ratio), `width`/`height` (used with `custom pixels`, multiples of 16), `mask_mode` (off / soft / hard), `invert_mask`, `quality` (auto/low/medium/high), `num_images`, `output_format`, `sync_mode`
- **Outputs:** `images` (IMAGE), `info` (STRING)

#### GPT Image 2.5 Sunburst Edit (`SupersideGPTImage25SunburstEditNode`)
OpenAI GPT Image 2.5 Sunburst editing (`openai/gpt-image-2.5/sunburst/edit`). Same input shape and the same single `size` / `mask_mode` controls as GPT Image 2 Edit above - it subclasses that node - plus two fields of its own and a wider quality range.
`quality` adds `xhigh` and `max` on top of auto/low/medium/high. Billing is per token and climbs steeply with quality, so `high` stays the default; treat `xhigh` and `max` as deliberate choices.
`background` (auto/transparent/opaque) needs `output_format` png or webp for transparency. `output_compression` (0-100, 0 = leave it to the API) applies to jpeg and webp only.
Because the endpoint takes a real `mask_url`, `mask_mode` `lock outside mask (hard)` gives a genuine masked inpaint here - the model is told which pixels it may touch, and the result is composited back inside the mask.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `mask_image`, `size`, `resolution`, `width`/`height`, `mask_mode` (off / soft / hard), `invert_mask`, `quality` (auto/low/medium/high/xhigh/max), `num_images`, `output_format`, `sync_mode`, `background`, `output_compression`
- **Outputs:** `images` (IMAGE), `info` (STRING)

#### GPT Image 2.6 Sunburst Edit (`SupersideGPTImage26SunburstEditNode`)
OpenAI GPT Image 2.6 Sunburst editing (`openai/gpt-image-2.6/sunburst/edit`). Subclasses the 2.5 node, so everything above still applies - the same references, `mask_mode`, sizes, `quality` up to `max`, `background` and `output_compression` - at the same token prices. A bench on 2026-11-05 put 2.6 and 2.5 about level on quality for the same cost per call, so the reason to pick this node is the three things 2.6 adds, not sharper output.
`reasoning_effort` (low/medium/high, default high) is how much the model plans before drawing, separate from `quality`. Higher helps with dense text and complex layouts and costs latency.
`markup_image` directs an edit with annotations instead of a mask: a transparent PNG of circles, arrows and notes drawn over the first image. It must be the same size as `image_1`, and fal refuses it alongside a mask - the node raises before spending the call rather than letting the API reject it. It also needs `markup_transparency`, which takes LoadImage's MASK output directly (white where the PNG is see-through); without it the whole frame would go up as opaque paint, so the node asks for it rather than guessing.
`output_format` gains **`gif`**, which returns an animation shaped by `frame_count` (2-16, default 9) and `frame_duration_ms` (20-2000, default 200). The frames arrive as an ordinary image batch, ready for a Save Animated WEBP or a video node. Each frame renders at `image_size`, so a large size times a high count can blow the request's pixel budget; the two frame controls are only sent when the format is `gif`.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_6`, `mask_image`, `size`, `resolution`, `width`/`height`, `mask_mode` (off / soft / hard), `invert_mask`, `quality` (auto/low/medium/high/xhigh/max), `num_images`, `output_format` (png/jpeg/webp/gif), `sync_mode`, `background`, `output_compression`, `reasoning_effort`, `markup_image`, `markup_transparency`, `frame_count`, `frame_duration_ms`
- **Outputs:** `images` (IMAGE - a batch of frames when the format is `gif`), `info` (STRING)

#### Grok Imagine Image Quality Edit (`SupersideGrokImagineImageQualityEditNode`)
xAI Grok Imagine editing, up to 3 reference images, returns the model's revised prompt.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`, `image_3`, `aspect_ratio`, `resolution` (1k/2k), `output_format`, `num_images`, `sync_mode`
- **Outputs:** `images` (IMAGE), `revised_prompt` (STRING)

#### Grok Imagine Image v2 Edit (`SupersideGrokImagineImageV2EditNode`)
xAI Grok Imagine **v2.0** editing (`xai/grok-imagine-image/v2.0/edit`), up to 3 reference images, returns the model's revised prompt. Same controls as the quality endpoint plus a `quality` level (`low`/`medium`). `aspect_ratio` defaults to `auto`, which keeps the first input image's ratio.

**Crop-stitch inpainting.** Unlike GPT Image 2, Grok takes no `width`/`height` - only `aspect_ratio` + `resolution` - so it cannot be asked for the crop's exact pixel size. The stitch node rescales the edit straight onto the crop rectangle, so an edit with any other aspect ratio comes back visibly stretched. `output_size` (default `match input image_1`) closes that gap: the result is scaled to cover image_1 and centre-cropped to its exact size, never squashed. Keep `aspect_ratio` on `auto` so Grok follows image_1's own ratio and there is next to nothing to crop. Pick `fal native` only when you want the raw aspect_ratio + resolution output.

`reference_max_dimension` caps the long side of `image_2`/`image_3` on upload while `image_1` always goes at full size (0 disables it). Grok's API takes one flat list of "images to edit" with no designated base, so a reference that out-resolves image_1 can end up driving the output - a 4700px product reference against a 2700px crop can come back as the product rather than the edited crop.

Grok has **no mask input**: every wired image is a reference the model blends in. In a crop-stitch graph wire only `cropped_image` into `image_1` and leave `image_2`/`image_3` for real reference photos - feeding a mask image in there paints the mask's white area into the edit.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`, `image_3`, `aspect_ratio`, `resolution` (1k/2k), `quality` (low/medium), `output_format`, `num_images`, `sync_mode`, `output_size` (`match input image_1` / `fal native`), `reference_max_dimension`
- **Outputs:** `images` (IMAGE), `revised_prompt` (STRING)

#### Flux Kontext Max Multi-Image Node (`SupersideFluxKontextMaxMultiImageNode`)
FLUX.1 Kontext [Max] context-aware generation from up to 4 images.
- **Inputs:** `prompt`, `api_key` · optional: `image_1`-`image_4`, `seed`, `guidance_scale`, `num_images`, `safety_tolerance` (1-6), `output_format`, `aspect_ratio`
- **Outputs:** `IMAGE`

#### Juggernaut Flux Pro Image-to-Image (`SupersideJuggernautFluxProImg2ImgNode`)
High-realism image-to-image stylization.
- **Inputs:** `image`, `prompt`, `api_key` · optional: `strength`, `num_inference_steps`, `seed`, `guidance_scale`, `num_images`, `enable_safety_checker`
- **Outputs:** `IMAGE`

#### Wan 2.5 Image-to-Image (`SupersideWan25ImageToImageNode`)
Single or dual-reference editing with Wan 2.5.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`, `negative_prompt`, `image_size`, `num_images` (1-4), `seed`
- **Outputs:** `IMAGE`

#### Image Retouch (`SupersideImageRetouchNode`)
One-click retouch/clean-up of an image (skin, blemishes, imperfections) using fal.ai's image-editing retouch model (`fal-ai/image-editing/retouch`). No prompt needed - just connect an image.
- **Inputs:** `image`, `api_key` · optional: `guidance_scale` (default 3.5), `num_inference_steps` (default 30), `lora_scale` (retouch strength, default 1.0), `seed` (-1 = random), `enable_safety_checker`, `sync_mode`
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

### Portrait sections (fal SAM 3)

#### Portrait Sections (`SupersidePortraitSectionsNode`)
In-house, fal-based replacement for a local face-parsing model. Toggle which facial/portrait sections (skin, nose, eyes, eyebrows, ears, mouth, lips, hair, hat, glasses, earrings, neck, necklace, clothing) to include in one merged MASK - e.g. as an EXCLUSION mask so a retouch pass skips eyes/lips/hair - using SAM 3 (`fal-ai/sam-3/image`), one call per *active* toggle only, merged with OR. Each active section also has a **`<section>_opacity`** (0-1, default 1.0): 1.0 writes it fully white (in a downstream composite that pastes the original back, that means 100% original = no retouch there); a lower value writes it gray so the composite blends partially (e.g. `clothing_opacity = 0.5` -> 50% original / 50% generated = partial retouch on clothing). Default 1.0 everywhere reproduces the old binary mask exactly. Trade-off vs. a dedicated local face-parsing network: SAM 3 is promptable/open-vocabulary rather than a fixed pixel-labeled taxonomy (boundaries may be slightly less crisp) and costs one extra fal call per active toggle. For the partial-opacity gray to survive to the composite, the downstream mask nodes must preserve gray - `Superside Grow Mask With Blur` and `Superside Resize To Match` both do.
- **Inputs:** `image`, `api_key` · optional: one BOOLEAN per section (defaults mirror the original re-skin workflow's exclusion set: nose/eyes/ears/mouth/lips/hair/hat on, the rest off), one `<section>_opacity` FLOAT per section (default 1.0), `padding_percent`, `partial_feather_percent` (feathers the edge of partial-opacity sections only, so their blend has a soft edge instead of a hard/doubled line; default 0 = off), `partial_contract_percent` (erodes partial-opacity sections inward before feathering so the soft edge stays inside the region instead of bleeding a ring onto surrounding skin - set it near/above the feather value; default 0 = off), `glasses_prompt_override`, `glasses_box_center_x/y` + `glasses_box_width/height` (optional GroundingDINO-style box for the glasses section)
- **Outputs:** `mask` (MASK), `info` (STRING, JSON of which sections were used), `color_preview` (IMAGE)

### Skin retouch / re-skin (Z-Image)

Both nodes below target the **same base model** (Z-Image Turbo, Tongyi-MAI) on purpose - a LoRA trained with the trainer is guaranteed to apply correctly with the inpaint node, unlike mixing a LoRA/checkpoint across unrelated model families (e.g. a Krea 2 Trainer LoRA has nowhere to plug in, since Krea 2 has no img2img/inpainting endpoint on fal; a Flux-trainer LoRA on Flux-Krea-Lora crosses checkpoints).

#### Z-Image Turbo Inpaint+LoRA (`SupersideZImageInpaintLoraNode`)
Masked image-to-image (inpainting) with Z-Image Turbo (`fal-ai/z-image/turbo/inpaint/lora`), optionally with up to two stacked LoRAs (fal's `LoRAInput` list supports up to 3 - `lora_url` is the main trained face/skin LoRA slot, `skin_detail_lora_url` is a second, optional slot for a dedicated skin-texture-detail LoRA; both are applied together in the same single call, since there's no separate local-style "refiner pass" here). Drop-in replacement for a local `VAEEncode -> SetLatentNoiseMask -> LoRA loader -> KSampler -> VAEDecode` chain as a single fal.ai call. `strength` plays the same role as a KSampler's denoise (1.0 = fully regenerate the masked area, 0.0 = untouched). `match_input_resolution` (default ON) requests generation at the input's own resolution rounded to a multiple of 16 while preserving aspect ratio - but internally clamps the request to a ~2048px long-edge ceiling, since asking the endpoint for a custom size above that doesn't yield more detail, it silently falls back to a fixed square size instead (confirmed empirically). Pair with `Superside Crystal Upscaler` afterward for real added detail beyond that ceiling.
- **Inputs:** `image`, `mask` (native MASK, white = area to regenerate), `prompt`, `api_key` · optional: **three generic stackable LoRA slots** `lora_1_url`+`lora_1_scale`, `lora_2_url`+`lora_2_scale`, `lora_3_url`+`lora_3_scale` (fal allows up to 3 LoRAs per call; any LoRA in any slot - paste a `diffusers_lora_file` URL, e.g. a HuggingFace **`/resolve/main/<file>.safetensors`** raw URL, *not* a `/blob/` page - plus its weight). Older graphs using `lora_url`/`skin_detail_lora_url` still work (mapped onto slots 1/2). Also: `strength` (default 0.4), `num_inference_steps` (max 8, few-step model), `seed`, `num_images`, `image_size` (`auto` keeps the input's own size), `control_scale`/`control_start`/`control_end`, `enable_prompt_expansion`, `enable_safety_checker`, `output_format`, `acceleration`, `match_input_resolution` (default ON)
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

#### Z-Image Skin-Detail Inpaint, fixed LoRA (`SupersideSkinDetailZImageLoraNode`)
Same Z-Image Turbo inpainting as the node above, but with both LoRA URLs **hardcoded** in the node code instead of exposed as inputs. Use it on **cog-comfyui / Replicate** deployments, whose weights preflight scans every string in the exported workflow JSON and rejects the run if any is a raw model-weight URL (`.safetensors` etc.) not in its curated manifest. Because `lora_url` / `skin_detail_lora_url` are not declared as inputs here, they can never be serialized into the JSON, so the scan has nothing to catch. Inherits all inpainting logic from `SupersideZImageInpaintLoraNode` (bug fixes apply to both). For a normal ComfyUI instance not subject to that scan, use the generic node above where `lora_url` is editable.
- **Inputs:** identical to Z-Image Turbo Inpaint+LoRA **minus** `lora_url` and `skin_detail_lora_url` (both hardcoded). `lora_scale` / `skin_detail_lora_scale` remain.
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

#### FLUX.1 Pro Fill (`SupersideFluxProFillNode`)
Dedicated inpainting/outpainting model (fal endpoint `fal-ai/flux-pro/v1/fill`) - an alternative architecture to the Z-Image node above for the same re-skin use case. Unlike Z-Image Turbo Inpaint+LoRA (a "masked image-to-image" call - image + mask + strength, blended in afterward), FLUX.1 Fill is architected end-to-end for inpainting: the masked image and mask are fed to the model as explicit conditioning channels, not blended in afterward, which in practice tends to hold the unmasked region much closer to pixel-identical. Trade-off: no `strength` knob (always fully regenerates the masked region) and no LoRA support on this base endpoint (a LoRA variant exists as `fal-ai/flux-lora/inpainting`, but would need a LoRA retrained against FLUX's own base weights - LoRAs aren't portable across model families).
- **Inputs:** `image`, `mask`, `prompt`, `api_key` · optional: `seed` (-1 = random), `num_images`, `output_format` (png/jpeg), `safety_tolerance` (1-6, default 2), `enhance_prompt`
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

#### Skin Intensity Prompt (`SupersideSkinIntensityPromptNode`)
One dial (5 levels, "very subtle" to "extreme") for skin-texture intensity, so tuning strength doesn't mean hand-editing three separate fields every time. Outputs a matched prompt fragment + `lora_scale` + `strength` for the chosen level - wire `prompt_fragment` into `Superside Combine Prompt`'s `part2`, and `lora_scale`/`strength` into `Z-Image Turbo Inpaint+LoRA`. No API key, no model call.
- **Inputs:** `level` (5 presets, default `3 - medium`)
- **Outputs:** `prompt_fragment` (STRING), `lora_scale` (FLOAT), `strength` (FLOAT)

#### Scene Realism Dial (`SupersideSceneRealismPromptNode`)
Generic (not skin-specific) counterpart of the Skin Intensity Dial: one dial (5 levels) for how hard to push photorealism when enhancing an arbitrary scene region. Outputs a matched realism `prompt_fragment` + `lora_scale` + `strength`. Wire `prompt_fragment` into `Superside Combine Prompt`'s `part2` and `strength` into `Z-Image Turbo Inpaint+LoRA` (no LoRA needed for a plain realism pass; `lora_scale` only matters if a generic detail LoRA is wired). No API key, no model call.
- **Inputs:** `level` (5 presets, default `3 - medium`)
- **Outputs:** `prompt_fragment` (STRING), `lora_scale` (FLOAT), `strength` (FLOAT)

#### Architectural Style Dial (`SupersideArchitecturalStylePromptNode`)
Prompt driver for interior / real-estate image generation, built for a LoRA trained on three interior styles: **transitional**, **traditional**, **modern**. Composes a prompt fragment from three axes - `style` × `room` × realism `level`. Crucially, the style is described through **general material / fabric / surface / metal / palette / light categories** (the *character* of the style), **not** an exhaustive furniture inventory: the LoRA already learned the look, and cramming 8-10 specific objects into one prompt causes clutter, duplicated/melted objects and malformations. `room` adds only a **minimal scene anchor** (e.g. `a bedroom with a bed and nightstands`); `level` controls photographic detail and drives `strength` / `lora_scale`. Rooms: `any`, `living_room`, `bedroom`, `kitchen`, `dining_room`, `bathroom`, `hallway`. Optional `trigger_word` is prepended verbatim (for a LoRA trained with a trigger token), `include_base` appends the shared "warm evening real-estate photography" look, and `include_room_anchor` toggles the scene anchor. No API key, no model call. The vocabulary master lives in [`modules/architectural_styles_glossary.txt`](modules/architectural_styles_glossary.txt) as two layers: **Layer A** (general descriptors, mirrored by the node) and **Layer B** (detailed per-room catalogs kept as reference for training captions - never dumped into one inference prompt).
- **Inputs:** `style` (transitional / traditional / modern), `room` (7 options, default `any`), `level` (5 presets, default `3 - medium`) · optional: `trigger_word` (STRING), `include_base` (BOOL, default ON), `include_room_anchor` (BOOL, default ON)
- **Outputs:** `prompt_fragment` (STRING), `lora_scale` (FLOAT), `strength` (FLOAT)

#### Scene Exclusion Mask, generic (`SupersideSceneExclusionMaskNode`)
Generic, non-face counterpart of `Superside Portrait Sections` for a scene enhancement pass: build one EXCLUSION mask of the parts to PROTECT (composite the original back over them). Instead of fixed facial toggles, give it an `exclude_people` toggle plus a plain list of things to protect (`exclude_prompts`, one target per line, e.g. `dimmer switch`, `wall outlet`, `brand logo`); each is segmented with SAM 3 (`fal-ai/sam-3/image`) and merged. Same re-skin principle: enhance the region you want, protect everything this mask covers. Per-target `opacity` (partial protection), `feather_percent` and `contract_percent` (soft edge that stays inside the target), `padding_percent` (grow the merged mask). Pair with `Grow Mask With Blur` + `Image Composite Masked` (source = original, destination = enhanced).
- **Inputs:** `image`, `api_key` · optional: `exclude_people` (default ON), `exclude_prompts` (multiline list), `opacity` (default 1.0), `feather_percent`, `contract_percent`, `padding_percent`, `selection_mode` (merge_all / largest / first), `max_masks`
- **Outputs:** `mask` (MASK), `info` (STRING, JSON), `color_preview` (IMAGE)

#### Z-Image LoRA Trainer (`SupersideZImageLoraTrainerNode`)
Trains a LoRA on Z-Image Turbo (`fal-ai/z-image-turbo-trainer-v2`) from a batch of images - e.g. close-up skin/imperfection references for a realistic-skin LoRA. Zips the batch locally and uploads it; every image shares the same `default_caption` (no per-image caption UI here - pass a pre-built zip with matching `.txt` files via `images_zip_url` for per-image captions).
- **Inputs:** `images` (IMAGE batch, 10+ recommended), `default_caption` (include your trigger word), `api_key` · optional: `steps` (default 2000), `learning_rate` (default 0.0005), `images_zip_url` (overrides the IMAGE batch)
- **Outputs:** `lora_file_url` (STRING) - feed straight into `Z-Image Turbo Inpaint+LoRA`'s `lora_url`

### Background tools

There are three Bria background nodes - pick by what you actually want:

| Want… | Use | How |
|---|---|---|
| **Exact solid hex color** background, subject untouched | **Bria Background Standardizer (Hex Color)** | Deterministic: cut out subject + composite onto the exact color. No generative model, no quality drift, no invented shadows. |
| A **generated scene** background (studio, room, outdoors) | **Bria Replace Background V2** *or* **Bria Background Replace** | Prompt-driven, generative (re-lights the scene). Neither can produce an exact flat hex color, and both may subtly alter the subject. |

> Note: the two "Replace" nodes are *generative* - if you prompt them for a flat "#F2F2F1" background you'll get an approximate grey with a gradient/shadow, not the exact color, and the subject may change. For an exact catalogue-flat hex background, always use the **Standardizer**.

#### Bria Background Standardizer - Hex Color (`SupersideBriaBackgroundStandardizerNode`)
Cuts out the subject with Bria RMBG 2.0 (`fal-ai/bria/background/remove`) and composites it **locally** onto an exact solid hex color - no generative model touches the subject or the background pixels. Use this to batch-homogenize backgrounds (e.g. avatar sets, eCommerce catalogues) without any quality drift.
- **Inputs:** `image`, `hex_color` (e.g. `#F5F5F5`), `api_key` · optional: `edge_feather` (0-15px, softens the cutout edge), `sync_mode`
- **Outputs:** `image` (IMAGE), `info` (STRING - resolved hex + source cutout URL)

#### Bria Replace Background V2 (`SupersideBriaReplaceBackgroundNode`)
Prompt-driven background replacement with realistic lighting/perspective, using Bria's Replace Background V2 model (fal endpoint `bria/replace-background`). The simpler of the two generative replace nodes - text prompt only.
- **Inputs:** `image`, `prompt`, `api_key` · optional: `negative_prompt`, `steps_num`, `seed` (-1 = random), `sync_mode`
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

#### Bria Background Replace (`SupersideBriaBackgroundReplaceNode`)
Bria's newer, richer generative background-replace model (fal endpoint `fal-ai/bria/background/replace`), separate from the V2 above. Adds reference-image guidance, prompt refinement, a fast/quality toggle, and multiple variations per run.
- **Inputs:** `image`, `prompt`, `api_key` · optional: `ref_image` (IMAGE - reference background to guide the look), `negative_prompt`, `num_images` (1-4), `refine_prompt` (default ON), `fast` (ON = faster, OFF = higher quality), `seed` (-1 = random), `sync_mode`
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

### Video utilities (no API key needed)

#### Reverse Video (`SupersideReverseVideoNode`)
Plays a video backwards - the last frame becomes the first. Local work: no API call, nothing to pay for.
It takes and returns a **VIDEO**, not an image batch, which is the point: a batch would drop the frame rate and the audio, and the SaveVideo downstream would have to be told the fps again by hand. The source's bit depth and colour space are carried across too, so reversing an HDR clip does not quietly flatten it to 8-bit sRGB.
`audio` decides what happens to the sound, because there is no one right answer. `reverse` (default) flips it with the picture so it stays in sync - good for a reversed action, though speech becomes gibberish. `keep` leaves the original track over reversed picture, so the two no longer line up. `drop` removes it. Only the time axis is flipped, never the channels, so stereo does not swap left and right.
If the source carries an alpha channel it is lost, because ComfyUI's encoder writes only images and audio - the node logs a warning rather than handing back a video that quietly lost its transparency.
- **Inputs:** `video` · optional: `audio` (reverse / keep / drop)
- **Outputs:** `video` (VIDEO), `info` (STRING - frame count, fps, duration and what happened to the audio)

### Video-to-video

#### Gemini Omni Flash Edit (`SupersideGeminiOmniFlashEditNode`)
Edit an existing video with a simple text instruction (e.g. "Make this video anime. Keep everything else the same.") using Google Gemini Omni Flash. Connect a `LoadVideo` node directly to `video` - the node uploads it to fal.ai internally, no manual URL needed. Uses fal's queued execution path internally (polls until complete). Not available for editing uploaded videos in the EEA, Switzerland, or the UK; voice editing and audio references are not supported.
- **Inputs:** `video` (VIDEO), `prompt`, `api_key`
- **Outputs:** `video` (VIDEO - connect directly to SaveVideo/PreviewVideo), `video_url` (STRING, direct fal.ai link)

### Video generation (Wan 3.0, Kling 3 and 4, Seedance 2.5, MiniMax H3)

These 24 nodes are built from a field table generated out of fal's own
published schemas (`modules/video_model_specs.json`), rather than hand-written
one file per model. Every enum, range, default and tooltip is whatever fal says
it is, and `python tools/refresh_video_specs.py` pulls upstream changes back in.

All of them return ComfyUI's native **VIDEO** alongside the URL, so SaveVideo or
PreviewVideo wires straight in - no copying URLs by hand.

A few conventions that apply across the set:

- **Tiers live in a `model` dropdown.** Endpoints that differ in price and
  quality but not in how you drive them share one node. A control the chosen
  tier does not accept is simply left out of the request.
- **A widget may offer more than the chosen tier takes.** MiniMax `h3` renders
  2K and 4K where `h3 max` tops out at 1080P, so the dropdown shows the union
  and the node refuses an illegal combination with a message naming what that
  tier does accept.
- **Media lists get four sockets.** `reference_image_1`-`4` and the like; past
  four, pass URLs through the matching text field.
- **Structured fields take JSON.** `elements`, `multi_prompt`, `loras`,
  `reference_conditions` and `camera_trajectory` are arrays of objects in fal's
  API, so they are entered as JSON exactly as fal documents them.
- **`sync_mode` is not offered.** It returns the video base64-inline instead of
  a URL, which is not how these nodes collect the result.
- **Nullable numbers use a sentinel.** `-1` on a seed, `0` on a duration, means
  leave it out and let the model decide.

**Wan 3.0** - Alibaba's Wan 3.0. The `prime` tier is the higher-fidelity one and costs about 40% more per second.

#### Wan 3.0 Image-to-Video (`SupersideWan30ImageToVideoNode`)
Tiers: `standard`, `prime`.
- **Inputs:** `model`, `start_image_url`, `api_key` · optional: `prompt`, `end_image_url`, `audio`, `enable_safety_checker`, `seed`, `duration`, `enable_thinking`, `aspect_ratio`, `resolution`, `enable_prompt_expansion`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Wan 3.0 Reference-to-Video (`SupersideWan30ReferenceToVideoNode`)
Tiers: `standard`, `prime`.
- **Inputs:** `model`, `api_key` · optional: `prompt`, `file_url`, `audio`, `enable_safety_checker`, `seed`, `reference_audio_urls`, `duration`, `reference_image_1`-`reference_image_4`, `aspect_ratio`, `reference_video_1`-`reference_video_4`, `enable_thinking`, `resolution`, `web_url`, `enable_prompt_expansion`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Wan 3.0 Text-to-Video (`SupersideWan30TextToVideoNode`)
Tiers: `standard`, `prime`.
- **Inputs:** `model`, `prompt`, `api_key` · optional: `duration`, `audio`, `enable_safety_checker`, `seed`, `enable_thinking`, `aspect_ratio`, `resolution`, `enable_prompt_expansion`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**Kling 3** - Five tiers behind one dropdown. `turbo` tiers take a smaller set of controls than pro/standard/4k, and the node sends only what the chosen tier accepts.

#### Kling 3 Image-to-Video (`SupersideKlingV3ImageToVideoNode`)
Tiers: `pro`, `standard`, `4k`, `turbo pro`, `turbo standard`.
- **Inputs:** `model`, `api_key` · optional: `prompt`, `multi_prompt`, `end_image_url`, `generate_audio`, `cfg_scale`, `enable_safety_checker`, `negative_prompt`, `shot_type`, `duration`, `start_image_url`, `elements`, `image_url`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Kling 3 Motion Control (`SupersideKlingV3MotionControlNode`)
Tiers: `pro`, `standard`.
- **Inputs:** `model`, `image_url`, `character_orientation`, `video_url`, `api_key` · optional: `prompt`, `elements`, `keep_original_sound`, `enable_safety_checker`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Kling 3 Text-to-Video (`SupersideKlingV3TextToVideoNode`)
Tiers: `pro`, `standard`, `4k`, `turbo pro`, `turbo standard`.
- **Inputs:** `model`, `api_key` · optional: `prompt`, `multi_prompt`, `generate_audio`, `cfg_scale`, `enable_safety_checker`, `negative_prompt`, `duration`, `shot_type`, `aspect_ratio`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**Kling 4** - Kling 4.0, including editing an existing video. Note these endpoint ids sit at `kling/v4/...`, without the usual `fal-ai/` prefix.

#### Kling 4 Edit Video (`SupersideKlingV4EditVideoNode`)
- **Inputs:** `prompt`, `video_url`, `api_key` · optional: `image_1`-`image_4`, `video_1`-`video_4`, `voice_ids`, `duration`, `resolution`, `elements`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Kling 4 Image-to-Video (`SupersideKlingV4ImageToVideoNode`)
- **Inputs:** `start_image_url`, `api_key` · optional: `prompt`, `multi_prompt`, `end_image_url`, `resolution`, `middle_image_1`-`middle_image_4`, `duration`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Kling 4 Reference-to-Video (`SupersideKlingV4ReferenceToVideoNode`)
- **Inputs:** `api_key` · optional: `prompt`, `image_1`-`image_4`, `end_image_url`, `video_1`-`video_4`, `multi_prompt`, `voice_ids`, `duration`, `middle_image_1`-`middle_image_4`, `resolution`, `start_image_url`, `aspect_ratio`, `elements`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Kling 4 Text-to-Video (`SupersideKlingV4TextToVideoNode`)
- **Inputs:** `api_key` · optional: `prompt`, `multi_prompt`, `duration`, `resolution`, `aspect_ratio`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**Seedance 2.5** - ByteDance Seedance 2.5 (US). Billed per second and considerably dearer than the 1.x nodes - check the price note before a run.

#### Seedance 2.5 Image-to-Video (`SupersideSeedance25ImageToVideoNode`)
- **Inputs:** `image_url`, `api_key` · optional: `end_image_url`, `end_user_id`, `duration`, `codec`, `prompt`, `aspect_ratio`, `bitrate_mode`, `generate_audio`, `resolution`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Seedance 2.5 Reference-to-Video (`SupersideSeedance25ReferenceToVideoNode`)
- **Inputs:** `api_key` · optional: `resolution`, `duration`, `end_user_id`, `prompt`, `codec`, `seed`, `audio_urls`, `aspect_ratio`, `video_1`-`video_4`, `image_1`-`image_4`, `generate_audio`, `bitrate_mode`, `task`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### Seedance 2.5 Text-to-Video (`SupersideSeedance25TextToVideoNode`)
- **Inputs:** `prompt`, `api_key` · optional: `end_user_id`, `duration`, `codec`, `bitrate_mode`, `aspect_ratio`, `resolution`, `generate_audio`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**MiniMax H3** - The H3 family: `h3`, `h3 max` and `h3 max turbo` where all three exist, plus the H3 Max-only tools.

#### MiniMax H3 Max 3D-to-Video (`SupersideMiniMaxH33DToVideoNode`)
- **Inputs:** `video_url`, `api_key` · optional: `enable_safety_checker`, `prompt`, `max_generated_reference_images`, `resolution`, `reference_image_1`-`reference_image_4`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Max Camera Controls (`SupersideMiniMaxH3CameraControlsNode`)
- **Inputs:** `prompt_expansion_mode`, `image_url`, `api_key` · optional: `free_camera_preset`, `camera_trajectory`, `duration`, `seed`, `prompt`, `enable_safety_checker`, `resolution`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Extend Video (`SupersideMiniMaxH3ExtendVideoNode`)
Tiers: `h3 max`, `h3 max turbo`.
- **Inputs:** `model`, `video_url`, `prompt`, `api_key` · optional: `output`, `duration`, `seed`, `aspect_ratio`, `reference_audio_urls`, `enable_prompt_expansion`, `enable_safety_checker`, `resolution`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Image-to-Video (`SupersideMiniMaxH3ImageToVideoNode`)
Tiers: `h3`, `h3 max`, `h3 max turbo`.
- **Inputs:** `model`, `prompt`, `api_key` · optional: `image_url`, `end_image_url`, `enable_safety_checker`, `duration`, `target_audio_url`, `seed`, `resolution`, `prompt_expansion_mode`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Max Lip Sync (`SupersideMiniMaxH3LipSyncNode`)
- **Inputs:** `audio_url`, `image_url`, `api_key` · optional: `seed`, `enable_safety_checker`, `resolution`, `enable_transcription`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Max Recast (`SupersideMiniMaxH3RecastNode`)
- **Inputs:** `reference_image_1`-`reference_image_4`, `video_url`, `api_key` · optional: `prompt`, `seed`, `resolution`, `enhance_realism`, `enable_safety_checker`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Reference-to-Video LoRA (`SupersideMiniMaxH3ReferenceToVideoLoraNode`)
- **Inputs:** `prompt`, `loras`, `api_key` · optional: `reference_audio_urls`, `enable_safety_checker`, `duration`, `reference_image_1`-`reference_image_4`, `seed`, `resolution`, `prompt_expansion_mode`, `reference_video_1`-`reference_video_4`, `aspect_ratio`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Reference-to-Video (`SupersideMiniMaxH3ReferenceToVideoNode`)
Tiers: `h3`, `h3 max`.
- **Inputs:** `model`, `prompt`, `api_key` · optional: `reference_audio_urls`, `enable_safety_checker`, `duration`, `reference_image_1`-`reference_image_4`, `seed`, `resolution`, `prompt_expansion_mode`, `reference_video_1`-`reference_video_4`, `aspect_ratio`, `end_image_url`, `middle_image_url`, `reference_conditions`, `image_url`, `middle_frame_time`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Max Reframe Video (`SupersideMiniMaxH3ReframeVideoNode`)
- **Inputs:** `video_url`, `api_key` · optional: `aspect_ratio`, `prompt`, `seed`, `enable_safety_checker`, `resolution`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

#### MiniMax H3 Text-to-Video (`SupersideMiniMaxH3TextToVideoNode`)
Tiers: `h3`, `h3 max`, `h3 max turbo`.
- **Inputs:** `model`, `prompt`, `api_key` · optional: `enable_safety_checker`, `duration`, `target_audio_url`, `seed`, `resolution`, `prompt_expansion_mode`, `aspect_ratio`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**MiniMax Video 01 Director** - The older Director model, with its camera-movement prompt language.

#### MiniMax Video 01 Director (`SupersideMiniMaxVideo01DirectorNode`)
Tiers: `text-to-video`, `image-to-video`.
- **Inputs:** `model`, `prompt`, `api_key` · optional: `enable_safety_checker`, `prompt_optimizer`, `image_url`
- **Outputs:** `video` (VIDEO), `video_url` (STRING)

**Not included, and why.** `minimax/h3-max/director` and
`minimax/h3-max/reference-director` are real and public, but they are realtime
session endpoints in fal's "worlds" category - billed per session with a
60-second minimum, with no queue schema published. They are an interactive
protocol rather than a prompt-in/video-out call, so they do not fit this node
shape and no node pretends to cover them. MiniMax's speech, music and
voice-cloning endpoints are also left out: they return audio, not video.
### Image-to-video

#### Kling 2.1 Image-to-Video (`SupersideKling21ImageToVideoNode`)
Three quality tiers in one node.
- **Inputs:** `prompt`, `image`, `model_tier` (master/pro/standard), `api_key` · optional: `tail_image` (end-frame, Pro tier only), `duration` (5/10s), `negative_prompt`, `cfg_scale`
- **Outputs:** video URL (STRING)

#### Kling 2.5 Turbo Pro Image-to-Video (`SupersideKling25TurboProImageToVideoNode`)
Top-tier cinematic single-tier model, better motion fluidity than 2.1.
- **Inputs:** `prompt`, `image`, `api_key` · optional: `duration` (5/10s), `negative_prompt`, `cfg_scale`
- **Outputs:** video URL (STRING)

#### Seedance Lite Image-to-Video (`SupersideSeedanceLiteImageToVideoNode`)
Cost-efficient tier, up to 4 reference images.
- **Inputs:** `prompt`, `reference_image_1`, `api_key` · optional: `reference_image_2`-`4`, `aspect_ratio`, `resolution` (480p/720p), `duration`, `camera_fixed`, `seed`, `enable_safety_checker`
- **Outputs:** video URL (STRING)

#### Seedance Pro Image-to-Video (`SupersideSeedanceProImageToVideoNode`)
Higher quality tier, up to 1080p, with end-frame control.
- **Inputs:** `prompt`, `image`, `api_key` · optional: `end_image`, `aspect_ratio`, `resolution` (480p/720p/1080p), `duration`, `camera_fixed`, `seed`, `enable_safety_checker`
- **Outputs:** video URL (STRING)

#### Wan 2.5 Image-to-Video (`SupersideWan25ImageToVideoNode`)
Supports audio-driven video generation and prompt expansion.
- **Inputs:** `prompt`, `image`, `api_key` · optional: `audio_url` (WAV/MP3, 3-30s), `resolution` (480p/720p/1080p), `duration` (5/10s), `negative_prompt`, `enable_prompt_expansion`, `seed`
- **Outputs:** video URL (STRING)

### Upscaling

#### Crystal Upscaler (`SupersideCrystalUpscalerNode`)
Portrait/facial-detail-specialized upscaler (fal endpoint `fal-ai/crystal-upscaler`, Clarity AI's upscaling tech). Meant to sit right after a generative inpaint pass (e.g. `Z-Image Turbo Inpaint+LoRA`) and before resizing back to the original resolution - since that generator has a real ceiling around ~2048px on its longest edge (see above), "more detail" beyond that ceiling has to come from a dedicated upscale pass on the result, not from asking the generator for a bigger image.
- **Inputs:** `image`, `api_key` · optional: `scale_factor` (1-4, default 2), `creativity` (0-1, how much the upscaler can invent vs. stay literal, default 0), `output_format` (png/jpg)
- **Outputs:** `image` (IMAGE), `info` (STRING - result URL)

#### Ideogram V4.5 Edit (`SupersideIdeogramV45EditNode`)
Edits an image with Ideogram V4.5 on fal (`ideogram/v4.5/edit`). Takes the image to edit plus up to three reference images, and the same `mask_mode` as the GPT Image nodes (off / soft / lock outside mask (hard)) with the same WHITE = edit convention - Ideogram reads BLACK as the editable area, so the mask is inverted on its way out and a graph can feed the same mask to either model. In `lock outside mask (hard)` the result is composited back inside the mask, as with the GPT nodes. Seeded, so a fixed seed reproduces a run.

Measured against GPT Image 2.5 Sunburst on the same pipeline inputs (five eyewear cases, one run each): on repairing a detail Ideogram at quality `high` fixed 3/3 where Sunburst fixed 1/3, and it changed only the defect rather than redrawing the whole frame. On reshaping an outline it was 0/2 in every configuration - it holds the geometry it is given - where Sunburst was 2/2. Use it to correct detail, not to change a shape.
- **Inputs:** `prompt`, `image_1`, `api_key` · optional: `image_2`-`image_4` (references; at most three alongside a mask), `mask_image`, `mask_mode` (default off), `invert_mask`, `quality` (high/medium/low/turbo, default high), `edit_precision` (high/regular, default high), `seed` (-1 = service picks), `num_images`
- **Outputs:** `images` (IMAGE), `info` (STRING)

#### Ideogram Upscale (`SupersideIdeogramUpscaleNode`)
Prompt-guided upscaling with resemblance/detail sliders.
- **Inputs:** `image`, `api_key` · optional: `prompt`, `resemblance`, `detail`, `expand_prompt`, `seed`
- **Outputs:** `IMAGE`

#### PASD Upscaler Node (`SupersidePASDUpscalerNode`)
Pixel-aware stable diffusion super-resolution with ControlNet guidance and wavelet color correction.
- **Inputs:** `image`, `api_key` · optional: `scale`, `steps`, `guidance_scale`, `conditioning_scale`, `prompt`, `negative_prompt`
- **Outputs:** `IMAGE`

#### SeedVR2 Upscale Image (`SupersideSeedVR2UpscaleImageNode`)
Seamless upscaler with target-resolution or scale-factor mode.
- **Inputs:** `image`, `api_key` · optional: `upscale_mode` (target/factor), `upscale_factor`, `target_resolution` (720p-2160p), `seed`, `noise_scale`
- **Outputs:** `IMAGE`

#### SeedVR Upscale Video (`SupersideSeedVRUpscaleVideoNode`)
Video upscaling with temporal consistency. Connect a `LoadVideo` node directly to `video` - no manual URL needed.
- **Inputs:** `video` (VIDEO), `api_key` · optional: `upscale_factor`, `seed`
- **Outputs:** `video` (VIDEO - connect directly to SaveVideo/PreviewVideo), `video_url` (STRING, direct fal.ai link)

#### Topaz Upscale Image (`SupersideTopazUpscaleImageNode`)
10 Topaz model variants (Standard, CGI, High Fidelity, Recovery, Redefine, Wonder, etc.) with face enhancement, denoise, sharpen, and creative-recovery controls.
- **Inputs:** `image`, `api_key` · optional: `model` (10 variants), `upscale_factor`, `crop_to_fill`, `output_format`, `subject_detection`, `face_enhancement(+creativity/strength)`, `sharpen`, `denoise`, `fix_compression`, `strength`, `creativity`, `texture`, `prompt`, `autoprompt`, `detail`
- **Outputs:** `IMAGE`

### Vision & language

#### Any LLM Text (`SupersideAnyLLMTextNode`)
Text-only chat/completion across many models via OpenRouter on fal.ai (Gemini, Claude 4.6, GPT, Llama, Grok, Kimi).
- **Inputs:** `prompt`, `api_key` · optional: `system_prompt`, `model` (16 options, default `google/gemini-2.5-flash`), `reasoning`, `temperature`, `max_tokens`
- **Outputs:** `output` (STRING), `reasoning` (STRING)

#### Any LLM Vision (`SupersideAnyLLMVisionNode`)
Multi-image (up to 6) vision Q&A across many models, with auto-rescale for large images.
- **Inputs:** `prompt`, `api_key` · optional: `image_1`-`image_6`, `system_prompt`, `model` (21 options), `reasoning`, `priority` (latency/throughput), `auto_rescale_images`, `max_image_dimension`, `temperature`, `max_tokens`
- **Outputs:** `output` (STRING), `reasoning` (STRING)

#### Florence-2 Detailed Caption (`SupersideFlorence2CaptionNode`)
Fixed-purpose auto-caption generator (no prompt needed).
- **Inputs:** `image`, `api_key`
- **Outputs:** `STRING` (caption)

### Region selection

Both region selectors below share the same output contract, so they're interchangeable in downstream masking/inpainting workflows.

#### Florence-2 Smart Region Selector (`SupersideFlorence2RegionSelectorNode`)
Single-region selection (face/upper body/lower body/full body/custom object) using Florence-2 segmentation, with a grounding fallback.
- **Inputs:** `image`, `region_type`, `api_key` · optional: `custom_text` (only when `region_type=object`), `selection_mode` (largest/merge_all), `padding_percent`, `return_rect_mask`
- **Outputs:** `mask` (MASK), `mask_image` (IMAGE), `info` (STRING, JSON), `center_x`, `center_y`, `crop_width`, `crop_height` (INT)

#### SAM 3 Smart Region Selector (`SupersideSAM3RegionSelectorNode`)
Broader vocabulary than Florence (garments, vehicle parts, accessories) plus multi-mask/scoring modes. `box_prompts` support lets an upstream Florence-2 selector's box hand SAM 3 exactly where to look (the old GroundingDINO+SAM two-stage pattern) instead of relying on text alone to both find *and* segment a sub-part (e.g. a glasses frame without the lens).
- **Inputs:** `image`, `region_type` (19 presets incl. `object`), `api_key` · optional: `custom_text`, `selection_mode` (largest/first/merge_all), `padding_percent`, `return_rect_mask`, `return_multiple_masks`, `max_masks`, `include_scores`, `include_boxes`
- **Outputs:** `mask` (MASK), `mask_image` (IMAGE), `info` (STRING, JSON), `center_x`, `center_y`, `crop_width`, `crop_height` (INT)

#### Crop By Region (`SupersideCropByRegionNode`) + Stitch Region (`SupersideStitchRegionNode`)
A pair for processing a small region instead of a whole image: **Crop By Region** consumes a region selector's `center_x`/`center_y`/`crop_width`/`crop_height` outputs and crops image+mask around it (with a padding margin, rounded to a diffusion-friendly multiple), returning the exact `crop_x`/`crop_y`/`crop_w`/`crop_h` used. **Stitch Region** pastes the processed crop back into the full-resolution original at that exact position afterward - resizing the crop to `crop_w`x`crop_h` first (so it lands pixel-perfect even if the generator returned a slightly different size) and feathering the paste mask edge (Gaussian blur) so the seam blends instead of showing a hard rectangle.
- **Crop By Region inputs:** `image`, `mask`, `center_x`, `center_y`, `crop_width`, `crop_height` · optional: `padding_percent` (default 25), `multiple_of` (default 64), `min_size` (default 512)
- **Crop By Region outputs:** `image` (IMAGE), `mask` (MASK), `crop_x`, `crop_y`, `crop_w`, `crop_h` (INT)
- **Stitch Region inputs:** `destination`, `source`, `crop_x`, `crop_y`, `crop_w`, `crop_h` · optional: `mask` (full-res, same one fed into Crop By Region - if omitted, the whole crop rectangle is pasted), `feather_pixels` (default 24)
- **Stitch Region outputs:** `image` (IMAGE)

### Product detail sheets

#### Smart Detail Sheet (`SupersideSmartDetailSheetNode`)
Finds the most visually interesting close-up details in a product photo, crops each one from the source photo, upscales the crops locally (Lanczos, no extra API call), and composites everything into one final image: the original photo plus the enlarged detail callouts - like a product spec sheet. Each crop is a fixed-size square centered on the detected detail's center point (not the model's raw bounding box edges), which keeps crops consistent and robust to imprecise or oddly-shaped boxes. Layout adapts to the original's aspect ratio (side column for portrait, row below for landscape/square), and the detail block is kept within a size range relative to the original so it's always legible without ever overwhelming the source photo. Crops that land on a flat/blank region (a missed detection) are automatically discarded.

Detection has two modes, picked via `product_category`:
- **auto** (default): a vision LLM (`model`) freely picks whichever `num_details` details look most interesting (textures, logos, hinges, pads, seams, materials, etc), returning JSON bounding boxes. Retries automatically if the model returns prose instead of JSON, a zero-size box, or overlapping/duplicate zones.
- **eyewear**: instead of leaving detection up to the LLM's free-form judgement (which in testing sometimes conflated distinct zones, e.g. placing "nose pad" and "hinge" on the same spot), this locates exactly 3 fixed zones - the nose pad, the hinge screw, and a temple tip - using Florence-2's grounding endpoint (a dedicated vision-grounding model, the same one behind `Florence-2 Smart Region Selector`), which proved far more spatially accurate for this task. Overrides `num_details` and `model`.

- **Inputs:** `image`, `api_key` · optional: `product_category` (auto/eyewear, default auto), `num_details` (1-6, default 3, ignored for eyewear), `detail_hint` (free text to steer the model, auto mode only), `crop_scale` (1-4x, default 2), `model` (gemini-2.5-flash/gemini-2.5-pro/gpt-4o/claude-sonnet-4.6, default gpt-4o, auto mode only), `crop_size_percent` (each crop's square size as a percent of the original's shorter side, default 35%)
- **Outputs:** `image` (IMAGE, the composited sheet), `info` (STRING, JSON with the kept details, discard count, and settings used)

#### Prompt Variants (`SupersidePromptVariantsNode`)
Holds a pool of interchangeable prompt fragments and emits one. Blocks are separated by a line containing only `---`, and a block may open with a `# label` line that names it without becoming part of the text. Built for try-on generation, where one long instruction prompt stays fixed and only a short fragment - the pose - changes per run: the ten poses live in one node instead of ten copies of the long prompt.
- **Inputs:** `variants` (the pool), `mode` (random / cycle / fixed), `seed`, `index`
- **Outputs:** `text` (STRING, the block), `label` (STRING), `index` (INT, 1-based), `count` (INT)

`random` picks by seed, `cycle` emits block `seed mod count`, `fixed` emits block `index`. Set the seed widget to **increment** and use `cycle` to walk the whole pool one block per run; use `fixed` to sit on one block while you judge it. Every mode is a pure function of the inputs - there is no counter hidden in the node - so re-running a workflow reproduces the prompt it produced before, and `index`/`label` record which block was used.

#### Prompt Slots (`SupersidePromptSlotsNode`)
One long template with named holes in it. The template carries `{pose}`, `{spec}` and so on; each slot input fills the placeholder named by its key widget. Keeps a 4,000-character instruction prompt in one editable place while the parts that change per run - a pose fragment from Prompt Variants, a live SKU description from a vision node - arrive on wires.
- **Inputs:** `template`, `key_1`-`key_4` (default `pose`, `spec`, `slot3`, `slot4`) · optional: `slot_1`-`slot_4` (STRING inputs)
- **Outputs:** `prompt` (STRING), `info` (STRING)

An unfilled slot is removed rather than left as a literal `{pose}` for the model to read. `info` names every mismatch it finds - a placeholder nothing fills, a slot whose key the template never uses, a `{key}` left in the text - because a wire that silently does nothing is the failure worth catching.

#### Manual Detail Sheet (`SupersideManualDetailSheetNode`)
The manual counterpart to Smart Detail Sheet: instead of an AI choosing the detail crops, **you draw them yourself** on an interactive image preview built into the node. A row of numbered on/off buttons above the image turns each of up to 6 boxes on or off; every active box appears on the image, where you **drag it to move** and **scroll over it to resize**. An `aspect_ratio` dropdown sets the shape of every box - `1:1`, `4:5`, `2:3`, `9:16` or `16:9` (width:height); changing it reshapes all boxes in place, and drawing/resizing keeps that ratio. On run, the active boxes are cropped at the chosen ratio, upscaled locally (Lanczos), and composited alongside the original into the same product-spec-sheet layout as the Smart node (side column for portrait originals, row below for landscape/square). No AI detection and no API key - the node never leaves the machine. Boxes that land on a flat/blank area are discarded automatically.
- **Inputs:** `image` · optional: `aspect_ratio` (1:1 / 4:5 / 2:3 / 9:16 / 16:9, default 1:1), `crop_scale` (1-4x, default 2), `boxes` (internal - set by dragging on the preview; not meant to be edited by hand)
- **Outputs:** `image` (IMAGE, the composited sheet), `info` (STRING, JSON with the kept boxes, discard count, crop scale, and aspect ratio)

The widget shows an image from the moment you connect one, plus a live crop-preview thumbnail per active box so you can confirm each detail is inside its box before generating. Where the node feeding it is a compute node with no thumbnail of its own (Normalize Product, a resize), the widget walks back up the chain to the nearest node that has one - usually the LoadImage - and shows that, labelled *upstream preview* because a node in between may pad or reframe the image. After a run it swaps to the exact image it was handed and drops the label, and it remembers that across a workflow reload.

#### Normalize Product (`SupersideNormalizeProductNode`)
Places a catalogue product photo into a consistent frame so a fixed set of detail crops lands on the same spot across every SKU. It detects the product against the light catalogue background, then centers it with a fixed margin - so the product always occupies the same relative area, and fractional crop boxes (e.g. pre-positioned once in a Manual Detail Sheet per profile) stay aligned across the whole catalogue. In the default **keep resolution (pad)** mode it never downscales - it crops to the product and pads with the margin at native resolution, so there's no quality loss. No AI, no API key. Feed it into a Manual Detail Sheet whose boxes you've set once per profile (front / side / 3-4).
- **Inputs:** `image` · optional: `mode` (keep resolution (pad) / fixed canvas (scale), default keep resolution), `margin_percent` (default 8), `output_width` / `output_height` (fixed-canvas mode only, default 1024), `fit` (contain/width/height, fixed-canvas mode only), `background_hex` (empty = auto-match the photo's backdrop), `threshold` (product-vs-background sensitivity, default 12), `detect_pad_percent` (default 2)
- **Outputs:** `image` (IMAGE, normalized), `info` (STRING, JSON with the detected bbox, sizes, and settings used)

#### SKU Reference Sheet (`SupersideSkuReferenceSheetNode`)
Lays three or four product views out on one sheet at a single shared scale, with a DETAILS strip of close-ups. Connect `front` plus any of `side` / `three_quarter` / `three_quarter_additional`; the layout follows how many are wired - with four views the DETAILS strip becomes a band between the two rows, with three it takes the cell the missing view leaves free. Dividers separate the panels so a downstream editing model reads them as separate photographs rather than one blended image.

It replaces a chain of Normalize Product -> Manual Detail Sheet -> ImageStitch -> Resize, and the reason is not tidiness: that chain cannot hold one scale across the views. Each Normalize sizes its own canvas from its own product, and ImageStitch then matches edges by resizing a whole panel. Measured on one catalogue SKU the product was 2117 / 2105 / 2114 px wide across the three views - already consistent - but 754 / 808 / 891 px tall, so the canvases came out 897 / 961 / 1060 and the stitch rescaled them against each other. Seeing every view at once is what makes one pixels-per-unit possible, so a millimetre of frame is the same number of pixels in every panel.

With `auto_logo` on, the first DETAILS slot finds the brand mark by itself: Florence-2 proposes one candidate per view and the vision model picks the one that actually carries a mark. The two steps are both needed - the logo sits in a different place on different brands (printed on the lens and readable only head-on for one, an emblem on the temple visible only at an angle for another), and Florence returns no confidence to choose by. If it finds nothing, or no `api_key` is set, the slot is left out and the sheet is still produced.
The DETAILS strip fills three slots on its own. `BRIDGE` and `JOINT` are cut from the product box rather than detected, because they sit in the same place on any pair of glasses - asked to ground "the bridge between the two lenses", Florence returned the whole frame on 3 of 5 frames, since a bridge is part of a continuous structure with no edge of its own; the fixed fractions were right on 5 of 5, and across 11 frames `BRIDGE` was right 11/11 and `JOINT` 10/11. `JOINT` misses on wrap-around sports frames, whose temple sits further back than the outer corner - override that slot through `detail_boxes` for those. The logo is the opposite case and is detected, because its position moves by brand: on three brands it was found on the lens, on the temple and engraved on the bridge.
**Corner layout (`layout` = `corner`) - the product sheet for an edit model that redraws eyeglasses.** Settled on a 422-row eyewear review and the owner's sheet review (2026-11). Rows: `FRONT | SIDE`, then `3/4 | TEMPLE (SIDE VIEW)`, then the close-ups `CORNER: FRONT VIEW`, `CORNER: THREE-QUARTER VIEW`, `CORNER: SIDE VIEW`, `BRIDGE (FRONT VIEW)`, with large dark captions.

- **The frame at the same height in every main view.** Catalogue photos frame each view to fill the width, so one multiplier for all left the side ~17 % and the 3/4 ~13 % smaller than the front - and an edit model reads a smaller view as a smaller frame. The frame height in a view is its tallest product columns (the rim; temples are thin, 99th percentile); each view is scaled to the front's. The scales are in `info` as `view_scales`.
- **The close-ups are picked by the node** when `detail_boxes` is empty (the `auto_*` crops are skipped): the corner from the front (x 0-0.15, y 0-0.62), from the 3/4 view (the joint measured per product: where the run of tall columns - the front - ends; 8 % before to 26 % after it, ear tip ignored) and from the side (x 0-0.40, y 0.15-0.65); the bridge (front, x 0.34-0.66, y 0-0.55); and the **near temple only** - on a side view the lower one; per column past the front the lowest run of product pixels, so the far temple stays out. Assumes the near end piece on the left of the front view, the temple running right on the 3/4 view and the front on the left of the side view.
- **Floor shadows are left out of these measurements** (the frame height, the 3/4 joint, the temple crop). Catalogue shots with a soft shadow (`_shad_`) pass `background_threshold` in a grey band under the frame; it read as the near temple (an empty TEMPLE panel) and moved the 3/4 joint to the temple tip (Clearly Batch 5, 2026-11-09). Per column, a run of product pixels counts only if it gets as dark as 40 % of the frame's contrast somewhere: the shadow (~30-75) goes, clear acetate stays (its run holds the dark edge). Frames shot without a shadow are unchanged.

**Two sheets with one job each (`layout` = `views` and `layout` = `details`, owner 2026-12-15).** Built for an edit model that gets the product as two images: one sheet of general views, one sheet of details. Use two nodes on the same views, one per layout.

- **`views`** - FRONT, SIDE, 3/4 only, no close-ups, no API call. **One shared scale**: the general views keep the same proportion between them, because an edit model given the frame at different sizes reads them as different frames. Catalogue views are shot at one scale (measured on 5 SKUs: the front and 3/4 frames within 1 % in height), so the views are not rescaled against each other - the corner layout's equal-frame-height factor is not used here, it read the side view's floor reflection and a rimless front's faint lens edge as frame (0rx8724: the side came out at 0.4x).
- **`details`** - the zooms only: the corner from the front, from the 3/4 view and from the side (hinge, end piece, the joint with the temple, its outer face and lettering), the temple to its tip, the bridge and nose pads, and the brand logo when `auto_logo` is on. Each zoom is enlarged by its own amount, so its caption says so and names the area and the view: `ZOOM - HINGE AND OUTER FACE OF THE TEMPLE, SEEN FROM THE SIDE`. A caption that does not fit its cell is set smaller.
- **On a square canvas both fill the square.** Every split of the items into consecutive rows is tried; `views` keeps the one with the largest shared scale, `details` the one with the largest product of the zooms' areas (no zoom is shrunk to make another huge). Height a row cannot use goes to its cells as white margin, not to a grey band (the `standard` layout on a 5000 px square was ~60 % grey; these are ~3 %).

**Square canvas (`canvas` = `square`).** A square document of `max_long_side` x `max_long_side` (5000 x 5000 by default), laid out at that size - not an enlarged 2600 px sheet. The close-ups fill the space left, 4, 3 or 2 to a row, whichever shows them largest. Nothing is stretched or cropped. Note: an edit model with a pixel cap (GPT Image 2: ~8 MP, ~2880 px square) scales a 5000 px sheet down on its side.
- **Inputs:** `front` · optional: `side`, `three_quarter`, `three_quarter_additional`, `max_long_side` (default 5000), `margin_percent` (default 6), `gap_px` (divider width, default 14), `background_threshold` (default 12), `detail_boxes` (JSON list of `{view, x1, y1, x2, y2, caption}`, fractions of that view's product box), `auto_bridge` (default ON), `auto_joint` (default ON), `auto_logo` (default OFF), `layout` (`standard` / `corner` / `views` / `details`, default standard), `canvas` (`fit` / `square`, default fit), `api_key` (only for `auto_logo`)
- **Outputs:** `image` (IMAGE, the sheet), `info` (STRING, JSON with the views used, the shared scale, the detail captions and the final size)

### Product sheet pipeline (any product, from one photo)

Four nodes that share one folder per product. Research runs once per product; the sheet can then be rebuilt freely.
Built on a three-product kitchen POC (2026-11). Status: the sheet built from a hand-approved plan matches what the owner
approved; the fully automatic plan is usable but still weaker (see the limits under Product Sheet).

Folder inputs have a button that opens the Windows file dialog on the machine running ComfyUI: **Choose save folder...**
(folder dialog) where a new product is saved, **Browse product folder...** (the ordinary Open dialog, with thumbnails -
pick any file inside the product folder) where an existing one is read. Type the path when ComfyUI is remote.

#### Product Research (`SupersideProductResearchNode`)
Step 1. Give it a photo of a product, or a link to it, and if you know them the brand and model. It identifies the
product, finds web pages that show it (an LLM with web search, plus any links you paste), runs an image search
(open-source `ddgs`, no key, no cost), downloads the photos, tags
every photo (view, state, parts, clean or not, same colour or not) and writes a PRODUCT INFO text for prompts. Nothing is
discarded: every photo stays in the folder with its tags; photos of another colour or model are kept and never used. The
contact sheet output shows every photo found, the usable ones first.

- **Write the model in `product_hint` when you know it.** Makers sell near-identical models under different numbers; from a
  photo alone the first test named a sibling model with "high" confidence. The report lists look-alikes.
- **Some shops refuse automated clients.** Such pages are skipped, never worked around; give other links in `source_urls`.
  Nothing is fetched from a site that states it does not allow automated agents, pages or image servers
  (`REFUSED_HOSTS` in `product_sheet_core.py`); the report counts what was left out.
- **Categories.** Every photo is tagged into one category: product alone (front, 3/4, side, back, top), controls
  close-up, logo close-up, other details, accessories, product with accessories, in hand, in use, packaging,
  infographic. A required category that came back empty (controls, logo, in hand, accessories, product alone) is
  searched for by name once. The `contact_sheet` output and `contact_sheet_by_category.jpg` show the photos grouped by
  category, empty ones marked; `categories.json` lists them. The sheet fills each panel from its own category first,
  cuts a close-up from a PRODUCT ALONE photo when the category is empty, and generates only as a last resort.
  Measured on one hair dryer: no real close-up of its buttons or logo exists on the open web, so both were cut.
- **One model, one finish.** Makers sell near-identical models and shops reuse each other's pictures; a vision model
  cannot tell them apart. Two checks that do not depend on it: a photo whose file name carries another model number
  of the same family (`ab70x` for an AB-60) is kept but not used; and the lightness of the product's body is
  measured in every whole-product photo on a plain background - when the photos fall into two groups (brushed steel
  and black stainless), the group of the input photo, or the larger group when there is no input photo, is the
  product's finish. Limit: a photo of another finish taken in a room is not measured and can still get through.
- **Colour layer.** When the sheet is built, every whole view is measured again once it sits on white. One whose
  finish is far from the product's finish, or that could not be put on white at all, is replaced by another real
  photo of the right finish, or dropped. This catches what the research step cannot measure: a photo of another
  finish taken against a dark background.
- **Tested on references it had never seen (2026-11-11), from a name only:** a second coffee maker, a second air
  fryer oven, a second cookware set and a basket air fryer. Each produced a sheet in 6 to 9 minutes; none passed the
  final QA without a flag, so a person still has to look at the sheet before it is used.
- **Image search.** Needs the `ddgs` package (in `requirements.txt`; ComfyUI Manager installs it with the node). If it
  is missing the node still runs on page search alone and the report says so. Measured on one product: 13 photos tagged
  without it, 42 with it - many of them marketing pictures, which the tagger keeps as reference only.
- **Inputs:** `api_key` - optional: `image`, `product_hint`, `source_urls` (links, one per line), `output_dir` (empty =
  `output/product_sheets/<brand_model>`), `search_pages` (default 8), `min_images` (40), `max_images` (80),
  `min_image_side` (700), `llm_model`, `tag_model`, `search_model`, `image_search` (on)
- **Outputs:** `product_dir` (STRING), `product_info` (STRING), `contact_sheet` (IMAGE), `report` (STRING),
  `scene_prompt` (STRING)
- **Saved in `product_dir`:** `images/`, `not_product/`, `product.json`, `image_tags.json`, `product_info.txt`,
  `scene_prompt.txt`, `research_report.txt`; `product.json` also holds the product `profile`

#### Product Sheet (`SupersideProductSheetNode`)
Step 2. Builds one square reference sheet (5000 x 5000 by default) from a researched folder. A vision LLM fills a fixed
list of slots with the best photo for each; code frames every picture, packs the sheet and checks it before returning it.

- **What a sheet is made of** (settled on the owner's mark-up of the oven sheet): the whole product first and largest;
  one close-up of all the controls with every label; a second control close-up only for a small group that is easy to
  miss; the product open, large, plus a closer view of the open area. Fewer, larger panels: 6 to 9. Removable parts alone
  are off unless `include_parts` is on.
- **Modes.** `real`: photographs only. `mixed` (default): photographs for whole views, controls and labels, and a
  generated clean view only where no clean photograph exists, captioned `(GENERATED)`. `generated`: every panel generated.
  A generated view keeps shape and parts but redraws small printed labels wrong, so label close-ups always come from a
  photograph. A state photo with food, hands or props is not placed: it becomes the reference of a generated clean view.
- **Why the LLM does not crop or lay out.** Asked for crop boxes it was 5-10 % off - a cut dial - with or without a review
  pass, on two model families; asked for a layout it left half the sheet empty. Whole views are framed by code (plain
  backgrounds are trimmed, busy ones cut out with background removal). The layout tries every way of cutting the ordered
  panels into rows and keeps the one that puts the most picture on the sheet, whole views in the tallest rows.
- **Hierarchy (owner's rule, 2026-11-11, for every product).** 1) the product itself, alone, complete and large, on
  plain white; 2) close-ups of its own details - controls and logo are required; 3) its accessories, together and
  smaller than the product; 4) the product in a hand or with a person. Panels are ordered and sized in that order, the
  product row takes at most half the sheet, and no row is taller than the one above it.
- **No view twice (owner's rule, 2026-11-11).** The same front view was on one sheet four times: once whole and three
  times as loose "close-ups" cut from it. Now a panel is dropped when it is cut from a photo already shown whole and
  covers more than a quarter of it, when it shares most of its area with another cut of the same photo, or when it
  simply looks the same as a panel already kept. Panels are judged in the order of the hierarchy, so the product
  whole stays and the repeat goes.
- **Every panel shows something new (owner's rule, 2026-11-11).** The product alone is shown once per angle (the
  tagger records the angle the product is seen from in every photo). Accessories get a panel of their own without
  the product in it: a photo of the product with its accessories is dropped when the accessories already have a
  panel; otherwise the accessories are cut out of it; if they cannot be cut apart, that photo stays and the
  product-alone view from the same angle goes. A product that is itself a set of pieces is left alone. The final QA
  never deletes the last panel of its kind.
- **Close-ups are tight.** To find the controls or the logo in a photo the model is shown the product under a numbered
  grid and names the cells; asked for coordinates it was 5-10 % off and missed a small button altogether. Each group
  of cells becomes one cut; a cut larger than a fifth of the photo is refused.
- **One set of rules, a profile per product.** There is no rulebook per category: that would not scale to the next
  product and the rulebooks would end up contradicting each other. Every product gets a small profile of traits -
  `handheld`, `opens`, `has_controls`, `has_accessories`, `is_set` - decided once by an LLM from the product info,
  saved in `product.json` (edit it there to correct it) and read by the planner, the gates and the final QA. A trait
  that is off removes its slot: no controls close-up for cookware, no open state for a hair dryer, the in-hand panel
  required only for products held in the hand. A set of pieces is treated as the product itself. Before the profile
  existed the final QA asked every sheet for "the product in a hand", which an oven can never satisfy.
- **Composition, counted.** `product_spec.json` lists what the product is made of: parts with their count, where
  they sit and what is printed on them ("4 knobs ... Temperature knob reads: Warm, 250, 300 ..."), accessories,
  materials and the sizes the maker states (never estimated). Product Research writes it and puts its one-line
  summary first in the product info, so every prompt carries the counts; the final QA is told the counts too.
- **Text on the sheet (`spec_panel`, on by default; owner, 2026-11-11: "the aim is pictures, text fills the white
  above or below").** The collage is pictures only; no panel is given to text. After the layout, the white left in
  each cell around its picture is measured and the text is written there, at the minimum readable size: on the
  product sheet what it is made of, sizes, materials and parts; on the details sheet what each control reads, the
  accessories and the materials. A heading is only written when its first item fits under it; what does not fit is
  left out and counted in `report.text`. When the maker states sizes, dimension lines are drawn in the margins of
  the front view itself. Text never sits over a photograph.
- **Collage without wasted white (owner's rule).** Rows alone leave a 16:9 sheet half white, so several arrangements
  are drawn - rows, and the first panel large with the others stacked beside it in pairs or threes - and the one with
  the most picture that keeps the whole views at least 40 % of the sheet is kept. In-use scenes and texture patches
  are cropped to fill their cell, pale studio gradients are trimmed, and a sheet whose pictures cover less than 40 %
  of it is flagged G2 (hand-approved sheets measure 55-58 %).
- **At least three uses on the in-use sheet (owner, 2026-11-11).** Real in-use photos come first. When Product
  Research found fewer than three, the text model lists distinct, realistic uses of this product (saved in
  `use_cases.json`, so a rerun does not ask again) and one image of each is generated from the product's own whole
  views and checked like any generated panel. A sheet that still shows fewer than three is flagged U1.
- **One texture per material.** The details sheet shows a square patch of each main material (up to three). A vision
  model names the grid cells where the material is; the patch is measured only inside them (even surface, few strong
  edges); its colour must fit the material (black is dark, steel is grey); and a check model must see only that
  material in it - no knob, text or edge. Up to three patches in each of four photos are tried before it gives up.
- **Close-ups photo by photo.** A logo, control or detail cut is tried in up to five real photos - photos of single
  pieces and other close-ups first, then the whole product - until one passes the check, so a logo that is tiny in a
  photo of a whole cookware set is looked for on a single piece.
- **Generated uses keep the real finish.** The image model is given the product's materials and told not to recolour
  or coat it, and the check is told them too (a stainless pan once came back with a black non-stick inside).
- **`format`: 1:1 or 16:9.** In 16:9 `size` is the width.
- **`variant`: all in one, product, details or in use.** Connect the node three times to the same `product_dir` for
  the full set (the workflow `example_workflows/product_SET_research_three_sheets_render.json` does this; ComfyUI
  lists it under this pack's templates): **product** is the whole
  product, its counted parts and its sizes; **details** is the control close-ups, the logo, a texture patch of the
  main material and the accessories; **in use** is the product being used, real photos kept with their scene. The
  three share one plan and one set of generated views, so they agree with each other and the second and third cost
  only their checks. Each is saved as `sheet_<mode>_<variant>.png` with its own `_info.json`, and the gates and the
  final QA judge each against what it is for (a details sheet is not asked for a whole view).
- **Legibility at model size (owner, 2026-11-11).** An image model scales its input to fit about 1536 patches of
  32 x 32 px: a square sheet is seen at about 1248 x 1248, a 16:9 sheet at about 1664 x 928, and text under about
  12-16 px at that size cannot be read. So every text drawn on a sheet (title, captions, the composition panel,
  dimension labels) is sized to be at least 16 px at model size - text is cut, never shrunk below that - and text
  panels are drawn for their exact cell after the layout. Then the sheet is scaled to model size and a vision model
  transcribes the labels printed on the product; they are compared with the composition. If fewer than 60 % read,
  the control panel is given more room and the sheet is checked again; the result is in `gates.legibility` and a
  details or all-in-one sheet that still fails is flagged L2.
- **Same angle.** Two whole views with the same outline are the same angle, whatever their tags say: one goes.
- **Always on white.** Any panel whose border is not near white (a flat colour, a gradient, a room) has its background
  removed, the in-use photo included (the hand stays). Cut-outs are kept in `clean/` so they are paid for once.
- **Close-ups are cut, not generated.** Asked for a close-up from whole-product references the image model returned
  the whole product again, or a collage. Controls and logo are located in the largest real photo of the whole product
  and cut from it; this happens even when the planner did not ask for them. The cut is still loose (known limit).
- **QA.** A panel the check refuses is made again once with the reason (generated views) or cut from a real photo
  (close-ups). Then a vision model judges the finished sheet against the hierarchy; its findings are in `info` under
  `gates.qa` and stop a `strict` run. The checks delete generated pictures only: their verdicts on real photos
  changed from run to run, so a real photo is reported, never deleted.
- **Hard gates.** The first automatic sheet showed a second colour of the product, panels that did not match their
  caption, parts cut in half, marketing text and food. Now: whole views take at least 40 % of the sheet and nothing is
  larger than the largest whole view; a subject cut off by the edge of its source photo is refused; every finished panel is
  checked against its caption by a second model and removed if it shows something else; other colours are never placed;
  empty slots are reported in `info` as missing rather than filled with something else. With `strict` on, a sheet that
  fails a gate is not returned (a copy is saved as `sheet_<mode>_REJECTED.png`).
- **Known limits.** The control close-up is still cut from the front photograph by an LLM box (bounded, then fitted by
  looking at the result): it can include more than the controls. The automatic plan finds fewer open states than a
  hand-made one. A saved `sheet_plan_<mode>.json` can be edited by hand and is reused while `reuse_plan` is on.
- **Inputs:** `product_dir`, `api_key` - optional: `mode`, `max_generated` (6; each new view is one GPT Image 2.5 Sunburst
  call at quality high), `isolate_busy_photos`, `size`, `llm_model`, `check_model`, `reuse_plan`, `strict`, `include_parts`,
  `format` (1:1), `variant` (all in one), `spec_panel` (on)
- **Outputs:** `sheet` (IMAGE), `product_info` (STRING), `info` (STRING, JSON: gates with the QA findings, notes,
  panels), `scene_prompt` (STRING: one scene of the product in real use, for the render step)
- **Saved in `product_dir`:** `sheet_<mode>.png`, `sheet_<mode>_info.json`, `sheet_plan_<mode>.json`, `generated/`,
  `clean/` (photos with the background removed)
- **After changing the photos in a folder,** turn `reuse_plan` off once: a saved plan is reused as it is.

#### Product Sheet (one step) (`SupersideProductSheetAutoNode`)
Research and Sheet in a single node, for when nobody needs to look at the photos in between: photo in, sheet and PRODUCT
INFO out. It researches only when the folder has not been researched yet (or `redo_research` is on), so a second Run
rebuilds the sheet without searching again. Prefer the two separate nodes when the photos should be reviewed first.
- **Inputs:** `api_key` - optional: `image`, `product_hint`, `source_urls`, `output_dir`, `mode`, `max_generated`,
  `redo_research`, `strict`
- **Outputs:** `sheet` (IMAGE), `product_info` (STRING), `product_dir` (STRING), `report` (STRING),
  `scene_prompt` (STRING)

#### Product Video Reference (`SupersideProductVideoReferenceNode`)
Optional step 3, for video models that accept a video reference. Finds videos of the product in use (your links, or a
YouTube search), samples a frame every few seconds, has a cheap vision model say what happens in each, merges frames with
the same action into segments, cuts the best into silent clips and builds two ~20 s edits (overview, hands-on actions).
On the POC, 712 frames from 4 videos cost about $0.35 to read and gave 28 clips in 7 action groups. The footage belongs to
its authors: internal reference only. Needs `yt-dlp` and `ffmpeg` on PATH. Searching and downloading from inside the node
has not been exercised yet; cutting from videos already in `product_dir/videos` has.

- **Inputs:** `product_dir`, `api_key` - optional: `video_urls`, `search_videos` (3), `max_video_minutes` (12),
  `seconds_between_frames` (2), `edit_seconds` (20), `tag_model`
- **Outputs:** `edit_overview_path` (STRING), `video_refs_dir` (STRING), `storyboard` (IMAGE), `report` (STRING)
- **Saved in `product_dir/video_refs`:** `ref_NN_<action>.mp4` + `.jpg`, `index.json`, `edit_A_overview.mp4`,
  `edit_B_actions.mp4`, `edits.json`

### Image utilities (no API key needed)

#### Resize To Match (`SupersideResizeToMatchNode`)
Resizes an image (and optionally a mask) to exactly match a reference image's width/height - a pure full-frame resize, no cropping or repositioning, so there's no coordinate drift. No-ops if the sizes already match. Built for closing a full-frame generate-at-working-resolution pipeline: generate/composite at a smaller working resolution (e.g. via `Superside Image Scale To Total Pixels`), then resize the result (and its mask) back up to the true original size for the final composite - regardless of what working resolution was used upstream.
- **Inputs:** `image`, `reference_image` · optional: `mask`, `upscale_method` (lanczos/bicubic/bilinear/nearest, default lanczos)
- **Outputs:** `image` (IMAGE), `mask` (MASK)

#### Resize (Long Side) (`SupersideResizeLongSideNode`)
Scales an image so its longest side hits a target size, preserving aspect ratio - handy for capping the biggest dimension of catalogue images before further processing.
- **Inputs:** `image`, `max_long_side` (default 2048) · optional: `only_downscale` (default ON - only shrink, never enlarge; OFF forces the long side to exactly the target), `resample` (lanczos/bicubic/bilinear/nearest, default lanczos)
- **Outputs:** `image` (IMAGE), `width` (INT), `height` (INT)

#### Color Grading (`SupersideColorGradingNode`)
Local color grading: brightness, contrast, saturation (multiplicative factors, 1.0 = no change) plus additive per-channel R/G/B offsets. No API, no model call. Alpha is preserved.
- **Inputs:** `image`, `brightness` (0-3, default 1), `contrast` (0-3, default 1), `saturation` (0-3, default 1), `R`/`G`/`B` (-255 to 255 offset, default 0)
- **Outputs:** `image` (IMAGE)

#### Color Match (`SupersideColorMatchNode`)
Transfers the color character of a **reference** image onto another image (Reinhard mean/std transfer in LAB or RGB). The right fix for generative color drift when you still have the clean original: set `image` = the drifted edit and `reference` = the original, and it pulls skin/hair/lighting back toward the source. Works even when pose/framing changed, since it matches global statistics, not pixels. `ignore_background` measures color from the subject only (not the large white backdrop) and leaves the background untouched — ideal for catalogue shots on white. For deep NB2 pipelines where `reference` isn't a perfect clean original (or the subject mask is small/noisy), `nb2_passes_since_reference` > 0 applies a study-derived directional pre-correction (hue rotated back from red, saturation trimmed, brightness lifted, RGB curve nudged — per-pass averages from the NB2 color-drift study) to the subject *before* the Reinhard match, so the match has less residual drift to work against. Leave it at 0 (default) for the normal case; the output is then byte-for-byte identical to before this input existed.
- **Inputs:** `image`, `reference` · optional: `strength` (0-1, default 1), `method` (LAB (Reinhard) / RGB), `match_luminance` (default ON — also matches brightness/contrast), `ignore_background` (default ON), `nb2_passes_since_reference` (default 0 = off), `nb2_bias_strength` (default 1.0, scales that pre-correction)
- **Outputs:** `image` (IMAGE)

#### White Balance (`SupersideWhiteBalanceNode`)
Neutralizes a color cast by calibrating RGB from a neutral/white reference - built for the warm/red **color drift that accumulates when you run an image through a generative editor repeatedly** (e.g. Nano Banana Pro/V2). Measures a reference and rescales each channel so "white" reads as white again, preserving brightness. Local, no API key.
- **Inputs:** `image`, `mode` (manual_sample / auto_white_patch / gray_world) · optional: `sample_x`, `sample_y`, `sample_size` (manual patch position/size), `auto_percentile` (auto mode), `strength` (0-1, default 1), `preserve_luminance` (default ON)
- **Outputs:** `image` (IMAGE)
- **Tip:** `manual_sample` is the most reliable - point `sample_x`/`sample_y` at an area you know should be white/neutral (e.g. a catalogue's white background).

#### Crop to Size (anchored) (`SupersideCropToSizeNode`)
Force an image to exact pixel dimensions, choosing which part survives. Scales by a single factor until the image covers the target, then cuts - so the result is always exactly the requested size and **never** squashed. Use it for a format the model cannot generate: Grok Imagine's `aspect_ratio` has no 4:5, so generate 3:4 (the nearest taller ratio) and crop 6% of the height here. Cropping to 4:5 from 1:1 instead would throw away 20% of the width.
`anchor` is the full 3x3 grid (`center`, `top-center`, `bottom-center`, `middle-left`, `middle-right`, and the four corners) and picks the part that stays put - `top-center` keeps the head in a portrait, `center` shaves the crown and the chin equally. The bare edge names (`top`, `left`, ...) are still accepted. `fit` can be set to `crop only` to cut the pixel rectangle without any scaling (a source smaller than the target then stays at its own size rather than being padded). An optional `mask` is cropped with identical geometry so it stays aligned.
- **Inputs:** `image`, `target_width`, `target_height`, `anchor` (9 positions) · optional: `fit` (`cover` / `crop only`), `mask`, `resample`
- **Outputs:** `image` (IMAGE), `mask` (MASK), `width` (INT), `height` (INT)

### Cost reporting

#### Fal Cost Report (`SupersideFalCostReportNode`)
Adds up every fal.ai call made by Superside nodes and prints the cost breakdown on the node. See [Cost tracking](#cost-tracking) for how pricing works and which endpoints cannot be priced.
- **Inputs:** `scope` (`this run` / `session (since ComfyUI started)`) · optional: `after_image` (IMAGE, wire your last image here so this node runs last), `after_text` (STRING), `clear_after_report`
- **Outputs:** `report` (STRING), `total_usd` (FLOAT), `calls` (INT)

### Utility (no API key needed)

These nodes make no fal.ai calls, so they don't have an `api_key` input.

#### Prompt Box (`SupersidePromptBoxNode`)
A simple text box - write a prompt, connect the STRING output anywhere. Displays the text in the node UI.
- **Inputs:** `prompt`
- **Outputs:** `prompt` (STRING)

#### Prompt Splitter (`SupersidePromptSplitterNode`)
Splits one prompt into up to 10 separate STRING outputs using a separator symbol - useful for feeding individual prompts into multi-image nodes.
- **Inputs:** `prompt`, `separator` (default `*`)
- **Outputs:** `text_1` ... `text_10` (STRING)

### Core / infrastructure equivalents (no fal.ai dependency)

In-house reimplementations of core ComfyUI nodes and a handful of small third-party utility nodes, so a workflow built entirely from this package has no dependency on any other custom_nodes package (or on core ComfyUI's own node set) for these basic operations. Each is a faithful, same-contract replacement (same inputs/outputs/widgets) for the node it replaces:

| Superside node | Replaces | Package replaced |
|---|---|---|
| `SupersideLoadImageNode` | `LoadImage` | core ComfyUI |
| `SupersideSaveImageNode` | `SaveImage` | core ComfyUI |
| `SupersidePreviewImageNode` | `PreviewImage` | core ComfyUI |
| `SupersideImageScaleToTotalPixelsNode` | `ImageScaleToTotalPixels` | core ComfyUI |
| `SupersideImageCompositeMaskedNode` | `ImageCompositeMasked` | core ComfyUI |
| `SupersideMaskToImageNode` | `MaskToImage` | core ComfyUI |
| `SupersideMaskPreviewNode` | `MaskPreview+` | comfyui_essentials |
| `SupersideGrowMaskWithBlurNode` | `GrowMaskWithBlur` | comfyui-kjnodes |
| `SupersideCutByMaskNode` | `Cut By Mask` | masquerade-nodes-comfyui |
| `SupersideCombinePromptNode` | `CR Combine Prompt` | ComfyUI_Comfyroll_CustomNodes |
| `SupersideImageCompareNode` | `CR Simple Image Compare` | ComfyUI_Comfyroll_CustomNodes |
| `SupersideImageComparerNode` | `Image Comparer (rgthree)` | rgthree-comfy (simplified: static side-by-side, no interactive slider - that requires the original's frontend JS widget) |
| `SupersideLoadImagesFromFolderNode` | `Load Images From Folder (KJ)` | comfyui-kjnodes |
| `SupersideTextPreviewNode` | `Text Preview Node` | superside-utility-nodes (sibling package) |

`SupersideGrowMaskWithBlurNode` grows or shrinks by more than 8 px in one pass instead of one pixel per step, so a large `expand` costs the same as a small one: `expand 4096` on a 2048 px mask takes under a second instead of about two minutes. The output is identical to the step-by-step version (checked on 784 grey and binary cases, both kernels, both signs).

## Package layout

```
comfyui-superside-nodes/
├── __init__.py                # Node registration (NODE_CLASS_MAPPINGS, etc.)
├── modules/
│   ├── base_node.py            # SupersideFalNode, ImageProcessingMixin, APIClientMixin, API_KEY_INPUT_SPEC
│   ├── fal_pricing.py          # fal price table per endpoint + cost estimators (`--check` for price drift)
│   ├── fal_cost_ledger.py      # In-memory record of every fal call and its cost
│   └── <node files>
├── web/js/show_text.js        # Read-only result-text display widget for select nodes
├── web/js/price_note.js       # Draws each node's fal price under the node
├── web/js/folder_picker.js    # Browse buttons of the product nodes (modules/folder_picker.py + .ps1)
├── requirements.txt
└── README.md
```

## Architecture notes

- **`SupersideFalNode.get_client(api_key)`** builds a `fal_client.SyncClient(key=api_key)` scoped to that single call - no global environment mutation, so multiple nodes with different keys never interfere with each other.
- **`ImageProcessingMixin`** handles tensor→PNG upload and API-response→tensor conversion.
- **`VideoProcessingMixin`** does the same for ComfyUI's native VIDEO type (`comfy_api.latest.InputImpl.VideoFromFile`) - video nodes accept a `LoadVideo` output directly and return a VIDEO connectable to `SaveVideo`/`PreviewVideo`, with no manual URL copying required.
- **`APIClientMixin.call_api(client, endpoint, arguments)`** picks synchronous vs. queued execution automatically based on the endpoint - slow endpoints (GPT Image 2, Seedream V5 Pro/V4.5, Gemini Omni Flash) go through fal.ai's queue via `subscribe()` with a bounded client-side timeout, since a single long-held connection is prone to mid-flight disconnects on multi-minute generations; everything else uses the faster synchronous path.
- All nodes are registered under the **Superside** category.
