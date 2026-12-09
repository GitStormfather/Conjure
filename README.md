# Conjure

**Say what you want in plain words. Get a good picture or video. All on your own PC.**

Conjure is a simple, local alternative to online image and video makers such as Grok Imagine. You type an ordinary
request ("a lighthouse at dusk, waves crashing", "make the fox yawn"), choose Image or Video, and press Make.
Conjure does the expert part for you:

- it picks a suitable model from the ones you have in ComfyUI and builds the workflow itself - there are no
  built-in workflows; it learns what works on your computer and reuses it;
- it turns your words into a proper prompt in the exact style that model needs (tags, sentences, special quality
  tags), learned from real prompts people wrote for that exact model;
- a local AI checks every result against what you asked for and for flaws, and Conjure improves the prompt and the
  settings and tries again until the result is good.

No account, no upload, no credits: everything runs on your own computer, with the models you choose.

## What it does

- **Images and videos.** Choose Image or Video; for videos, choose the length. Pick a shape (1:1, 16:9, 9:16, 4:3, 3:4)
  or leave it on Auto - sizes are rounded to what each model works best at.
- **Plain words in, proper prompt out.** You never need to learn a model's prompt syntax. Conjure finds your model
  file on Civitai and learns its format from the prompts of its most-liked images (tags or sentences, the quality
  tags they all start with, the usual negative prompt). For anime models trained on Danbooru tags, your words become
  real Danbooru tags. Models that are not on Civitai fall back to a web guide
  (checked to be about the right kind of model) and ComfyUI's official examples.
- **Builds its own workflows, and learns.** Your local AI wires each workflow from the nodes and model files ComfyUI
  reports (a quantized GGUF file works like any other), using ComfyUI's own example workflows and what it reads online
  as references. A workflow that makes a passing result is kept as a recipe for that model and job, and the next
  request starts from it. A recipe that keeps missing (or whose results you Disagree with) is marked weak, and the
  builder changes it; a better version replaces it. Recipes are kept on your computer in `recipes.json`.
- **Prefers what is fast on your PC.** It measures how long each model takes per picture or clip, and when two
  installed models can both do a job well it picks the clearly faster one (and switches mid-run if one has already
  proven itself at the same job several times faster). Speed LoRAs (turbo / lightning / hyper...) are offered to the
  builder as an option only; if the checker finds the pictures clearly worse with one, it is taken out and not used
  with that model again (setting `turbo_min_quality`). When it starts from a workflow that already does the job, it
  only writes the new prompt instead of rebuilding step by step, so a run reaches its first pictures in about a minute.
- **Uses your LoRAs.** It reads what each installed LoRA was made for (its Civitai page, found by the file's fingerprint)
  and adds the ones that fit the chosen model and match what you asked for.
- **Looks for help when it is stuck.** When the scores stay below the pass score and stop improving, it searches Civitai
  for a LoRA (or checkpoint) made for what keeps failing and offers it - a download button, never automatic; the run
  carries on without it if you skip it (only a few search words and the base model's name are sent). A run that ends
  below the pass score proposes a plan for the next run (another installed model, LoRAs, a download, other wording),
  which **Run this plan** starts.
- **Edit pictures, or bring them to life.** Any picture (one it made, or one of yours) can be edited, or be the first
  frame of a new video. Editing uses an installed model that edits (Qwen Image 2.1, Qwen-Image-Edit, Flux Kontext...),
  found from how its workflow feeds your picture to the model, if there is one, and
  offers to download one if not; without one, an image model that draws in the picture's style redraws it
  (image-to-image).
- **Quality you can see the reasons for.** Every result gets a score, and *Why this score* explains it: how well it
  matches your request, any flaws found, and (for videos with sound) what the sound check heard. Disagree with a score
  and say why, and the checker learns your standards.
- **Asks before downloading.** If no installed model can do what you asked, it shows which model to get and a button
  that downloads it into the right ComfyUI folder - only when you press it.
- **Live progress.** The window shows the current step: what the builder is doing, which picture is being made (with the
  sampler's step) and which one the judge is looking at.
- **Library.** Earlier results, their scores and prompts, ready to reuse.

## What you need

- Windows 10 or 11 (64-bit)
- A graphics card with enough memory for the models you use. NVIDIA works best; 12-16 GB is comfortable for video.
- Disk space: the program itself is small; ComfyUI, LM Studio and the AI models are several GB each.

You do **not** need ComfyUI, LM Studio or Python installed beforehand: the setup finds what you already have and
installs only what is missing.

## Install

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it into a folder of your choice.
2. Double-click **`Setup.bat`**.

The setup:

- **Python:** uses a Python 3.10-3.13 that is already on your computer, preferring the one that already has the most of
  the libraries this program needs. If there is none, it offers to install Python into a folder you pick.
- **ComfyUI:** asks whether you already have it. If you do, it looks for it (Desktop app, Portable, or your own install)
  and asks you to point at it if it cannot find it. If you don't, it downloads ComfyUI Portable from ComfyUI's GitHub
  page (the right build for your graphics card) and unpacks it where you choose.
- **LM Studio:** the same: finds your install, or installs LM Studio into the folder you choose. The judge needs a
  model that can see images; if you have none, the setup can download one with LM Studio.
- **Python libraries:** anything your Python, or ComfyUI's own Python, already has is used as it is; only missing
  libraries are installed. Sound judging (PyTorch, speech and sound recognition) is optional.
- **ffmpeg** (to look at videos): uses yours if you have one, or offers to download it.

Nothing is downloaded without asking first. You can run `Setup.bat` again at any time (or *Settings > Run setup again*
in the program) to change any of it.

## Use

Double-click **`Conjure.bat`** (or the desktop shortcut the setup made).

- Type what you want, choose **Image** or **Video**, and press **Make** (or Enter; Shift+Enter starts a new line).
- Results appear as they are made. Click one to see it, **Why this score**, and the prompt the model got.
- **+ Picture** adds a picture of your own. With **Image** chosen it is edited as you describe; with **Video** the
  video starts from it.
- **Edit this picture** / **Make a video from this picture** do the same with the selected result.
- **Disagree** (next to *Why this score*): give the score you would have given and say why. The judge reads your
  corrections before scoring later results, so it learns what you count as a problem. They are kept on your computer
  in `judge_feedback.json`; open the dialog again to change or remove one. While the run is still going, your score
  replaces the judge's once it finishes the round it is on: it decides the best result and whether the run passes, and
  the next round is planned from what you said. Scoring a result lower than the judge did also takes back the win of
  the recipe that made it.
- **Stop** ends a run cleanly: ComfyUI and the AI models are shut down, and everything made so far is kept.
- **Activity** shows the full log. **Settings** has the number of rounds, results per round, pass score and more.

Results are saved in the `runs` folder.

### Command line

```
Conjure_CLI.bat --prompt "a lighthouse at dusk, waves crashing" --video --set video_seconds=8 --set aspect_ratio=9:16
Conjure_CLI.bat --prompt "the fox yawns, snow falls" --video --start-image path\to\picture.png
Conjure_CLI.bat --prompt "put a green scarf on the fox" --edit-image path\to\picture.png
Conjure_CLI.bat --check
```

`--set KEY=VALUE` changes one setting for one run. Your settings are in `comfy_judge_settings.py` (made by the setup);
every setting is explained at the top of `comfy_judge_loop.py`.

## Privacy

Images, videos, prompts and the judge all stay on your computer. The program connects to the internet only to:

- download things you agreed to (Python, ComfyUI, LM Studio, models, ffmpeg, libraries);
- look up how to prompt each model you use (a web search, once per model; the answer is kept in `syntax_guides.json`);
- look up how to wire a model that has no working workflow yet (a web search, once per model; kept in `recipes.json`);
- find each model file you use on Civitai by its fingerprint (SHA-256) and read the prompts of its most-liked
  safe-for-work images, so prompts follow the format people who use that exact model write. Only the fingerprint is
  sent; results are kept in `civitai_cache.json`;
- download Danbooru's public tag list once (`tags_danbooru.json`, about 1.5 MB), so prompts for anime models trained
  on Danbooru tags (Pony, Illustrious, NoobAI...) use tags that really exist. Only the list is fetched; your prompts
  are not sent.

Set `"research_syntax": "never"` in the settings to stay fully offline.

## Files

| File | What it is |
|---|---|
| `Setup.bat`, `setup/`, `setup_wizard.py` | the setup |
| `Conjure.bat`, `comfy_judge_gui.py` | the program's window |
| `Conjure_CLI.bat`, `comfy_judge_loop.py` | the engine (also usable from the command line) |
| `comfy_agent.py`, `comfy_builder.py`, `comfy_templates.py`, `comfy_models.py`, `comfy_profile.py` | workflow building |
| `comfy_civitai.py` | learns each model's prompt format from real prompts made with it |
| `comfy_tags.py` | turns plain words into real Danbooru tags for anime models |
| `comfy_feedback.py` | your corrections of the judge's scores |
| `comfy_recipes.py` | the workflows it learned to work (kept in `recipes.json`, which is yours and not shared) |
| `tk_editing.py` | the usual text-box shortcuts (Ctrl+Backspace, Ctrl+Z, Ctrl+A ...) |
| `requirements*.txt` | the Python libraries it uses |

## License

MIT - see [LICENSE](LICENSE). ComfyUI, LM Studio, Python and the AI models the setup can download have their own licences and terms.
