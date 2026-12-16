# Conjure

**Say what you want in plain words. Conjure builds the ComfyUI workflow, runs it, checks the result, and keeps
improving it until the result is good - no work on your part.**

Conjure is a simple, local alternative to online image and video makers such as Grok Imagine. You type an ordinary
request ("a lighthouse at dusk, waves crashing", "make the fox yawn"), choose Image or Video, and press Make. Then
you can walk away: you never touch a node, a model setting or a prompt format. You don't need anything installed
beforehand either: if you don't already have the tools it uses (ComfyUI, LM Studio, Python, the AI models), the setup
downloads and installs them for you, asking before each download. Conjure does the expert part for you:

- it picks a suitable model from the ones you have in ComfyUI and **makes the workflow itself** - there are no
  built-in workflows; it learns what works on your computer and reuses it;
- it turns your words into a proper prompt in the exact style that model needs (tags, sentences, special quality
  tags), learned from real prompts people wrote for that exact model;
- it **runs the workflow, and a local AI checks every result** against what you asked for and for flaws; Conjure then
  improves the prompt, the settings or the workflow itself and **runs it again, round after round, until the result
  is good** (or it runs out of rounds and gives you the best it made).

No account, no upload, no credits: everything runs on your own computer, with the models you choose.

**Already have ComfyUI or LM Studio?** Conjure uses them as they are - your existing install (ComfyUI Desktop,
Portable or your own; LM Studio wherever you put it), with the models, custom nodes and workflows you already have.
The setup finds them (or you point at them) and only installs what is missing.

## Limitations - read this first

- **The real limit is the strength of your LM Studio models: they are the brain of the whole operation.** Everything
  Conjure decides is decided by the models you load in LM Studio: the builder works out the workflow, the judge looks
  at every result and says what is wrong with it, and between rounds they write the prompt and choose what to change
  next. ComfyUI only carries out what they decide. So a weak or small LM Studio model holds back every result, however
  good your ComfyUI models and graphics card are: it may misread what a picture or video shows, praise a flawed result
  or fault a good one, miss part of your request, or keep changing the wrong thing. A stronger judge and builder
  improve everything Conjure makes; when results keep going wrong in the same way, try a larger or newer model in
  LM Studio before anything else. (Conjure checks the models' answers where it can, but it cannot think better than
  they do.)
- **A lot to download if you are starting from nothing.** Conjure needs ComfyUI (which makes the pictures), LM Studio
  (which runs the AI that builds and judges) and their models. If you already have any of them, your own copies and
  models are used and nothing is downloaded again. If you have none of them yet, expect to download
  **tens of gigabytes** before the first result (usually 25-60 GB; see [Disk space](#disk-space)). The setup asks
  before every download, but it all has to come down once, and it needs that much free disk space.
- **Much slower than doing it yourself, if you already know ComfyUI.** Conjure works things out by trying: building a
  workflow usually takes a few minutes, and each round then makes several results, judges them and changes
  something. A picture an experienced ComfyUI user would make in a minute or two often takes Conjure 5 or more
  minutes, and a video longer still. It gets faster as it learns (a workflow that worked is reused next time), but it
  trades speed for not needing any knowledge or work from you. (Even experienced ComfyUI users may find it worth
  it: it does the work on its own, so you can leave it running and come back to the results.)
- **It can only be as good as your models - your LM Studio models most of all.** A judge or builder that is too weak
  for the request limits every result (see the first point). Your ComfyUI models limit what can be drawn: Conjure
  picks the best of what you have installed (and can suggest downloads), but a request they cannot draw well stays
  hard. A strong enough judge then keeps Conjure from calling a weak result good, and you get the best attempt.
- **The quality produced is proportional to the strength of your graphics card.** See [What you need](#what-you-need).

## Install

1. Download **`ConjureSetup.exe`** from this repository's [Releases page](https://github.com/GitStormfather/Conjure/releases/latest) and run it.
   - Windows may say *"Windows protected your PC"*, because the installer is not signed. Press **More info**, then
     **Run anyway**.
2. Pick the folder for Conjure (it shows how much space each part takes, and how much is free) and press
   **Install and open the setup**. Conjure's own files (under 5 MB) go into that folder, and the setup opens.

*Without the installer:* download this repository (green **Code** button, then **Download ZIP**), unzip it anywhere and
double-click **`Setup.bat`**. It is the same setup.

The setup:

- **Disk space:** the top of its window shows how much space is still needed for what is missing, and how much is free
  where it goes. It warns when LM Studio's models would not fit on their drive.
- **Python:** uses a Python 3.10-3.13 that is already on your computer, preferring the one that already has the most of
  the libraries this program needs. If there is none, it offers to install Python into a folder you pick.
- **ComfyUI:** asks whether you already have it. If you do, it looks for it (Desktop app, Portable, or your own install)
  and asks you to point at it if it cannot find it. If you don't, it downloads ComfyUI Portable from ComfyUI's GitHub
  page (the right build for your graphics card) and unpacks it where you choose.
- **LM Studio:** the same: finds your install, or installs LM Studio into the folder you choose.
- **LM Studio's models folder:** shows where LM Studio keeps its models, and **Change...** picks another folder (on a
  drive with more room, for example). The setup sets it in LM Studio for you - the same setting as LM Studio's own
  *My Models* page - so there is nothing to change in LM Studio itself. LM Studio has to be closed while it is changed
  (the setup asks you to quit it), and models already in the old folder stay there until you move them.
- **The judge and builder models:** it reads your graphics card's memory and your RAM and suggests a judge (it must
  see images) and a builder that fit. **Download the suggested models** gets both with LM Studio. You can choose any
  other model instead. The suggestions come from [`setup/model_suggestions.json`](setup/model_suggestions.json),
  checked against LM Studio's catalog when the setup runs.
  - *Why two models?* They do different jobs. The **judge** looks at every picture several times each round (the
    score, close-ups of possible flaws, a second look at the best), so it must be able to see images and must fit
    wholly in your graphics memory to stay quick. The **builder** writes the ComfyUI workflow and plans what to change
    each round: far fewer calls, but harder thinking, so a bigger model does it better. It does not need to see images,
    and a mixture-of-experts builder may run partly from your RAM. Only one of them is loaded at a time, so the two do
    not need to fit together. When no model bigger than the judge fits your computer, the judge builds too and nothing
    more is downloaded.
- **Python libraries:** anything your Python, or ComfyUI's own Python, already has is used as it is; only missing
  libraries are installed. Sound judging (PyTorch, speech and sound recognition) is optional.
- **ffmpeg** (to look at videos): uses yours if you have it, or offers to download it.
- At the end it makes **`Conjure.exe`** in the Conjure folder and, if you like, a desktop shortcut and a Start menu entry.

Nothing is downloaded without asking first. You can run `Setup.bat` again at any time (or *Settings > Run setup again*
in the program) to change any of it.

### Linux (not tested yet)

Conjure has a Linux version of the installer and setup, but **it has not been tested on a real Linux computer yet**:
expect rough edges, and please report what goes wrong. An [automatic test](https://github.com/GitStormfather/Conjure/actions/workflows/linux.yml)
on a fresh Ubuntu machine with no graphics card installs Conjure with the installer, checks the Linux parts and opens the
setup and Conjure's window each time the code changes; making pictures and videos on Linux has not been tried. It needs a Python 3.10 or newer with tkinter and venv (on Ubuntu:
`sudo apt install python3 python3-tk python3-venv`).
On atomic Fedora systems (Silverblue, Bluefin, Bazzite), whose own Python has no tkinter, the setup also looks for a
Python from Homebrew or [uv](https://docs.astral.sh/uv/), and offers to install `brew install python-tk@3.13` (no sudo).
It prefers a Python whose Tk has scalable (Xft) fonts: uv's Pythons do not, so their windows' text is tiny on a sharp
screen. ffmpeg there comes from `brew install ffmpeg` if your system does not already have it.

1. Download **`conjure-linux-install.sh`** from the [Releases page](https://github.com/GitStormfather/Conjure/releases/latest)
   and run it in a terminal: `sh conjure-linux-install.sh`. It asks for a folder (`~/Conjure` if you just press
   Enter), unpacks Conjure there and opens the setup. *Without the installer:* download the ZIP, unzip it and run
   `./setup.sh`.
2. The setup window is the same as on Windows, with these differences:
   - **ComfyUI:** if you have none, it downloads ComfyUI's source from GitHub, makes its own Python environment and
     installs PyTorch for your card (CUDA for NVIDIA, ROCm for AMD, otherwise the slow CPU build) and ComfyUI's
     libraries. There is no ComfyUI Portable on Linux.
   - **LM Studio:** downloads LM Studio's AppImage into a folder you pick and opens it once, which sets up its `lms`
     command line. AppImages need FUSE (on Ubuntu: `sudo apt install libfuse2`).
   - **ffmpeg:** comes from your system's packages; the setup shows the command (for example `sudo apt install ffmpeg`).
   - **Shortcuts:** a desktop shortcut and an application menu entry (`.desktop` files).
3. Start Conjure from the menu, or with `./conjure.sh` (`./conjure-cli.sh` for the command line).

Other Linux differences: notifications use `notify-send`, video sound plays through `paplay`, `pw-play` or `aplay`,
and **Folder** selects the file only in file managers that can (GNOME Files, Dolphin, Nemo); others just open the folder.

### Disk space

Only what your computer does not have yet is downloaded. Sizes are rough estimates:

| Part | When it is needed | About |
|---|---|---|
| Conjure itself | Always | Under 5 MB |
| Python 3.12 | No Python 3.10-3.13 found | 0.1 GB |
| Conjure's Python libraries | Always (most are small) | 0.3 GB |
| Sound judging for videos | Optional | 4 GB |
| ComfyUI Portable | You have no ComfyUI | 8 GB (a 2 GB download, unpacked) |
| LM Studio | You have none | 1.5 GB |
| Judge model | You have no model that can see images | 2-19 GB, by graphics card (approximately 8 GB on a 16 GB card) |
| Builder model | Optional; the judge builds if none is chosen | 7-22 GB, by graphics card |
| ffmpeg | You have none, and you want to create videos | 0.2 GB |
| A first picture model | ComfyUI has none (asked for during your first run) | 5-25 GB |
| A video model | Your first video, if none is installed | 12 GB or more, plus helper files |

Starting from nothing, plan for **25-60 GB** before the first picture. LM Studio keeps its models in your user folder
unless you pick another one (**Change...** in the setup), so that drive needs room for the judge and builder.

### Getting more models yourself

Conjure offers downloads when it needs them, but you can add models at any time without being asked. They are used
from your next run.

- **Picture and video models (ComfyUI):** put the files in ComfyUI's `models` folder, in the subfolder for their kind:
  `checkpoints` (all-in-one models), `diffusion_models` (the main model when it comes without its text encoder and
  VAE), `text_encoders`, `vae`, `loras`, `upscale_models`. The folder is `ComfyUI\models` inside ComfyUI Portable,
  `Documents\ComfyUI\models` for the Desktop app, or the one set in your `extra_model_paths.yaml`. Where to get them:
  - ComfyUI's own **Templates** (in ComfyUI: *Workflow > Browse Templates*): each one lists and downloads the files it
    needs. Conjure builds from these templates too.
  - **ComfyUI-Manager's Model Manager**, if you have ComfyUI-Manager installed.
  - [Hugging Face](https://huggingface.co/models) and [Civitai](https://civitai.com/models): download the file and put
    it in the matching folder. Conjure reads the prompting advice that comes with Civitai models.
- **Judge and builder models (LM Studio):** in LM Studio, open **Discover** (the search icon) and download any model.
  The judge needs one marked with the **Vision** (eye) icon. Then choose it in the setup (*Settings > Run setup again*)
  or in `comfy_judge_settings.py` (`judge_model`, `builder_model`). The models the setup suggests are listed at
  [lmstudio.ai/models](https://lmstudio.ai/models).
  - You don't have to go through LM Studio's app: model files (`.gguf`) from websites such as
    [Hugging Face](https://huggingface.co/models?library=gguf) work too. Run `lms import path\to\model.gguf` (it moves
    the file into LM Studio's models folder; add `--copy` to keep the original where it is), or put the file in LM
    Studio's models folder yourself, inside a `publisher\model-name` folder. Either way it is listed like any other
    model. A judge model also needs its vision file (`mmproj-...gguf`) from the same page, next to it.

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
  builder as an option only. The first time one is used with a model, the best result is remade on the same seed
  without it; if that is better, the speed LoRA is not used with that model again. When picture quality collapses
  (setting `turbo_min_quality`), the LoRAs in use are tested the same way, one at a time. On a model stored below
  16 bits (fp8, int8, 4-bit), LoRAs are loaded with ComfyUI's bypass loader, so they are not rounded into its weights. When it starts from a workflow that already does the job, it
  only writes the new prompt instead of rebuilding step by step, so a run reaches its first pictures in about a minute.
- **Uses your LoRAs.** It reads what each installed LoRA was made for (its Civitai page, found by the file's fingerprint)
  and adds the ones that fit the chosen model and match what you asked for.
- **Looks for help when it is stuck.** When the scores stay below the pass score and stop improving, it searches Civitai
  and Hugging Face for a LoRA made for what keeps failing - or a better version of the model itself (a more precise
  quantization or a fine-tune on Hugging Face, a checkpoint on Civitai) - and offers it - a download button, never automatic; the run
  carries on without it if you skip it (only a few search words and the base model's name are sent). A run that ends
  below the pass score proposes a plan for the next run (another installed model, LoRAs, a download, other wording),
  which **Run this plan** starts. Civitai only lets Conjure download with your (free) Civitai API key: add it in
  **Settings > Downloads**. Without one, download the file yourself with **Open download page** and press **I
  downloaded it** - Conjure finds it in the model folder or your Downloads folder (or you pick it) and moves it into place.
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
- **Only offers models that run well on your computer.** A model must fit in the part of your graphics card's memory
  that ComfyUI itself reports it can use for a model (read from its log; until there is one, the card's memory less
  `fit_headroom_mb`, 3 GB): one that would spill over into system memory runs many times slower, so it is left out. Formats your setup cannot load are left out too (Apple MLX/Core ML, ONNX, TensorRT,
  models split into several files, Nunchaku and DFloat11 files, GGUF without the ComfyUI-GGUF nodes, NVFP4 on cards
  older than RTX 50), and so is anything your disk has no room for. A file's header (a few MB) is read before it is
  offered, to confirm it is a model that makes pictures and is stored in a way ComfyUI loads.
- **Looks beyond the model you use.** When scores stay stuck, it also asks which *other* model families are likely to
  do better at what keeps failing (for example one that follows exact poses or text better), and offers the best
  version of such a model that fits your computer. The families come from what is most downloaded on Civitai at the
  time (read once a day), so new models are considered as they appear. A model's style has to suit your request (an
  anime model is not offered for a request that does not ask for anime). Models of that family you already have come
  first: each gets a couple of rounds (`"family_try_rounds"`) to beat the best result so far; if none does, the run
  goes back to the workflow that made that result, and a download may be offered later. If you download one, a new
  workflow is built around it, and its own text encoder and VAE are asked for if you do not have them
  (`"search_other_models": False` turns this off).
- **Redraws the part that is wrong.** When one area of the picture keeps failing (a hand, a face, an object), the
  builder may add a stage that finds that area and redraws it, using whatever installed nodes can find an area
  (detectors, text-prompted segmenters) and redraw one (detailers) - found from what the nodes take and give, so any
  you install can be used. The redraw uses your model's own sampler settings. It can sharpen or correct an area, but
  it cannot change a pose; that stays the prompt's job.
- **Offers custom nodes that may help.** When scores stay stuck and nothing installed can fix what is wrong, it searches
  ComfyUI's own node registry (registry.comfy.org) for a node pack that adds what is missing, and offers the best one
  in the window. Node packs are code that runs inside ComfyUI, so only a pack whose newest version passed the
  registry's review (not flagged, not deprecated) is offered, and not one whose Python packages would change those
  ComfyUI runs on (PyTorch, an old numpy...). Nothing is installed until you press **Install**; it is then installed
  through ComfyUI-Manager, ComfyUI restarts (a ComfyUI you started yourself is never stopped - you are asked to
  restart it), a pack that fails to load is switched off again, and the builder is asked to use the new nodes - a
  change that is then tested on the same seed like any other (`"suggest_nodes": False` turns this off).
- **Checks each part of your request.** Besides an overall score, the judge splits your request into its separate
  parts and checks each one by looking, with a second look before accepting any; a result missing a part cannot score
  above 7 (above 8.5 if a part is only partly there). `"check_each": False` turns this off.
- **Steadier scores.** A small judge model can score the same picture 7 one time and 10 the next, so a result that
  would count (a pass, a new best, or a test of a change) is looked at again, a third time when the two looks differ
  by more than a point, and the middle score counts (`"confirm_pass"`).
- **Tests every change it makes to the workflow.** After the builder changes the graph (adds a stage, a LoRA, a better
  version of the model), the next round remakes the best result so far with the same seed and prompt. If that scores
  no higher, the change is undone and the builder is told not to repeat it (`"trial_changes": False` turns this off).
- **Tells you when it needs you.** A Windows notification appears when a model needs downloading, when a model that may
  help is found, when a run finishes (with its plan, if it fell short) and when a run ends with a problem
  (`"notify": False` in the settings turns them off).
- **Only downloads files the site's security scan clears.** Hugging Face scans every file and marks it safe, caution or
  unsafe: a file is offered or downloaded only when it is marked *safe* and nothing else in its repository is flagged
  (a gated, private or not yet scanned repository is left out too). Civitai files need both of Civitai's scans
  (pickle and virus) to have passed. From any other site only `.safetensors` and `.gguf` files are downloaded
  automatically, as those formats cannot run code. Every download is checked against the fingerprint of the file that
  was scanned and deleted if it does not match. A refused file can still be opened in your browser for you to decide.
- **Live progress.** The window shows the current step: what the builder is doing, which picture is being made (with the
  sampler's step) and which one the judge is looking at.
- **Library.** Earlier results, their scores and prompts, ready to reuse.

## What you need

- Windows 10 or 11 (64-bit), or Linux (64-bit; not tested yet - see [Linux](#linux-not-tested-yet))
- A graphics card with enough memory for the models you use. NVIDIA works best; 12-16 GB is comfortable for video.
  It has so far been tested only on an NVIDIA card. With other cards (AMD, Intel, Apple) the card's memory is read from
  ComfyUI itself; the NVFP4 check (RTX 50-series only) needs an NVIDIA card to know the card's generation.
- Disk space: the program itself is small, but ComfyUI, LM Studio and the AI models need tens of GB in all (see
  *Limitations* above).
- The strongest LM Studio models your computer can run, for the judge (it must be able to see images) and the
  builder. They are Conjure's brain, so they matter more to the results than anything else here (see *Limitations*
  above). LM Studio and ComfyUI take turns on the graphics card, so a larger LM Studio model does not take memory away
  from the pictures; it only needs to fit on the card (or in memory) by itself.

You do **not** need ComfyUI, LM Studio or Python installed beforehand - but if you already have them, your own installs
are used: the setup finds what you already have (or asks you to point at it) and installs only what is missing.

## Use

Double-click **`Conjure.exe`** (or the desktop shortcut or Start menu entry the setup made). The setup builds `Conjure.exe` on your
computer, with the C# compiler that comes with Windows, at the end of its first run; `Setup.bat` is only needed that
first time (and `Conjure.bat` still works too).

- Type what you want, choose **Image** or **Video**, and press **Make** (or Enter; Shift+Enter starts a new line).
- Results appear as they are made. Click one to see it, **Why this score**, and the prompt the model got.
- Videos play in the window, with sound: click the preview to play or pause (or double-click the result), click the
  bar under it to jump, and double-click the preview for a larger player. **Open** still opens it in your own player.
- **+ Picture** adds a picture of your own. With **Image** chosen it is edited as you describe; with **Video** the
  video starts from it.
- **Edit this picture** / **Make a video from this picture** do the same with the selected result.
- **Disagree** (next to *Why this score*): give the score you would have given, then say what was **wrong** with the
  result (if you scored it lower) or what was **right** with it (if you scored it higher). The judge reads your
  corrections before scoring later results, so it learns what you count as a problem. They are kept on your computer
  in `judge_feedback.json`; open the dialog again to change or remove one. While the run is still going, your score
  replaces the judge's once it finishes the round it is on: it decides the best result and whether the run passes, and
  the next round is planned from what you said. If the run has already ended and passed, and you score its passing
  result below the pass mark (with nothing else in it passing), the run carries on from where it ended: its next
  round is planned from your correction, in the same run folder, with the rounds it had left (or as many again if it
  had used them all). If another run is going, it carries on once that one ends. Scoring a result lower than the
  judge did also takes back the win of the recipe that made it.
- **Stop** ends a run cleanly: ComfyUI and the AI models are shut down, and everything made so far is kept.
- **From your phone:** turn on **Settings > Phone** and scan the code it shows with your phone's camera (the phone must
  be on the same Wi-Fi). The phone gets a page made for its screen with the same run as the window: the prompt, Image
  or Video, a picture from the phone to start from, Make and Stop, the progress, the results with their scores and
  the judge's reasons, Disagree, and Edit this picture / Make a video from this picture. The run's questions show there too, with the window's buttons: a model to download (Conjure downloads
  it on the computer), a node pack to install, and the plan for the next run. The page works while the Conjure window
  is open on the computer. Only devices on your own network can reach it, and only
  ones that opened the code's address (it holds a key; **New address** unpairs every phone). Windows may ask once
  whether to let Python use the network: allow it on private networks. Your Wi-Fi must also be a Private network in
  Windows (Settings > Network & Internet > Wi-Fi > your network); Settings > Phone warns when it is set to Public. Away from home it works over
  [Tailscale](https://tailscale.com), never the open internet.
- **Activity** shows the full log. **Settings** has the number of rounds, results per round, pass score and more.
- **Updates:** once a day, when it opens, Conjure asks GitHub whether a newer version is out, and if so shows what is
  new. Nothing is downloaded unless you press **Download and install** and agree. Only Conjure's own program files
  are replaced: your settings, runs, learned data and models stay as they are. The files it replaces are kept, so
  **Settings > Go back to** (the version you had) undoes the update. **Settings > Check now** checks at any time;
  the checkbox there turns the daily check off. A copy made with `git clone` is updated with `git pull` instead.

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

- Download things you agreed to (Python, ComfyUI, LM Studio, models, ffmpeg, libraries);
- Look up how to prompt each model you use (a web search, once per model; the answer is kept in `syntax_guides.json`;
  when an update writes these guides better, each one is written again the next time its model is used, and the old
  ones are kept in `syntax_guides.before_update.json` - a guide you edited yourself is kept as it is);
- Look up how to wire a model that has no working workflow yet (a web search, once per model; kept in `recipes.json`);
- Find each model file you use on Civitai by its fingerprint (SHA-256) and read the prompts of its most-liked
  images, so prompts follow the format people who use that exact model write. Only the fingerprint is
  sent; results are kept in `civitai_cache.json`;
- Download Danbooru's public tag list (`tags_danbooru.json`, about 1.5 MB) once, and only when you use a model that is
  prompted in Danbooru tags (anime models such as Pony, Illustrious or NoobAI, recognised by their users' prompts being
  lists of tags), so its prompts use tags that really exist. Only the list is fetched; your prompts are not sent;
- Search Civitai and Hugging Face for a model when a run is stuck, and read Hugging Face's security scan of a file
  before downloading it, and read the first few MB of a file it may offer (its header). Only a few search words and
  model family names are sent (`"search_hf": False` in the
  settings leaves Hugging Face out). A Civitai API key or Hugging Face token you add in Settings is kept on this
  computer (`gui_state.json`) and only sent to its own site, with downloads and file checks.

- Check once a day whether a newer version of Conjure is out (one request to GitHub's list of releases; turn it off
  in Settings), and download it only if you agree.

The phone page (off unless you turn it on) is only served on your own network; pictures you send from the phone
are kept in `phone_uploads`.

Set `"research_syntax": "never"` in the settings, and turn the update check off in Settings, to stay fully offline.

## Files

| File | What it is |
|---|---|
| `Setup.bat`, `setup.sh`, `setup/`, `setup_wizard.py` | the setup (`setup/installer.cs`, `setup/linux_installer_head.sh` and `setup/build_installer.py` make `ConjureSetup.exe` and `conjure-linux-install.sh`; `setup/model_suggestions.json` lists the suggested models) |
| `Conjure.exe` (made by the setup from `setup/launcher.cs`), `Conjure.bat`, `conjure.sh`, `comfy_judge_gui.py` | the program's window |
| `Conjure_CLI.bat`, `conjure-cli.sh`, `comfy_judge_loop.py` | the engine (also usable from the command line) |
| `comfy_agent.py`, `comfy_builder.py`, `comfy_templates.py`, `comfy_models.py`, `comfy_profile.py` | workflow building |
| `comfy_civitai.py` | learns each model's prompt format from real prompts made with it |
| `video_player.py` | plays videos inside the window (picture with PyAV, sound with Windows' own player) |
| `comfy_nodes.py` | custom node packs from the Comfy Registry: search with its review status, Python requirement checks, install / switch off through ComfyUI-Manager |
| `comfy_style.py` | asks the loaded LM Studio model what each model's pictures look like (from its most-liked Civitai prompts or a web search), which models cannot make what a request asks for, and which prompt terms work against the request |
| `comfy_facts.py` | what it has learned about model files and families: read from the files themselves, ComfyUI's example workflows and earlier runs, else asked of the LM Studio model with a web search (kept in `model_facts.json`; what each request asks for is kept in `request_facts.json`) |
| `comfy_hf.py` | Hugging Face search, and the security-scan check every download goes through |
| `comfy_fit.py` | whether a model runs well on this computer (graphics memory, format, disk space) |
| `comfy_notify.py` | Windows notifications when a run needs you |
| `comfy_update.py` | new versions of Conjure: checks GitHub's releases, installs one only when you agree, and can go back |
| `VERSION` | the version of this copy (compared with the latest release) |
| `comfy_remote.py`, `phone.html`, `comfy_qr.py` | the phone page (Settings > Phone): its server, the page, and the QR code that pairs a phone |
| `comfy_tags.py` | turns plain words into real Danbooru tags, for models whose own prompts are mostly Danbooru tags |
| `comfy_feedback.py` | your corrections of the judge's scores |
| `comfy_recipes.py` | the workflows it learned to work (kept in `recipes.json`, which is yours and not shared) |
| `tk_editing.py` | the usual text-box shortcuts (Ctrl+Backspace, Ctrl+Z, Ctrl+A ...) |
| `requirements*.txt` | the Python libraries it uses |

## License

MIT - see [LICENSE](LICENSE). ComfyUI, LM Studio, Python and the AI models the setup can download have their own licences and terms.
