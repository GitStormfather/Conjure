# Automated Judge

Type what you want to see. Automated Judge builds a ComfyUI workflow for it from the models you have installed, makes
the image or video, and has a local AI judge (running in LM Studio) look at every result. The judge scores it,
explains the score, and the workflow and prompt are improved round after round until the result passes.

Everything runs on your own computer. Nothing is uploaded anywhere.

## What it does

- **Images and videos.** Choose Image or Video; for videos, choose the length. Pick a shape (1:1, 16:9, 9:16, 4:3, 3:4) or leave it on Auto.
- **Builds the workflow for you.** It looks at the models installed in ComfyUI, starts from ComfyUI's own example workflows,
  and writes the prompt in the syntax the chosen model expects. It looks that syntax up on the web for each model (or
  its model family) and checks the guide is about the right kind of model, so you do not need to know it yourself.
  You do not need any saved workflows of your own.
- **A judge that explains itself.** Every result gets a score, and *Why this score* shows how it was worked out:
  how well it matches the request, picture quality flaws, and (for videos with sound) what the sound check heard.
- **Edit pictures, or bring them to life.** Any picture (one it made, or one of yours) can be edited, or be the first
  frame of a new video. Editing uses an installed edit model if there is one; otherwise your normal image model
  redraws the picture (image-to-image), so it works with whatever you have.
- **Asks before downloading.** If no installed model can do what you asked, it shows which model to get and a button
  that downloads it into the right ComfyUI folder - only when you press it.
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

Double-click **`Run_Judge_GUI.bat`** (or the desktop shortcut the setup made).

- Type what you want, choose **Image** or **Video**, and press **Make** (or Ctrl+Enter).
- Results appear as they are made. Click one to see it, **Why this score**, and the prompt the model got.
- **+ Picture** adds a picture of your own. With **Image** chosen it is edited as you describe; with **Video** the
  video starts from it.
- **Edit this picture** / **Make a video from this picture** do the same with the selected result.
- **Disagree** (next to *Why this score*): give the score you would have given and say why. The judge reads your
  corrections before scoring later results, so it learns what you count as a problem. They are kept on your computer
  in `judge_feedback.json`; open the dialog again to change or remove one.
- **Stop** ends a run cleanly: ComfyUI and the AI models are shut down, and everything made so far is kept.
- **Activity** shows the full log. **Settings** has the number of rounds, results per round, pass score and more.

Results are saved in the `runs` folder.

### Command line

```
Run_Judge.bat --prompt "a lighthouse at dusk, waves crashing" --video --set video_seconds=8 --set aspect_ratio=9:16
Run_Judge.bat --prompt "the fox yawns, snow falls" --video --start-image path\to\picture.png
Run_Judge.bat --prompt "put a green scarf on the fox" --edit-image path\to\picture.png
Run_Judge.bat --check
```

`--set KEY=VALUE` changes one setting for one run. Your settings are in `comfy_judge_settings.py` (made by the setup);
every setting is explained at the top of `comfy_judge_loop.py`.

## Privacy

Images, videos, prompts and the judge all stay on your computer. The program connects to the internet only to:

- download things you agreed to (Python, ComfyUI, LM Studio, models, ffmpeg, libraries);
- look up how to prompt each model you use (a web search, once per model; the answer is kept in `syntax_guides.json`).
  Set `"research_syntax": "never"` in the settings to stay fully offline.

## Files

| File | What it is |
|---|---|
| `Setup.bat`, `setup/`, `setup_wizard.py` | the setup |
| `Run_Judge_GUI.bat`, `comfy_judge_gui.py` | the program's window |
| `Run_Judge.bat`, `comfy_judge_loop.py` | the engine (also usable from the command line) |
| `comfy_agent.py`, `comfy_builder.py`, `comfy_templates.py`, `comfy_models.py`, `comfy_profile.py` | workflow building |
| `requirements*.txt` | the Python libraries it uses |

## License

MIT - see [LICENSE](LICENSE). ComfyUI, LM Studio, Python and the AI models the setup can download have their own licences and terms.
