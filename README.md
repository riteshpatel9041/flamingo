# 🦩 Flamingo: free, lightweight AI clipper

Flamingo turns long videos into vertical 9:16 clips for Shorts and Reels, like Opus Clip but free. It runs on your
own PC, with no Docker and no subscription, and it understands **English, Hindi and Hinglish**.

* Paste a **YouTube link** or pick a **video file**
* **Talks, vlogs, podcasts:** it transcribes the speech, finds the best moments, and frames faces for 9:16
* **Videos without talking** (machines, sport, nature): it watches the picture and joins the best shots into a reel
* Trim by clicking words, edit titles and captions, then export **1080×1920 MP4s** with animated captions

Built for modest laptops (tested target: 8 GB RAM, RTX 3050 4 GB, i5-11400H). It runs one job at a time, so it
usually uses **300-800 MB of RAM**.

## Quick start (Windows)

**New to this?** Follow the [step-by-step guide](GUIDE.md): installing, adding keys, making your first clip, updating and fixes.

1. Get Flamingo: on its GitHub page choose **Code → Download ZIP** and unzip it (or `git clone` it).
2. Double-click **`INSTALL.bat`** (first time only). It installs **Python 3.12**, **FFmpeg** and **Node.js** with winget if
   they are missing (yt-dlp uses Node.js to pass YouTube's checks), then runs `setup.bat`.
   Already have them, or prefer to install them yourself? Run `setup.bat` instead.
3. Double-click **`run.bat`**, and your browser opens at <http://127.0.0.1:8000>.
4. *(Recommended)* Open **⚙ Settings** and paste two free keys:
   * **Groq**: <https://console.groq.com/keys> (fast cloud Whisper, almost no load on your PC; the same key
     also gives a free backup AI, `gpt-oss-120b`, used when Gemini is busy or out of quota)
   * **Gemini**: <https://aistudio.google.com/apikey> (smarter clip picks, Hinglish captions, translation)

Without keys everything still works offline. Transcription uses local Whisper on your GPU or CPU, and clips are
picked by the built-in scorer.

## How it works

| Step | Tool | Notes |
|---|---|---|
| Get media | FFmpeg / **yt-dlp** | For links, only the **audio track** is downloaded (about 1 MB per minute; kept for exports). Video is read straight from the stream in 4 MB pieces, only for the clip's seconds, so the full video is never downloaded. Needs FFmpeg 8+ for full speed. |
| Speech → text | **Groq `whisper-large-v3`** → fallback **faster-whisper `large-v3-turbo`** (CUDA int8 or CPU) | Word-level timestamps; results are cached |
| Scene cuts | FFmpeg scene filter on a tiny 192 px decode | Runs alongside transcription; frames are shrunk on NVIDIA cards |
| Listen | Loudness of the whole track, 50 readings per second | Finds real pauses and reactions (laughter, applause), so clips are cut in silence and the AI knows where people laughed |
| Pick moments | **Gemini** → **Groq `gpt-oss-120b`** (same Groq key) → any **OpenAI-compatible** endpoint (OmniRoute, OpenRouter, Ollama…) → built-in heuristic scorer | Three passes: find moments (long videos are read in parts); set the exact first and last word and rate hook, payoff, clarity and feeling; then check every start and end against the places nearby where a sentence really ends. When a Gemini model is busy, its lighter version on the same key answers instead |
| No talking? | Motion, sound and sharpness of every shot, plus an AI look at one still per shot (**Gemini** → **Groq `qwen3.8-27b`**) | See below |
| 9:16 framing | OpenCV **YuNet** face detector at 3 fps / 360p, shot cuts found on the exact frame | Follows one person at a time, favouring whoever is talking or moving, keeps the whole face in view and cuts between people instead of sliding. Without faces it uses full frame over a blurred background. |
| Captions | ASS subtitles burned in by FFmpeg/libass | Karaoke word highlight, hook text, Noto Sans Devanagari for Hindi |
| Encode | **NVENC** (GPU) → x264 fallback, loudness normalised to −14 LUFS | Every export is checked for picture, sound and full length, and retried if a web stream dropped out |

## What makes the clips catchy

| Feature | What it does |
|---|---|
| Cut dead air | Pauses are found in the actual sound (the threshold follows each clip's noise level) and cut out as jump cuts |
| Cold open | The AI picks the most gripping 1.5–4 s line; it plays first, then the clip starts properly |
| Tight ending | Stops right after the last word so the replay loops cleanly |
| Punch-in zooms | Zoom flips at every cut and about every 4–5 s of speech, which hides jump cuts and keeps the frame moving |
| Key-word pop | The AI marks the punchy words (numbers, money, names, big claims); they stay coloured and larger |
| Progress bar | A thin bar fills across the top as the clip plays |
| Designed cover | Picks the best moment: a real, front-facing, sharp, unclipped face (smiles score higher, the cold-open line is preferred). Punches in, boosts contrast and adds 2–4 bold AI words with one coloured word, inside the middle 3:4 area your profile grid shows. Saved as a JPG and embedded in the MP4, so phone galleries and WhatsApp show it as the thumbnail |
| Music | Optional: your own track, looped, faded out and ducked under speech. Use only music you have the rights to. |
| Its own subtitles | With *Auto* framing, Flamingo looks for burned-in subtitle lines in the lower half of the video (text seen at two or more separate moments). If it finds them, it shows the full frame so they aren't cut off and, by default, skips its own captions. The clip card then says *📝 Video has its own subtitles* |
| Picture quality | 1440p YouTube stream for face crops, tone mapping for HDR | A crop uses a third of the picture, so it starts from a bigger one. HDR phone videos keep their colours instead of turning grey |

### Videos without talking

With **Pick clips by: Auto**, Flamingo notices when nobody speaks (or there is no sound at all) and works from the picture:

- the video is split into its shots; still pictures, title cards, dark shots and the intro and ending are marked down;
- an AI looks at one small still per shot and prefers shots where the whole subject is in view and at work. These stills are
  sent to Gemini or Groq. To keep them on your PC, turn off *let the AI look at still pictures* under **More options**;
  motion and sound then decide, which works less well;
- each clip joins the best shots from one part of the video, strongest first, with the original sound, the full frame
  over a blurred background, no zooms and no captions. One long unbroken take is played through instead of being cut up.

Press **Shots** on a clip to play, remove or reorder them. If a video has a voice-over but you want its pictures, choose
*What is seen*.

### Checking a clip before exporting

- **Trim** shows the words in and around the clip. Click the first word, then the last; the cut lands in the silence beside them. Buttons move it by 0.1 or 0.5 s, and **Listen** plays the start or the end.
- **Preview** renders the final cut (cold open, cuts, zooms, captions, top text) at 540×960 in a few seconds, from the small 360p stream for web videos. It never replaces your export, and the real export reuses its face framing.
- **📝 Post text** writes a YouTube title, a Reels caption and hashtags in the clip's language, with copy buttons. Exports save it as a `.txt` next to the MP4 (switch it off in *Reels boost*). Read it before posting: it is written by AI.
- **🔎 Check words**, in the captions window, points out words that look misheard. Nothing changes until you click a suggestion and save.
- **💡 Ideas** asks the AI for 3 hook lines and 3 cover titles in the clip's language. Click one to use it; for an exported clip, press **Update cover** afterwards.

The last three are under **More** on each clip (Check words is in *Captions*).

### Posting to a Facebook Page

Flamingo can hand clips to **PostGenie**, which uploads and schedules whatever lands in a Page's folder.

1. In **⚙ Settings → Facebook**, paste the full path of PostGenie's main folder, the one with a folder for each Page.
2. When you add a video, tick the Pages its clips are meant for. You can tick several, and change them later in the
   project's **Settings** tab. The ticks are cleared after each video, so every video gets its own Pages.
3. Export a clip, check it, then press **Send to Facebook** on its card. The Pages are ticked for you and can be changed for
   that clip. The post text goes along as the caption.
4. To skip the check, turn on *Post automatically*. Every clip you export is then sent once to each ticked Page; re-exports
   are not sent again. With *Export every clip as soon as a new video is analysed* also on, adding the video is all you do.

You can add several videos in a row, each with its own Pages. They are processed one at a time.

PostGenie must be running and the Page turned on there. If the AI wrote no post text, the clip title is used.

### Using the cover

- **Instagram:** when posting, tap *Edit cover → Add from camera roll* and pick the JPG. Instagram ignores the cover stored inside the MP4.
- **YouTube Shorts and Instagram's frame picker:** turn on *Show the designed cover as the first frame*. It appears for 0.1 s, so it is there to pick but barely visible while watching.
- **Change it:** edit the *Cover text* on the clip card (wrap a word in `*stars*` to colour it), then **Update cover**. **Next picture** tries the next-best moment. Neither needs a full re-export.

## Settings you can change

Each project has a **Settings** tab with a live phone preview. **Use for new projects** saves your changes for new projects, and **Apply Reels settings** gives an older project the Reels look in one click.

**New projects start Reels-ready:** 15–35 s clips, Hinglish captions two words at a time, a permanent top text, and everything in *Reels boost* switched on.

| Group | Settings |
|---|---|
| Find clips (press *Find clips again*) | pick by what is said or what is seen, spoken language, clip length (presets or any 5–180 s range), max clips (1–30), "Look for" topic, whether the AI may look at stills |
| Captions | on/off (also in the sidebar), script, style, active-word colour, text size, height from bottom, words per line, CAPS, key-word pop and its colour |
| Top text | off, first few seconds, or the whole clip (a permanent heading); shows the hook line or the clip title; where it sits (auto keeps it off faces / top / lower); white or dark card; seconds on screen |
| Reels boost | cut dead air (off / natural / tight), cold open, end right after the last word, punch-in zooms (off / subtle / strong), progress bar, cover (designed / plain frame / off), embed the cover in the MP4, cover as the first frame, background music (your own MP3/M4A, ducked under speech) and its volume |
| Framing | auto / follow face / full frame + blur (best when the video has its own subtitles: they stay whole, and captions move below the picture), tracking smooth / normal / fast, what Auto does when the video has its own subtitles (full frame and skip our captions / full frame with our captions below / don't check) |
| Output | 1080×1920 or 720×1280; quality High (~10 Mbps), Balanced (~6 Mbps), Small (~3.5 Mbps); loudness |

You can also add your own clip (＋ Add clip), trim any clip by its words or by exact times, and remove clips.

### Languages and caption scripts

| Spoken language | Caption script options |
|---|---|
| English | English |
| Hindi | Devanagari (हिंदी), Roman Hinglish, English translation |
| Hinglish | Roman Hinglish (*aaj hum baat karenge*), Devanagari, English translation |

**The default is Roman Hinglish**: Hindi and Hinglish videos get Hinglish captions, titles and hook text, while
English videos stay in English. Change it per project in Settings → Captions.

Roman Hinglish uses Gemini (falling back to Groq, or your OpenAI-compatible model) to transliterate word by word,
keeping English words in English spelling (*personality*, *jacket*). Without an AI key, or when the AI is busy,
a built-in rule-based transliterator is used instead; it's rougher but works offline. Those rough captions are
marked, and the next export tries the AI again (captions you edited by hand are never replaced).
English translation needs an AI key.

## Free-tier notes

* **Groq** and **Gemini** free tiers have rate limits. Flamingo retries and then falls back to local models.
* On the Gemini free tier, Google may use prompts to improve its products. Your transcript text, and small stills of videos
  without talking, are sent to whichever AI you configure. With no keys set, nothing leaves your PC except YouTube fetches.
* Only clip videos **you own or have permission to use**. Respect YouTube's Terms of Service.

## Settings file

Keys and options live in `storage/settings.json` on this PC only. Environment variables override them
(`FLAMINGO_GROQ_API_KEY`, `FLAMINGO_GEMINI_API_KEY`, `FLAMINGO_LOCAL_WHISPER_MODEL`, …).

## Project layout

```
app/
  main.py          FastAPI routes + live progress (Server-Sent Events)
  jobs.py          one-at-a-time background job runner
  projects.py      project storage + analyse / render pipelines
  transcribe.py    Groq Whisper + local faster-whisper fallback, caching
  highlights.py    AI picker, exact cuts + heuristic scorer
  listen.py        pauses and reactions from the sound
  action.py        clips from videos without talking
  options.py       every per-project setting (one schema drives the UI and the checks)
  reels.py         Reels boost: pause cuts, cold open, zoom timing, AI key words
  tracking.py      who the 9:16 frame follows, shot by shot
  posts.py         post text: YouTube title, caption, hashtags
  facebook.py      hands clips to PostGenie's Page folders
  cover.py         designed covers: best face frame, AI cover title, embedding
  llm.py           Gemini / Groq / OpenAI-compatible JSON calls
  language.py      sentences, caption lines, Devanagari→Roman fallback
  languages_ai.py  AI transliteration (Hinglish) and translation
  reframe.py       YuNet face tracking → crop path
  captions.py      ASS caption styles
  render.py        FFmpeg render (NVENC / x264)
  youtube.py       yt-dlp: audio-only fetch + stream URLs
  media.py         ffprobe/ffmpeg helpers, scene detection, frame sampling
web/               single-page UI (vanilla JS)
assets/            YuNet model + Hindi font (downloaded by setup)
storage/           projects, cache, exports, models, settings (created at runtime)
```

## Tests

```powershell
venv\Scripts\python -m pip install -r requirements-dev.txt   # once
venv\Scripts\python -m pytest -q                         # fast unit tests
$env:FLAMINGO_E2E="1"; venv\Scripts\python -m pytest -q -s tests\test_e2e.py   # full pipeline (Windows TTS + local Whisper)
```

## Troubleshooting

* **"FFmpeg not found"**: run `winget install Gyan.FFmpeg`, then reopen the window.
* **YouTube "HTTP Error 403: Forbidden"**: install Node.js (see Quick start), then run `setup.bat` again so yt-dlp
  updates (`venv\Scripts\python -m pip install -U "yt-dlp[default]"`). YouTube changes often, so keep yt-dlp updated.
* **YouTube export is very slow**: update FFmpeg to version 8 or newer (`winget upgrade Gyan.FFmpeg`). Older
  versions can't fetch the stream in pieces, and YouTube slows down one long request to a crawl.
* **YouTube "confirm you're not a bot"**: try again later, or download the video yourself and pick the file.
* **Local Whisper is slow**: add a free Groq key, or choose a smaller local model (`small`) in Settings.
* **Hindi text shows as boxes**: run `setup.bat` again to fetch the Noto Sans Devanagari font.

## Author and licence

Created and owned by **Ritesh Patel** ([@riteshpatel9041](https://github.com/riteshpatel9041)).

Released under the [MIT License](LICENSE): you may use, change and share Flamingo as long as the copyright notice
stays with it. See [CONTRIBUTING.md](CONTRIBUTING.md) to report bugs or help, and [SECURITY.md](SECURITY.md) for how
keys and data are handled.

Third-party tools it uses, each under its own licence: OpenCV Zoo YuNet (MIT), Noto Sans Devanagari (OFL),
faster-whisper (MIT), yt-dlp (Unlicense), FFmpeg.
