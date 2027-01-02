# How to use Flamingo on your PC

A step-by-step guide for first-time users. No coding needed.

## What you need

- **Windows 10 or 11.** Flamingo is built and tested on Windows only.
- **8 GB of RAM** or more.
- **About 1 GB of free disk space**, or about 3 GB if you have an NVIDIA graphics card (setup adds GPU files).
  Transcribing offline downloads another 1.6 GB speech model the first time.
- **Internet** for setup, YouTube links and the free AI keys.
- An NVIDIA graphics card is optional. It makes exports faster; without one, your processor does the work.

## 1. Download Flamingo

1. Open the [Flamingo page on GitHub](https://github.com/riteshpatel9041/flamingo).
2. Click the green **Code** button, then **Download ZIP**.
3. Right-click the ZIP, choose **Extract All**, and pick a simple place such as `D:\Flamingo`.

If you use Git, this does the same:

```powershell
git clone https://github.com/riteshpatel9041/flamingo.git
```

## 2. Install it (once)

Open the extracted folder and double-click **`INSTALL.bat`**. It adds the three free tools Flamingo needs, if they are
missing, and then sets Flamingo up: Python runs it, FFmpeg cuts the videos, and Node.js is needed for YouTube links only.
It takes 5 to 20 minutes, depending on your internet. Wait for *"Setup finished"*.

- If Windows shows a blue *"Windows protected your PC"* box, that's its usual warning for downloaded scripts.
  Click **More info → Run anyway** if you downloaded Flamingo from the page above.
- If Windows asks for permission to install one of the tools, click **Yes**.

<details>
<summary>Prefer to install the tools yourself?</summary>

Open the **Start menu**, type **PowerShell**, open it, and run these one at a time:

```powershell
winget install Python.Python.3.12
```

```powershell
winget install Gyan.FFmpeg
```

```powershell
winget install OpenJS.NodeJS.LTS
```

Close PowerShell when they finish, so Windows notices the new tools. Then double-click **`setup.bat`**.

</details>

## 3. Start it

Double-click **`run.bat`**. Your browser opens at <http://127.0.0.1:8000>.

Keep the black window open while you work; closing it stops Flamingo. Next time, just double-click `run.bat` again.

## 4. Add your free AI keys (recommended)

Flamingo works without keys, but with them it is faster, picks better clips and writes better Hinglish.

1. Make a free key at [Groq](https://console.groq.com/keys) and one at [Gemini](https://aistudio.google.com/apikey).
2. In Flamingo, click **⚙ Settings** at the top right.
3. Paste each key into its box and click **Test connections**. It saves the keys and shows *ok* next to each one that works.
4. Click **Close**.

Use your own keys and don't share them. They stay on your PC, in `storage\settings.json`.

## 5. Make your first clip

1. **Choose a video.** Paste a YouTube link, or click 📁 to pick a file. Only use videos you own or have permission to use.
2. **Choose the basics** on the left: clip length and number of clips. Leave *Pick clips by* on **Auto**; it also handles
   videos where nobody talks, such as machines at work. The rest is under **More options**.
3. Click **Find clips** and wait. Clips appear with a score; higher means a stronger moment.
4. **Adjust a clip** if you like:
   - change the title or the text at the top;
   - **Trim** sets the start and end: click the first word, then the last. Clips without talking have **Shots** instead,
     where you can remove a shot or put another one first;
   - open **More** for these:
   - **📝 Post text** writes a YouTube title, caption and hashtags to copy (needs a key);
   - **💡 Ideas** suggests hooks and cover titles (needs a key);
   - **✎ Captions** lets you fix any wrong words.
5. Click **Preview** to check a quick, low-quality version.
6. Click **Export** for the final 1080×1920 video.
7. Click **Open exports** to see the MP4, its cover picture and the post text, ready for Reels or Shorts.

Caption style, colours, framing and music are in the project's own **Settings** tab. **Use for new
projects** keeps your choices. The [README](README.md#settings-you-can-change) explains every setting.

## Updating to a new version

Close Flamingo first. Your projects, exports and keys are all in the `storage` folder.

- **Downloaded the ZIP?** Extract the new version to a new folder, copy your old `storage` folder into it, then run `setup.bat`.
- **Used Git?** Run `git pull` in the Flamingo folder, then run `setup.bat`.

## Removing Flamingo

Copy any exports you want to keep from `storage\exports`, then delete the Flamingo folder.
Python, FFmpeg and Node.js can be removed in Windows **Settings → Apps**.

## If something goes wrong

| Problem | What to do |
|---|---|
| "Python 3.11-3.13 not found" | Run `INSTALL.bat` again. If that doesn't help, restart the PC and run it once more |
| "FFmpeg not found" | Run `winget install Gyan.FFmpeg`, close the Flamingo window and start `run.bat` again |
| YouTube error 403 | Run `INSTALL.bat` again; it adds Node.js if it is missing |
| The page doesn't open | Check that the black window is still open, then go to <http://127.0.0.1:8000> |
| Another program uses port 8000 | In PowerShell, inside the Flamingo folder, run `$env:FLAMINGO_PORT="8010"; .\run.bat` |
| Transcribing is very slow | Add a free Groq key (step 4) |
| No clips found | Widen the clip length in the project's **Settings**, then click **Find clips again** |

More fixes are in the [README](README.md#troubleshooting). Still stuck? [Open an issue](https://github.com/riteshpatel9041/flamingo/issues)
with the error text, but remove your keys and private file paths first.
