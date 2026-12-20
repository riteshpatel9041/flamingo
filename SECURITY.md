# Security

## How Flamingo handles your data

- The server listens on `127.0.0.1` only, so other devices can't reach it, and it refuses requests addressed to
  other host names. It has **no login**: don't set `FLAMINGO_HOST` to a public address or put it on the internet.
- API keys are stored as plain text in `storage/settings.json` on your PC. Git ignores the whole `storage/` folder.
  Don't share that file.
- With keys set, audio goes to Groq for transcription and transcript text goes to the AI you configured.
  Without keys, transcription and clip picking run on your PC.

If a key ever leaks (in a screenshot, chat or commit), delete it on the provider's site and make a new one:
[Groq](https://console.groq.com/keys), [Gemini](https://aistudio.google.com/apikey).

## Reporting a problem

Please don't post security details in a public issue. Use **Security → Report a vulnerability** on the GitHub page
if it is available; otherwise open an issue that only says you have a security report, without the details.
