# Contributing to Flamingo

Flamingo is owned and maintained by Ritesh Patel. Bug reports and small, focused pull requests are welcome.

## Reporting a bug

Open an issue with:

- what you did, what you expected and what happened instead;
- your Windows version, GPU (if any) and FFmpeg version (`ffmpeg -version`);
- the error text from the Flamingo window.

**Remove API keys and private file paths first.** Never attach `storage/settings.json`: it holds your keys.

## Changing the code

1. Run `setup.bat` once, then install the test tools:

   ```powershell
   venv\Scripts\python -m pip install -r requirements-dev.txt
   ```

2. Make your change. Keep Flamingo light: no new heavy dependencies, and it should still work offline with no keys.
3. New per-project settings go in `app/options.py`; the UI and the checks are built from that list.
4. Add a test for any bug you fix, then run them all (FFmpeg must be installed):

   ```powershell
   venv\Scripts\python -m pytest -q
   ```

The tests use a temporary folder, so they never touch your projects, settings or keys.

By sending a pull request you agree that your contribution is released under the [MIT License](LICENSE).
