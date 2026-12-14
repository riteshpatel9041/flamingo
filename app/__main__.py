"""`python -m app` starts Flamingo and opens the browser."""
import threading
import webbrowser

import uvicorn

from app.config import HOST, PORT


def main() -> None:
    url = f"http://{HOST}:{PORT}"
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\n  Flamingo is running at {url}  (press Ctrl+C to stop)\n")
    uvicorn.run("app.main:app", host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
