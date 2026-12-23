"""Edit the bot's settings from a shell. Restart the bot to apply them.

    python -m app.configure                  list every setting
    python -m app.configure set KEY VALUE    store a value
    python -m app.configure set KEY          ask for the value without echoing it
    python -m app.configure reset KEY        go back to the default
"""
from __future__ import annotations

import sys
from getpass import getpass

from . import config  # noqa: F401  (opens the settings store in DATA_DIR)
from . import settings as store


def _show() -> None:
    for spec in store.SPECS:
        value = getattr(store.settings, spec.key)
        shown = ("(set)" if value else "(not set)") if spec.secret else (value if value != "" else "(blank)")
        mark = "" if store.is_stored(spec.key) else "  [default]"
        print(f"{spec.key} = {shown}{mark}\n    {spec.help}")


def main(argv: list[str]) -> int:
    try:
        match argv:
            case []:
                _show()
            case ["set", key]:
                store.set_value(key, getpass(f"{key}: "))
                print(f"{key} saved. Restart the bot to apply it.")
            case ["set", key, value]:
                store.set_value(key, value)
                print(f"{key} saved. Restart the bot to apply it.")
            case ["reset", key]:
                store.reset(key)
                print(f"{key} is back to its default. Restart the bot to apply it.")
            case _:
                print(__doc__.strip(), file=sys.stderr)
                return 2
    except store.SettingsError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
