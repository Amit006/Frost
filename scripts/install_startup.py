"""Register frost.py as a Windows startup item under HKCU Run."""
import sys
import winreg
from pathlib import Path

_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_APP_NAME = "Frost"


def install():
    frost_root = Path(__file__).resolve().parent.parent
    bat = frost_root / "scripts" / "start_frost.bat"
    venv_python = frost_root / ".venv" / "Scripts" / "python.exe"
    if not venv_python.exists():
        print("WARNING: .venv not found — run: python -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt")
    if not bat.exists():
        print(f"ERROR: {bat} not found — run install_startup.py from the Frost directory")
        sys.exit(1)

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REG_KEY, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, _APP_NAME, 0, winreg.REG_SZ, str(bat))
    print(f"Frost registered at startup: {bat}")


def uninstall():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REG_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _APP_NAME)
        print("Frost removed from startup.")
    except FileNotFoundError:
        print("Frost was not in startup.")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "install"
    if action == "uninstall":
        uninstall()
    else:
        install()
