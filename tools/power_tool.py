"""System power controls — shutdown, restart, sleep, lock."""
import subprocess
import sys

from core.logging_setup import get_logger

logger = get_logger(__name__)


class PowerTool:
    """Execute Windows power commands with a confirmation delay."""

    ACTIONS = {
        "shutdown": ["shutdown", "/s", "/t", "5"],
        "restart": ["shutdown", "/r", "/t", "5"],
        "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0", "1", "0"],
        "lock": ["rundll32.exe", "user32.dll,LockWorkStation"],
        "cancel": ["shutdown", "/a"],
    }

    def execute(self, action: str) -> str:
        action = action.lower().strip()
        if action not in self.ACTIONS:
            return f"Unknown action '{action}'. Use: {', '.join(self.ACTIONS)}"
        cmd = self.ACTIONS[action]
        try:
            subprocess.Popen(cmd, shell=False)
            logger.info("Power action executed: %s", action)
            if action == "shutdown":
                return "Shutting down in 5 seconds. Say 'cancel shutdown' to abort."
            elif action == "restart":
                return "Restarting in 5 seconds. Say 'cancel shutdown' to abort."
            elif action == "sleep":
                return "Going to sleep now."
            elif action == "lock":
                return "Workstation locked."
            elif action == "cancel":
                return "Shutdown cancelled."
            return f"Executed: {action}"
        except Exception as exc:
            logger.error("Power action '%s' failed: %s", action, exc)
            return f"Failed to {action}: {exc}"
