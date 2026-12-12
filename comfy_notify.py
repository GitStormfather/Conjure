#!/usr/bin/env python3
"""
comfy_notify.py - a Windows notification when Conjure needs you (a download question, a finished run, a plan to
approve, a problem). Shown through Windows' own notification centre with PowerShell; nothing is installed and nothing
leaves the computer. On Linux it uses notify-send (not tested yet), if the system has it. If notifications are off,
it does nothing.

When the engine runs inside the Conjure window, the window shows the notifications (the engine is told so by the
CONJURE_WINDOW environment variable), so each one appears only once.
"""
import os, subprocess, sys
from xml.sax.saxutils import escape

APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"   # PowerShell's registered app id

SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($env:CONJURE_TOAST)
$toast = New-Object Windows.UI.Notifications.ToastNotification $xml
$toast.Tag = 'conjure'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:CONJURE_APP).Show($toast)
"""


def notify(title, text, wait=False):
    """Show a notification. Never raises; returns the process that shows it (or None)."""
    if os.environ.get("CONJURE_NO_NOTIFY"):
        return None
    if os.name != "nt":
        import shutil
        if not shutil.which("notify-send"):
            return None
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            p = subprocess.Popen(["notify-send", "--app-name=Conjure", "--icon=" + os.path.join(here, "conjure.png"),
                                  str(title)[:120], str(text)[:300]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE)
            if wait:
                p.wait(timeout=30)
            return p
        except Exception:
            return None
    xml = ('<toast><visual><binding template="ToastGeneric"><text>%s</text><text>%s</text></binding></visual>'
           '<audio src="ms-winsoundevent:Notification.Default"/></toast>') % (escape(str(title)[:120]), escape(str(text)[:300]))
    env = dict(os.environ, CONJURE_TOAST=xml, CONJURE_APP=APP_ID)
    try:
        p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", SCRIPT],
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if wait:
            p.wait(timeout=30)
        return p
    except Exception:
        return None


def engine_notify(title, text):
    """From the engine: only when no Conjure window is showing it (the window notifies by itself)."""
    if not os.environ.get("CONJURE_WINDOW"):
        notify(title, text)


if __name__ == "__main__":
    p = notify(sys.argv[1] if len(sys.argv) > 1 else "Conjure", sys.argv[2] if len(sys.argv) > 2 else "A test notification", wait=True)
    err = p.stderr.read().decode("utf-8", "replace").strip() if p else "not shown"
    print("shown" if p and p.returncode == 0 else "failed: " + err)
