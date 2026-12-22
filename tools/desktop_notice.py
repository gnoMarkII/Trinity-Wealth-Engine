"""Windows notification for scheduled jobs, which otherwise fail without anyone seeing it."""
import os
import subprocess

from core.logger import get_logger

logger = get_logger(__name__)

_TOAST_SCRIPT = r"""
[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent('ToastText02')
$text = $xml.GetElementsByTagName('text')
[void]$text.Item(0).AppendChild($xml.CreateTextNode($env:NOTICE_TITLE))
[void]$text.Item(1).AppendChild($xml.CreateTextNode($env:NOTICE_MESSAGE))
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show($toast)
"""


def show_desktop_notice(title: str, message: str) -> None:
    """Show a toast. A failure is only logged: the notice must never fail the job itself."""
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _TOAST_SCRIPT],
            env={**os.environ, "NOTICE_TITLE": title, "NOTICE_MESSAGE": message},
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Desktop notice was not shown: %s", exc)
