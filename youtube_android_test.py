#!/usr/bin/env python3
"""
Appium-based rewrite of the original YouTube Android test.

Behavior kept close to the original structure:
- class Adb
- methods like get_devices, connect_devices, execute_cmd, open_interop_app,
  enable_stats_for_nerds, wait_for_video_ui, fetch_stats_for_nerds, etc.

What changed:
- UiAutomator2 direct session calls are replaced by Appium sessions.
- UI queries are done by parsing Appium page_source (XML) to keep the same
  selector style and method structure.
- Screen taps and swipes are performed through Appium mobile gestures.
- Screenshots are captured through Appium instead of adb exec-out.

Requirements:
    pip install Appium-Python-Client pytesseract opencv-python requests
    # plus Tesseract OCR installed on the machine
    # Appium server 2.x running on http://127.0.0.1:4723
    # UiAutomator2 driver installed: appium driver install uiautomator2
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import pytesseract
import requests
from appium import webdriver
from appium.options.android import UiAutomator2Options


logging.basicConfig(
    filename="youtube_test.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_bounds(bounds: str) -> Optional[Tuple[int, int, int, int]]:
    nums = re.findall(r"\d+", bounds or "")
    if len(nums) != 4:
        return None
    return tuple(map(int, nums))  # type: ignore[return-value]


def _center(bounds: str) -> Optional[Tuple[int, int]]:
    parsed = _parse_bounds(bounds)
    if not parsed:
        return None
    x1, y1, x2, y2 = parsed
    return ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class _NodeMatch:
    bounds: str
    text: str = ""
    desc: str = ""
    resource_id: str = ""
    class_name: str = ""


class _ElementProxy:
    """
    Lightweight proxy to preserve the original uiautomator2-style usage:
        d(resourceId="...").exists
        d(textContains="...").click()
        d(textMatches="...").wait(timeout=5)
    """

    def __init__(self, session: "DeviceSession", selector: dict):
        self.session = session
        self.selector = selector

    def _nodes(self) -> List[_NodeMatch]:
        return self.session.find_nodes(**self.selector)

    @property
    def exists(self) -> bool:
        return bool(self._nodes())

    def wait(self, timeout: int = 10) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.exists:
                return True
            time.sleep(0.5)
        return False

    def click(self) -> bool:
        nodes = self._nodes()
        if not nodes:
            return False
        return self.session.click_bounds(nodes[0].bounds)


class DeviceSession:
    def __init__(self, driver: webdriver.Remote, serial: str):
        self.driver = driver
        self.serial = serial

    def app_start(self, package: str) -> None:
        self.driver.activate_app(package)

    def dump_hierarchy(self, compressed: bool = False) -> str:
        # Appium page_source is already XML and comparable to uiautomator2 dump.
        return self.driver.page_source

    def click(self, x: float, y: float) -> None:
        self.driver.execute_script("mobile: clickGesture", {"x": int(x), "y": int(y)})

    def swipe_ext(self, direction: str, scale: float = 0.7) -> None:
        size = self.driver.get_window_size()

        self.driver.execute_script(
            "mobile: swipeGesture",
            {
                "left": int(size["width"] * 0.1),
                "top": int(size["height"] * 0.1),
                "width": int(size["width"] * 0.8),
                "height": int(size["height"] * 0.8),
                "direction": direction,
                "percent": float(scale),
            },
        )

    def window_size(self) -> Tuple[int, int]:
        size = self.driver.get_window_size()
        return size["width"], size["height"]

    def click_bounds(self, bounds: str) -> bool:
        center = _center(bounds)
        if not center:
            return False
        x, y = center
        self.click(x, y)
        return True

    def __call__(self, **selector) -> _ElementProxy:
        return _ElementProxy(self, selector)

    def find_nodes(
        self,
        resourceId: Optional[str] = None,
        text: Optional[str] = None,
        textContains: Optional[str] = None,
        textMatches: Optional[str] = None,
        description: Optional[str] = None,
        descriptionContains: Optional[str] = None,
        descriptionMatches: Optional[str] = None,
    ) -> List[_NodeMatch]:
        xml = self.dump_hierarchy()
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            return []

        matches: List[_NodeMatch] = []
        for node in root.iter():
            if not isinstance(node.tag, str):
                continue

            attrs = node.attrib
            node_text = attrs.get("text", "")
            node_desc = attrs.get("content-desc", "")
            node_rid = attrs.get("resource-id", "")
            node_cls = attrs.get("class", "")
            node_bounds = attrs.get("bounds", "")

            if not node_bounds:
                continue

            ok = True
            if resourceId is not None and node_rid != resourceId:
                ok = False
            if text is not None and node_text != text:
                ok = False
            if textContains is not None and textContains not in node_text:
                ok = False
            if textMatches is not None and not re.search(textMatches, node_text or "", re.I | re.S):
                ok = False
            if description is not None and node_desc != description:
                ok = False
            if descriptionContains is not None and descriptionContains not in node_desc:
                ok = False
            if descriptionMatches is not None and not re.search(descriptionMatches, node_desc or "", re.I | re.S):
                ok = False

            if ok:
                matches.append(
                    _NodeMatch(
                        bounds=node_bounds,
                        text=node_text,
                        desc=node_desc,
                        resource_id=node_rid,
                        class_name=node_cls,
                    )
                )

        return matches

    def find_nodes_by_selector(self, selector: dict) -> List[_NodeMatch]:
        return self.find_nodes(**selector)


class Adb:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5037,
        upstream_port: Optional[str] = None,
        appium_url: str = "http://127.0.0.1:4723",
        system_port_start: int = 8200,
    ):
        self.host = host
        self.port = port
        self.upstream_port = upstream_port
        self.appium_url = appium_url
        self.system_port_start = system_port_start

        self.devices: Dict[str, DeviceSession] = {}
        self.adb_serials: Dict[str, str] = {}
        self.u2_sessions: Dict[str, DeviceSession] = {}
        self.stats: Dict[str, dict] = {}
        self.test_serials: List[str] = []
        self.stop_signal = False

    def get_devices(self) -> List[str]:
        """Return list of connected ADB serials."""
        try:
            result = subprocess.run(
                ["adb", "devices"],
                capture_output=True,
                text=True,
                check=True,
            )
            serials = []
            for line in result.stdout.splitlines():
                line = line.strip()
                if not line or line.startswith("List of devices attached"):
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "device":
                    serials.append(parts[0])
            return serials
        except Exception as e:
            logging.info(f"Failed to query adb devices: {e}")
            return []

    def _build_driver(self, serial: str, system_port: int) -> webdriver.Remote:
        options = UiAutomator2Options()
        options.platform_name = "Android"
        options.automation_name = "UiAutomator2"
        options.device_name = serial
        options.udid = serial
        options.no_reset = True
        options.new_command_timeout = 300
        options.set_capability("appium:systemPort", system_port)
        options.set_capability("appium:skipDeviceInitialization", True)
        options.set_capability("appium:skipServerInstallation", False)
        options.set_capability("appium:disableWindowAnimation", True)
        return webdriver.Remote(self.appium_url, options=options)

    def connect_devices(self):
        """Connect to devices and create Appium sessions."""
        for idx, serial in enumerate(self.test_serials):
            try:
                system_port = self.system_port_start + idx
                driver = self._build_driver(serial, system_port)
                session = DeviceSession(driver, serial)
                self.devices[serial] = session
                self.adb_serials[serial] = serial
                self.u2_sessions[serial] = session
                logging.info(f"Connected to device: {serial} on systemPort={system_port}")
            except Exception as e:
                logging.info(f"Failed to connect to device {serial}: {e}")

    def execute_cmd(self, device_serial, cmd):
        """
        Execute a shell command on the device through Appium's mobile: shell.
        """
        driver = self.devices[device_serial].driver
        try:
            return driver.execute_script(
                "mobile: shell",
                {
                    "command": cmd,
                    "includeStderr": True,
                    "timeout": 20000,
                },
            )
        except Exception as e:
            logging.info(f"[{device_serial}] shell command failed: {cmd} -> {e}")
            return ""

    def execute_tap(self, device_serial, x, y):
        self.devices[device_serial].click(x, y)

    def execute_keyevent(self, device_serial, key_code):
        # Appium shell-based fallback to keep the method structure.
        self.execute_cmd(device_serial, f"input keyevent {key_code}")

    def open_interop_app(self, serial):
        d = self.u2_sessions[serial]
        d.app_start("com.candela.wecan")
        count = 0
        while "com.candela.wecan:id/enter_button" not in d.dump_hierarchy():
            time.sleep(1)
            logging.info(f"Waiting for Interop app to load on device {d.serial}...")
            count += 1
            if count > 15:
                raise Exception(
                    f"❌ Interop app did not load in time for device {d.serial}"
                )
        enter_test_room = d(resourceId="com.candela.wecan:id/enter_button")
        if enter_test_room.wait(timeout=10):
            enter_test_room.click()
        else:
            raise Exception(
                f"Enter button not found in Interop app for device {d.serial}"
            )
        logging.info(f"Opened Interop app on device {d.serial}")

    def enable_stats_for_nerds(self, serial):
        """
        Enable "Stats for nerds" in YouTube player on the given device.
        """
        d = self.u2_sessions[serial]
        d.click(0.2, 0.2)

        def find_and_click_stats():
            for _ in range(6):
                stats_btn = d(textMatches="(?i).*stats.*nerds.*")
                if stats_btn.exists:
                    stats_btn.click()
                    return True

                stats_btn_desc = d(descriptionMatches="(?i).*stats.*nerds.*")
                if stats_btn_desc.exists:
                    stats_btn_desc.click()
                    return True

                d.swipe_ext("up", scale=0.7)
                time.sleep(0.8)

            return False

        for _ in range(2):
            if d(resourceId="com.google.android.youtube:id/player_overflow_button").exists:
                break
            d.click(0.5, 0.5)
            time.sleep(1)

        overflow = d(resourceId="com.google.android.youtube:id/player_overflow_button")
        settings_icon = d(descriptionMatches="(?i).*settings.*")

        if overflow.exists:
            overflow.click()
        elif settings_icon.exists:
            logging.info("settings icon exists, clicking it")
            settings_icon.click()
        else:
            return False

        if find_and_click_stats():
            logging.info(f"[{serial}] Stats enabled (direct)")
            return True

        more_btn = d(text="More")
        if not more_btn.exists:
            more_btn = d(descriptionMatches="(?i).*more.*")

        if more_btn.exists:
            more_btn.click()
            time.sleep(1)

            if find_and_click_stats():
                logging.info(f"[{serial}] Stats enabled (via More)")
                return True

        settings_btn = d(textMatches="(?i).*settings.*")
        if settings_btn.exists:
            settings_btn.click()
            time.sleep(1)

            if find_and_click_stats():
                logging.info(f"[{serial}] Stats enabled (via Settings)")
                return True

        advanced_btn = d(textMatches="(?i).*advanced.*")
        if advanced_btn.exists:
            advanced_btn.click()
            time.sleep(1)

            if find_and_click_stats():
                logging.info(f"[{serial}] Stats enabled (via Advanced)")
                return True

        logging.info(f"[{serial}] Stats not found in any menu path")
        return False

    def wait_for_video_ui(self, serial, timeout=40):
        """Wait until YouTube video UI is ready and skip ads if present."""
        d = self.u2_sessions[serial]
        start = time.time()

        while time.time() - start < timeout:
            # Try common skip-ad buttons
            for selector in [
                {"textContains": "Skip"},
                {"textContains": "Skip Ad"},
                {"textContains": "Skip ads"},
                {"descriptionContains": "Skip"},
            ]:
                try:
                    if d(**selector).exists:
                        d(**selector).click()
                        logging.info(f"[{serial}] Clicked Skip Ad")
                        time.sleep(2)
                        continue
                except Exception:
                    pass

            if (
                d(descriptionContains="Ad").exists
                or d(text="Ad").exists
                or d(textContains="Sponsored").exists
            ):
                logging.info(f"[{serial}] Ad playing, waiting...")
                time.sleep(1)
                continue

            if d(resourceId="com.google.android.youtube:id/player_overflow_button").exists:
                logging.info(f"[{serial}] Video UI ready")
                return True

            time.sleep(1)

        logging.info(f"[{serial}] Timeout waiting for video UI")
        return False

    def send_stats_to_server(self):
        url = f"http://{self.upstream_port}:5002/youtube_stats"
        headers = {"Content-Type": "application/json"}

        try:
            response = requests.post(
                url,
                headers=headers,
                data=json.dumps(self.stats)
            )

            if response.status_code == 200:
                logging.info("Stats sent successfully.")
            else:
                logging.info(
                    f"Failed to send stats. Status code: {response.status_code}"
                )

        except Exception as e:
            logging.info(f"Error sending stats: {e}")

    def fetch_stats_for_nerds(self, device_serial):
        d = self.u2_sessions[device_serial]
        xml_content = d.dump_hierarchy(compressed=True)

        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as e:
            logging.info(f"[{device_serial}] XML parse failed: {e}")
            return

        raw_stats = ""
        for node in root.iter():
            if not isinstance(node.tag, str):
                continue
            text = node.attrib.get("text", "")
            if text:
                raw_stats += text + " "

        patterns = {
            "Device Serial": r"Device:\s*(.*?)\s*CPN:",
            "video_format": r"Video format:\s*(.*?)\s*Audio format:",
            "audio_format": r"Audio format:\s*(.*?)\s*Volume/Normalized:",
            "bandwidth (kbps)": r"Bandwidth:\s*([0-9.]+)\s*(kbps|mbps)",
            "readahead (s)": r"Readahead:\s*([0-9.]+)\s*s",
            "viewport": r"Viewport:\s*(.*?)\s*Dropped frames:",
            "dropped_frames": r"Dropped frames:\s*([0-9]+)\s*/\s*([0-9]+)",
        }

        stats = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, raw_stats, re.IGNORECASE | re.DOTALL)
            if match:
                if key == "dropped_frames":
                    stats["DroppedFrames"] = int(match.group(1))
                    stats["TotalFrames"] = int(match.group(2))
                elif key == "bandwidth (kbps)":
                    value = float(match.group(1))
                    unit = match.group(2).lower()
                    if unit == "kbps":
                        value /= 1000
                    stats[key] = round(value, 2)
                elif key == "readahead (s)":
                    stats["BufferHealth"] = float(match.group(1))
                elif key == "viewport":
                    stats["Viewport"] = match.group(1).strip()
                else:
                    value = match.group(1).strip()
                    if key == "video_format":
                        value = re.sub(r"\[.*?\]", "", value).strip()
                        stats["CurrentRes"] = value
                    if key == "volume_normalized":
                        value = re.sub(r"\[Copy debug info\]", "", value).strip()
                        stats[key] = value

        stats["Timestamp"] = datetime.now().strftime("%H:%M:%S")
        self.stats[device_serial] = stats
        self.send_stats_to_server()

    def check_stop_signal(self):
        """Check the stop signal from the Flask server."""
        try:
            endpoint_url = f"http://{self.upstream_port}:5002/check_stop"
            response = requests.get(endpoint_url)
            if response.status_code == 200:
                stop_signal_from_server = response.json().get("stop", False)
                if stop_signal_from_server:
                    self.stop_signal = True
                    logging.info(
                        "Stop signal received from the server. Exiting the loop."
                    )
                else:
                    logging.info("No stop signal received from the server. Continuing.")
            return self.stop_signal
        except Exception as e:
            logging.info(f"Error checking stop signal: {e}")
            return self.stop_signal

    def run_on_device(self, serial, video_url, delay, duration, resolution):
        self.execute_cmd(serial, "am force-stop com.google.android.youtube")
        time.sleep(10)

        self.execute_cmd(
            serial,
            f"am start -a android.intent.action.VIEW -d {video_url} com.google.android.youtube",
        )
        time.sleep(delay)

        self.execute_cmd(
            serial,
            "content insert --uri content://settings/system --bind name:s:accelerometer_rotation --bind value:i:0",
        )

        self.wait_for_video_ui(serial)
        if resolution:
            self.set_resolution(serial, resolution)

        self.execute_cmd(
            serial,
            "content insert --uri content://settings/system --bind name:s:user_rotation --bind value:i:1",
        )

        self.enable_stats_for_nerds(serial)

        start_time = time.time()
        end_time = start_time + duration

        while time.time() < end_time:
            self.fetch_stats_for_nerds(serial)
            time.sleep(1)
            if self.check_stop_signal():
                break

        self.execute_cmd(serial, "am force-stop com.google.android.youtube")
        self.open_interop_app(serial)
        logging.info(f"[{serial}] Test completed or stopped.")

    def run_on_multiple_devices(
        self, device_serials, video_url, delay, duration, resolution, max_workers=5
    ):
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self.run_on_device, serial, video_url, delay, duration, resolution
                )
                for serial in device_serials
            ]
            for future in futures:
                future.result()

    def get_rows(self, serial, visible_only=False):
        """Extract clickable rows from YouTube bottom sheet / RecyclerView."""
        d = self.u2_sessions[serial]

        logging.info(f"[{serial}] Dumping UI hierarchy")
        xml = d.dump_hierarchy(compressed=False)
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            logging.warning(f"[{serial}] Failed to parse XML for rows")
            return []

        with open(f"debug_ui_{serial}.xml", "w", encoding="utf-8") as f:
            f.write(xml)

        rows = []
        container_found = False

        for node in root.iter():
            if not isinstance(node.tag, str):
                continue

            res_id = node.attrib.get("resource-id", "")
            cls = node.attrib.get("class", "")

            if (
                "bottom_sheet" in res_id
                or "recycler" in res_id
                or cls == "androidx.recyclerview.widget.RecyclerView"
            ):
                container_found = True
                logging.info(f"[{serial}] Resolution container found → {res_id}")

                for child in node.iter():
                    if not isinstance(child.tag, str):
                        continue

                    if child.attrib.get("class") != "android.view.ViewGroup":
                        continue
                    if child.attrib.get("clickable") != "true":
                        continue
                    if visible_only and child.attrib.get("visible-to-user") != "true":
                        continue

                    bounds = child.attrib.get("bounds", "")
                    nums = re.findall(r"\d+", bounds)
                    if len(nums) != 4:
                        continue

                    x1, y1, x2, y2 = map(int, nums)
                    if (y2 - y1) < 60:
                        continue

                    row = {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "adapter_index": int(child.attrib.get("index", -1)),
                    }
                    rows.append(row)

                    logging.info(
                        f"[{serial}] Row detected index={row['adapter_index']} bounds={bounds}"
                    )

                break

        if not container_found:
            logging.warning(f"[{serial}] No RecyclerView / bottom sheet container found")

        rows.sort(key=lambda r: r["adapter_index"])
        logging.info(f"[{serial}] Final row order: {[r['adapter_index'] for r in rows]}")
        return rows

    def click_row(self, serial, row):
        d = self.u2_sessions[serial]

        cx = (row["x1"] + row["x2"]) // 2
        cy = (row["y1"] + row["y2"]) // 2

        width, height = d.window_size()

        logging.info(
            f"[{serial}] Clicking row index={row['adapter_index']} center=({cx},{cy}) screen=({width},{height})"
        )

        if cx < 10 or cx > width - 10:
            logging.warning(f"[{serial}] Invalid click X")
            return False
        if cy < 50 or cy > height - 50:
            logging.warning(f"[{serial}] Invalid click Y")
            return False

        d.click(cx, cy)
        logging.info(f"[{serial}] Row clicked successfully")
        return True

    def detect_resolutions_with_ocr(self, serial):
        """
        Capture device screen and use OCR to extract available video resolutions.
        """
        pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"
        screenshot_file = f"resolution_screen_{serial}.png"

        logging.info(f"[{serial}] Capturing screenshot")

        try:
            self.u2_sessions[serial].driver.get_screenshot_as_file(screenshot_file)
        except Exception as e:
            logging.error(f"[{serial}] Screenshot capture failed: {e}")
            return []

        img = cv2.imread(screenshot_file)
        if img is None:
            logging.error(f"[{serial}] Screenshot failed")
            return []

        logging.info(f"[{serial}] Screenshot shape {img.shape}")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]

        cv2.imwrite(f"processed_{serial}.png", thresh)

        text = pytesseract.image_to_string(thresh)
        logging.info(f"[{serial}] OCR text:\n{text}")

        resolutions = re.findall(r"\d{3,4}p(?:\s*Premium)?", text)

        if len(resolutions) > 1 and resolutions[0] in resolutions[1:]:
            resolutions = resolutions[1:]

        resolutions = list(dict.fromkeys(resolutions))
        logging.info(f"[{serial}] OCR resolutions detected → {resolutions}")
        return resolutions

    def set_resolution(self, serial, resolution):
        """
        Set the video playback resolution on YouTube.
        """
        d = self.u2_sessions[serial]

        logging.info(f"[{serial}] ===== Setting resolution {resolution} =====")

        for _ in range(2):
            if d(resourceId="com.google.android.youtube:id/player_overflow_button").exists:
                break
            d.click(0.5, 0.5)
            time.sleep(1)

        overflow = d(resourceId="com.google.android.youtube:id/player_overflow_button")
        if not overflow.exists:
            logging.warning(f"[{serial}] Overflow button not found")
            return False

        logging.info(f"[{serial}] Opening settings menu")
        overflow.click()
        time.sleep(1)

        quality = d(textMatches="(?i).*quality.*")
        if not quality.exists:
            quality = d(descriptionMatches="(?i).*quality.*")

        if not quality.wait(timeout=5):
            logging.warning(f"[{serial}] Quality option not found")
            return False

        logging.info(f"[{serial}] Opening Quality menu")
        quality.click()
        time.sleep(1.5)

        rows = self.get_rows(serial, visible_only=True)
        if not rows:
            logging.warning(f"[{serial}] No rows found in Quality menu")
            return False

        logging.info(f"[{serial}] Clicking last row (assumed Advanced)")
        self.click_row(serial, rows[-1])
        time.sleep(2)

        logging.info(f"[{serial}] Detecting resolutions using OCR")
        resolutions = self.detect_resolutions_with_ocr(serial)

        rows = self.get_rows(serial, visible_only=True)

        logging.info(
            f"[{serial}] Mapping resolution → rows | OCR={resolutions} rows={[r['adapter_index'] for r in rows]}"
        )

        if resolution not in resolutions:
            logging.warning(f"[{serial}] Requested resolution {resolution} not found")
            return False

        target_index = resolutions.index(resolution)
        if target_index >= len(rows):
            logging.warning(
                f"[{serial}] OCR index {target_index} exceeds row count {len(rows)}"
            )
            return False

        logging.info(f"[{serial}] Clicking resolution {resolution}")
        self.click_row(serial, rows[target_index])
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Play YouTube video automation with ad skipping"
    )
    parser.add_argument("--url", type=str, required=True, help="YouTube video URL to play")
    parser.add_argument("--duration", type=int, default=30, help="Video play duration in Minutes")
    parser.add_argument(
        "--delay", type=int, default=0, help="Delay before starting video playback (in seconds)"
    )
    parser.add_argument(
        "--devices",
        type=str,
        required=True,
        help="Comma-separated list of device serials to run the test on",
    )
    parser.add_argument(
        "--upstream_port",
        type=str,
        required=True,
        help="Upstream port for LANforge",
    )
    parser.add_argument("--resolution", type=str, help="give the desired resolution")
    parser.add_argument(
        "--appium_url",
        type=str,
        default="http://127.0.0.1:4723",
        help="Appium server URL",
    )
    parser.add_argument(
        "--system_port_start",
        type=int,
        default=8200,
        help="Starting systemPort for UiAutomator2 sessions",
    )

    args = parser.parse_args()

    video_url = args.url
    duration = int(args.duration) * 60
    resolution = args.resolution
    delay = args.delay

    adb_client = Adb(
        upstream_port=args.upstream_port,
        appium_url=args.appium_url,
        system_port_start=args.system_port_start,
    )
    device_serials = adb_client.get_devices()
    requested = [s.strip() for s in args.devices.split(",") if s.strip()]
    test_serials = [s for s in requested if s in device_serials]

    logging.info(f"Running test on devices: {test_serials}")
    logging.info(f"All connected devices: {device_serials}")

    adb_client.test_serials = test_serials
    adb_client.connect_devices()

    if test_serials:
        adb_client.run_on_multiple_devices(
            test_serials,
            video_url,
            delay,
            duration,
            resolution,
            max_workers=len(test_serials),
        )
