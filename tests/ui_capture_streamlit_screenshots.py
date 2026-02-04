#!/usr/bin/env python3
"""
Streamlit UI Screenshot Capture
===============================

Uses Playwright to capture UI screenshots of the Streamlit app:
- Upload state
- Results after processing (prediction, reliability, GradCAM, etc.)

Prerequisites:
    pip install playwright
    playwright install chromium

Usage:
    python tests/ui_capture_streamlit_screenshots.py
    python tests/ui_capture_streamlit_screenshots.py --output-dir demo_artifacts/ui
    python tests/ui_capture_streamlit_screenshots.py --no-headless  # Show browser

Output:
    demo_artifacts/ui/streamlit_upload.png
    demo_artifacts/ui/streamlit_results_prediction.png
    demo_artifacts/ui/streamlit_results_reliability.png
    demo_artifacts/ui/streamlit_results_gradcam.png
    demo_artifacts/ui/streamlit_results_full.png

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import subprocess
import sys
import time
import os
from pathlib import Path
from typing import Optional

# Project root
ROOT = Path(__file__).resolve().parents[1]


def wait_for_server(url: str, timeout: int = 60) -> bool:
    """Wait for Streamlit server to become available."""
    import urllib.request
    import urllib.error

    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(1)
    return False


def start_streamlit_server(port: int = 8501) -> subprocess.Popen:
    """Start Streamlit server as a subprocess."""
    env = os.environ.copy()
    env['STREAMLIT_SERVER_HEADLESS'] = 'true'
    env['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'

    app_path = ROOT / 'app_streamlit.py'

    print(f"Starting Streamlit server on port {port}...")
    process = subprocess.Popen(
        [
            sys.executable, '-m', 'streamlit', 'run',
            str(app_path),
            '--server.port', str(port),
            '--server.headless', 'true',
            '--browser.gatherUsageStats', 'false',
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    return process


def find_test_image() -> Optional[Path]:
    """Find a test image to upload."""
    # Try demo_assets first
    demo_cases = ROOT / 'demo_assets' / 'gradcam_cases'
    for img in demo_cases.glob('*_original.jpg'):
        return img

    # Fallback to test data
    test_dir = ROOT / 'data' / 'Testing'
    if test_dir.exists():
        for class_dir in test_dir.iterdir():
            if class_dir.is_dir():
                for img in class_dir.glob('*.jpg'):
                    return img

    return None


def capture_streamlit_screenshots(
    output_dir: Path,
    base_url: str = "http://localhost:8501",
    headless: bool = True,
):
    """Capture Streamlit UI screenshots."""
    from playwright.sync_api import sync_playwright

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find test image
    test_image = find_test_image()
    if not test_image:
        print("Error: No test image found for upload")
        return

    print(f"Using test image: {test_image}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            viewport={'width': 1400, 'height': 1000},
            device_scale_factor=2,
        )
        page = context.new_page()

        try:
            # Navigate to Streamlit app
            print("\n1. Loading Streamlit app...")
            page.goto(base_url, timeout=60000)

            # Wait for Streamlit to fully load (it has a loading state)
            page.wait_for_load_state('networkidle')
            time.sleep(3)  # Extra time for Streamlit components

            # Screenshot: Upload state
            print("\n2. Capturing upload state...")
            output_path = output_dir / "streamlit_upload.png"
            page.screenshot(path=str(output_path), full_page=False)
            print(f"   Saved: {output_path}")

            # Upload test image
            print("\n3. Uploading test image...")

            # Find the file uploader - Streamlit uses a specific structure
            # The actual file input is hidden, we need to set files via JavaScript
            file_input = page.locator('input[type="file"]').first
            file_input.set_input_files(str(test_image))

            print("   Waiting for processing...")
            # Wait for processing (Streamlit shows spinner)
            time.sleep(5)  # Initial processing start

            # Wait for results to appear - look for reliability badge or prediction
            try:
                # Try waiting for elements that indicate results are ready
                page.wait_for_selector('text=Prediction', timeout=120000)
                print("   Results loaded!")
            except:
                print("   Warning: Results may not have fully loaded")

            # Additional wait for all components to render
            time.sleep(5)

            # Screenshot: Full results page
            print("\n4. Capturing full results page...")
            output_path = output_dir / "streamlit_results_full.png"
            page.screenshot(path=str(output_path), full_page=True)
            print(f"   Saved: {output_path}")

            # Scroll to prediction section and screenshot
            print("\n5. Capturing prediction section...")
            try:
                # Look for the prediction header
                pred_element = page.locator('text=Stage 1: Prediction').first
                if pred_element.is_visible():
                    pred_element.scroll_into_view_if_needed()
                    time.sleep(1)
                    output_path = output_dir / "streamlit_results_prediction.png"
                    page.screenshot(path=str(output_path), full_page=False)
                    print(f"   Saved: {output_path}")
            except Exception as e:
                print(f"   Could not capture prediction section: {e}")

            # Scroll to reliability section and screenshot
            print("\n6. Capturing reliability badge section...")
            try:
                # Look for reliability badge (colored div with badge text)
                reliability_selectors = [
                    'text=RELIABLE',
                    'text=NEEDS REVIEW',
                    'text=UNRELIABLE',
                    'text=Reliability',
                ]
                for selector in reliability_selectors:
                    try:
                        element = page.locator(selector).first
                        if element.is_visible(timeout=2000):
                            element.scroll_into_view_if_needed()
                            time.sleep(1)
                            output_path = output_dir / "streamlit_results_reliability.png"
                            page.screenshot(path=str(output_path), full_page=False)
                            print(f"   Saved: {output_path}")
                            break
                    except:
                        continue
            except Exception as e:
                print(f"   Could not capture reliability section: {e}")

            # Scroll to GradCAM section and screenshot
            print("\n7. Capturing GradCAM section...")
            try:
                gradcam_element = page.locator('text=Grad-CAM').first
                if gradcam_element.is_visible():
                    gradcam_element.scroll_into_view_if_needed()
                    time.sleep(1)
                    output_path = output_dir / "streamlit_results_gradcam.png"
                    page.screenshot(path=str(output_path), full_page=False)
                    print(f"   Saved: {output_path}")
            except Exception as e:
                print(f"   Could not capture GradCAM section: {e}")

            # Screenshot: Triage section
            print("\n8. Capturing triage section...")
            try:
                triage_element = page.locator('text=Triage').first
                if triage_element.is_visible():
                    triage_element.scroll_into_view_if_needed()
                    time.sleep(1)
                    output_path = output_dir / "streamlit_results_triage.png"
                    page.screenshot(path=str(output_path), full_page=False)
                    print(f"   Saved: {output_path}")
            except Exception as e:
                print(f"   Could not capture triage section: {e}")

        except Exception as e:
            print(f"\nError during capture: {e}")
            # Save error screenshot
            try:
                error_path = output_dir / "streamlit_error.png"
                page.screenshot(path=str(error_path), full_page=True)
                print(f"   Error screenshot saved: {error_path}")
            except:
                pass

        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(
        description='Capture Streamlit UI screenshots'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'demo_artifacts' / 'ui',
        help='Output directory for screenshots'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8501,
        help='Port to run Streamlit server on'
    )
    parser.add_argument(
        '--no-server',
        action='store_true',
        help='Skip starting Streamlit server (assume already running)'
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        default=True,
        help='Run browser in headless mode (default: True)'
    )
    parser.add_argument(
        '--no-headless',
        action='store_true',
        help='Run browser with visible window'
    )

    args = parser.parse_args()

    headless = not args.no_headless
    base_url = f"http://localhost:{args.port}"
    streamlit_process = None

    print("=" * 60)
    print("AutoScanAI Streamlit UI Screenshot Capture")
    print("=" * 60)

    try:
        # Check if playwright is installed
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("\nError: Playwright not installed. Install with:")
            print("  pip install playwright")
            print("  playwright install chromium")
            return 1

        # Start Streamlit server if needed
        if not args.no_server:
            streamlit_process = start_streamlit_server(args.port)

            print(f"Waiting for Streamlit server at {base_url}...")
            if not wait_for_server(base_url, timeout=90):
                print("Error: Streamlit server did not start within timeout")
                # Print any stderr output for debugging
                if streamlit_process.stderr:
                    stderr_output = streamlit_process.stderr.read()
                    if stderr_output:
                        print(f"Server stderr: {stderr_output.decode()[:500]}")
                return 1

            print("Streamlit server is ready!")
            time.sleep(3)  # Extra buffer for full initialization
        else:
            print(f"Using existing server at {base_url}")

        # Capture screenshots
        capture_streamlit_screenshots(
            output_dir=args.output_dir,
            base_url=base_url,
            headless=headless,
        )

        print("\n" + "=" * 60)
        print("Screenshot capture complete!")
        print("=" * 60)
        print(f"\nOutput directory: {args.output_dir}")
        print("\nGenerated files:")
        for f in sorted(args.output_dir.glob("streamlit*.png")):
            print(f"  - {f.name}")

        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 1

    finally:
        if streamlit_process:
            print("\nStopping Streamlit server...")
            streamlit_process.terminate()
            try:
                streamlit_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                streamlit_process.kill()


if __name__ == '__main__':
    sys.exit(main())
