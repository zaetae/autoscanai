#!/usr/bin/env python3
"""
UI Screenshot Capture for Demo Cases
=====================================

Uses Playwright to capture UI screenshots of various demo scenarios:
- OK case (high confidence, good GradCAM)
- Low confidence warning
- No CAM warning
- Reliability RED (unreliable) badge

Prerequisites:
    pip install playwright
    playwright install chromium

Usage:
    python tests/ui_capture_demo_screenshots.py
    python tests/ui_capture_demo_screenshots.py --output-dir demo_artifacts/ui
    python tests/ui_capture_demo_screenshots.py --headless 0  # Show browser window
    python tests/ui_capture_demo_screenshots.py --cases Te-no_0010 Te-no_0202

Output:
    demo_artifacts/ui/ui_ok_Te-no_0010.png
    demo_artifacts/ui/ui_low_conf_warning_Te-no_0010.png
    ...

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import subprocess
import sys
import time
import signal
import os
import atexit
from pathlib import Path
from typing import Optional, List
from datetime import datetime
from contextlib import contextmanager

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Global reference to Flask process for cleanup
_flask_process: Optional[subprocess.Popen] = None


def cleanup_flask():
    """Cleanup function to ensure Flask server is stopped."""
    global _flask_process
    if _flask_process is not None:
        print("\n[Cleanup] Stopping Flask server...")
        try:
            _flask_process.terminate()
            _flask_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            print("[Cleanup] Force killing Flask server...")
            _flask_process.kill()
            _flask_process.wait(timeout=2)
        except Exception as e:
            print(f"[Cleanup] Error stopping server: {e}")
        finally:
            _flask_process = None


# Register cleanup on exit
atexit.register(cleanup_flask)


def signal_handler(signum, frame):
    """Handle interrupt signals gracefully."""
    print(f"\n[Signal] Received signal {signum}, cleaning up...")
    cleanup_flask()
    sys.exit(1)


# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def wait_for_server(url: str, timeout: int = 30) -> bool:
    """Wait for Flask server to become available."""
    import urllib.request
    import urllib.error

    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(0.5)
    return False


def start_flask_server(port: int = 5001) -> subprocess.Popen:
    """Start Flask server as a subprocess."""
    global _flask_process

    env = os.environ.copy()
    env['FLASK_ENV'] = 'development'
    env['AUTOSCANAI_DEMO_MODE'] = '1'

    # Use the run_demo_server.py script if available
    demo_script = ROOT / 'scripts' / 'run_demo_server.py'
    if demo_script.exists():
        cmd = [sys.executable, str(demo_script), '--port', str(port), '--host', '127.0.0.1']
    else:
        # Fallback to direct app
        app_path = ROOT / 'app_flask.py'
        cmd = [sys.executable, str(app_path)]

    print(f"Starting Flask server on port {port}...")
    print(f"  Command: {' '.join(cmd)}")

    process = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    _flask_process = process
    return process


def dump_debug_html(page, output_dir: Path, name: str) -> Path:
    """Dump page HTML content for debugging."""
    debug_path = output_dir / f"{name}_debug.html"
    try:
        content = page.content()
        with open(debug_path, 'w', encoding='utf-8') as f:
            f.write(f"<!-- Captured at {datetime.now().isoformat()} -->\n")
            f.write(f"<!-- URL: {page.url} -->\n")
            f.write(content)
        return debug_path
    except Exception as e:
        print(f"    Failed to dump HTML: {e}")
        return None


def wait_for_viewer_loaded(page, timeout_ms: int = 45000) -> tuple[bool, str]:
    """
    Wait for the viewer to finish loading by checking for specific elements.

    Returns:
        (success, reason) tuple
    """
    # List of selectors that indicate successful load (in priority order)
    success_selectors = [
        # Primary: prediction result badge
        '.prediction-badge',
        '.reliability-badge',
        '[data-testid="prediction-result"]',
        # Secondary: results container with content
        '#results:not(:empty)',
        '.result-card',
        '.prediction-card',
        # Tertiary: GradCAM image loaded
        '.gradcam-image',
        'img[src*="gradcam"]',
        'img[src*="cam_overlay"]',
        # Fallback: any substantial content in results
        '#results img',
        '#results .card',
    ]

    # Selectors that indicate an error state
    error_selectors = [
        '#error:visible',
        '.error-message:visible',
        '.alert-danger:visible',
    ]

    start_time = time.time()
    elapsed_ms = 0

    while elapsed_ms < timeout_ms:
        # Check for error state first
        for selector in error_selectors:
            try:
                if page.locator(selector).first.is_visible(timeout=100):
                    error_text = page.locator(selector).first.text_content() or "Unknown error"
                    return True, f"error_displayed: {error_text[:100]}"
            except:
                pass

        # Check for success selectors
        for selector in success_selectors:
            try:
                locator = page.locator(selector).first
                if locator.is_visible(timeout=100):
                    return True, f"found: {selector}"
            except:
                pass

        # Also check if loading indicator disappeared
        try:
            loading = page.locator('#loading, .loading-spinner, .spinner').first
            if not loading.is_visible(timeout=100):
                # Loading gone but no results - wait a bit more
                time.sleep(0.5)
                # Re-check results
                try:
                    if page.locator('#results').first.is_visible(timeout=500):
                        inner = page.locator('#results').inner_html()
                        if len(inner) > 50:  # Has substantial content
                            return True, "results_has_content"
                except:
                    pass
        except:
            pass

        time.sleep(0.3)
        elapsed_ms = int((time.time() - start_time) * 1000)

    return False, f"timeout after {timeout_ms}ms"


def capture_screenshots(
    output_dir: Path,
    base_url: str = "http://localhost:5001",
    headless: bool = True,
    cases: List[str] = None,
    max_time_per_scenario: int = 90,
):
    """Capture UI screenshots for different demo scenarios."""
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

    output_dir.mkdir(parents=True, exist_ok=True)

    if cases is None:
        cases = ['Te-no_0010']

    # Define scenario templates (will be applied to each case)
    scenario_templates = [
        {
            'suffix': 'ok',
            'params': '',
            'description': 'Normal case with high confidence',
        },
        {
            'suffix': 'low_conf_warning',
            'params': '&force_low_conf=1',
            'description': 'Low confidence warning scenario',
        },
        {
            'suffix': 'no_cam_warning',
            'params': '&force_no_cam=1',
            'description': 'No CAM generated warning',
        },
        {
            'suffix': 'reliability_red',
            'params': '&force_unreliable=1',
            'description': 'Unreliable (red) badge scenario',
        },
    ]

    # Build full scenario list
    scenarios = []
    for case_id in cases:
        for template in scenario_templates:
            scenarios.append({
                'name': f"ui_{template['suffix']}_{case_id}",
                'case_id': case_id,
                'params': template['params'],
                'description': f"{template['description']} ({case_id})",
            })

    results = []
    browser = None

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                viewport={'width': 1400, 'height': 900},
                device_scale_factor=2,  # High DPI for crisp screenshots
            )
            page = context.new_page()

            for scenario in scenarios:
                scenario_start = time.time()
                result = {'name': scenario['name'], 'success': False, 'file': None, 'error': None}

                print(f"\n{'='*60}")
                print(f"Capturing: {scenario['name']}")
                print(f"Description: {scenario['description']}")
                print(f"Max time: {max_time_per_scenario}s")
                print(f"{'='*60}")

                try:
                    # Build the debug viewer URL
                    viewer_url = f"{base_url}/debug/viewer?case={scenario['case_id']}{scenario['params']}"
                    print(f"  URL: {viewer_url}")

                    # Navigate with timeout
                    nav_timeout = min(60000, max_time_per_scenario * 1000 // 2)
                    response = page.goto(viewer_url, timeout=nav_timeout)

                    # Check HTTP status
                    if response and response.status >= 400:
                        print(f"  ERROR: Page returned HTTP {response.status}")
                        debug_path = dump_debug_html(page, output_dir, scenario['name'])
                        if debug_path:
                            print(f"  Debug HTML: {debug_path}")

                        error_path = output_dir / f"{scenario['name']}_http{response.status}.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        print(f"  Error screenshot: {error_path}")
                        result['error'] = f"HTTP {response.status}"
                        result['file'] = str(error_path)
                        results.append(result)
                        continue

                    # Wait for network idle first
                    try:
                        page.wait_for_load_state('networkidle', timeout=15000)
                    except PlaywrightTimeout:
                        print("  Warning: Network idle timeout, continuing...")

                    # Wait for viewer to load with smart detection
                    remaining_time = max_time_per_scenario - (time.time() - scenario_start)
                    wait_timeout = max(10000, int(remaining_time * 1000 * 0.7))

                    loaded, reason = wait_for_viewer_loaded(page, timeout_ms=wait_timeout)
                    print(f"  Load status: {reason}")

                    if not loaded:
                        print(f"  WARNING: Viewer did not fully load")
                        debug_path = dump_debug_html(page, output_dir, scenario['name'])
                        if debug_path:
                            print(f"  Debug HTML dumped: {debug_path}")

                    # Check for Flask error page
                    page_content = page.content()
                    if 'Not Found' in page_content and 'Flask' in page_content:
                        print(f"  ERROR: Flask 404 page detected!")
                        debug_path = dump_debug_html(page, output_dir, scenario['name'])
                        error_path = output_dir / f"{scenario['name']}_flask404.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        result['error'] = "Flask 404"
                        result['file'] = str(error_path)
                        results.append(result)
                        continue

                    # Extra time for animations
                    page.wait_for_timeout(1500)

                    # Capture screenshot
                    output_path = output_dir / f"{scenario['name']}.png"
                    page.screenshot(path=str(output_path), full_page=True)
                    print(f"  Saved: {output_path}")

                    result['success'] = True
                    result['file'] = str(output_path)

                except PlaywrightTimeout as e:
                    elapsed = time.time() - scenario_start
                    print(f"  TIMEOUT after {elapsed:.1f}s: {e}")
                    result['error'] = f"Timeout: {str(e)[:50]}"

                    # Dump debug info
                    try:
                        debug_path = dump_debug_html(page, output_dir, scenario['name'])
                        if debug_path:
                            print(f"  Debug HTML: {debug_path}")

                        error_path = output_dir / f"{scenario['name']}_timeout.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        print(f"  Timeout screenshot: {error_path}")
                        result['file'] = str(error_path)
                    except Exception as dump_err:
                        print(f"  Failed to dump debug info: {dump_err}")

                except Exception as e:
                    elapsed = time.time() - scenario_start
                    print(f"  ERROR after {elapsed:.1f}s: {e}")
                    result['error'] = str(e)[:100]

                    # Try to capture error state
                    try:
                        debug_path = dump_debug_html(page, output_dir, scenario['name'])
                        error_path = output_dir / f"{scenario['name']}_error.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        print(f"  Error screenshot: {error_path}")
                        result['file'] = str(error_path)
                    except:
                        pass

                finally:
                    results.append(result)
                    elapsed = time.time() - scenario_start
                    print(f"  Time: {elapsed:.1f}s")

            browser.close()
            browser = None

    except Exception as e:
        print(f"\nFATAL ERROR in capture loop: {e}")
        if browser:
            try:
                browser.close()
            except:
                pass
        raise

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Capture UI screenshots for demo scenarios',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python tests/ui_capture_demo_screenshots.py
    python tests/ui_capture_demo_screenshots.py --cases Te-no_0010 Te-no_0202
    python tests/ui_capture_demo_screenshots.py --headless 0 --output-dir demo_artifacts/ui
        """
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
        default=5001,
        help='Port to run Flask server on'
    )
    parser.add_argument(
        '--no-server',
        action='store_true',
        help='Skip starting Flask server (assume already running)'
    )
    parser.add_argument(
        '--headless',
        type=str,
        default='1',
        help='Run browser in headless mode: 1=headless (default), 0=visible window'
    )
    parser.add_argument(
        '--cases',
        nargs='+',
        default=['Te-no_0010'],
        help='Case IDs to capture (default: Te-no_0010)'
    )
    parser.add_argument(
        '--max-time',
        type=int,
        default=90,
        help='Max time per scenario in seconds (default: 90)'
    )

    args = parser.parse_args()

    # Parse headless flag
    headless = args.headless.lower() in ('1', 'true', 'yes')

    base_url = f"http://localhost:{args.port}"
    flask_process = None

    print("=" * 60)
    print("AutoScanAI UI Screenshot Capture")
    print("=" * 60)
    print(f"Cases: {args.cases}")
    print(f"Headless: {headless}")
    print(f"Output: {args.output_dir}")
    print(f"Max time/scenario: {args.max_time}s")

    try:
        # Check if playwright is installed
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("\nError: Playwright not installed. Install with:")
            print("  pip install playwright")
            print("  playwright install chromium")
            return 1

        # Start Flask server if needed
        if not args.no_server:
            flask_process = start_flask_server(args.port)

            # Wait for server to be ready
            print(f"\nWaiting for Flask server at {base_url}...")
            if not wait_for_server(f"{base_url}/health", timeout=60):
                # Try root URL
                if not wait_for_server(base_url, timeout=10):
                    print("Error: Flask server did not start within timeout")
                    return 1

            print("Flask server is ready!")
            time.sleep(2)  # Extra buffer for full initialization
        else:
            print(f"\nUsing existing server at {base_url}")

        # Capture screenshots
        results = capture_screenshots(
            output_dir=args.output_dir,
            base_url=base_url,
            headless=headless,
            cases=args.cases,
            max_time_per_scenario=args.max_time,
        )

        # Print summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)

        success_count = sum(1 for r in results if r['success'])
        fail_count = len(results) - success_count

        print(f"\nTotal: {len(results)} scenarios")
        print(f"Success: {success_count}")
        print(f"Failed: {fail_count}")

        print(f"\nOutput directory: {args.output_dir}")
        print("\nGenerated files:")
        for r in results:
            status = "OK" if r['success'] else "FAIL"
            if r['file']:
                print(f"  [{status}] {Path(r['file']).name}")
                if r['error']:
                    print(f"        Error: {r['error']}")
            else:
                print(f"  [{status}] {r['name']} - no file generated")
                if r['error']:
                    print(f"        Error: {r['error']}")

        return 0 if fail_count == 0 else 1

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 1

    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        # Cleanup handled by atexit and signal handlers
        cleanup_flask()


if __name__ == '__main__':
    sys.exit(main())
