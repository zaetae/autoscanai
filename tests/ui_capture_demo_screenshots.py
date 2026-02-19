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
    """Cleanup function to ensure Flask server is stopped reliably."""
    global _flask_process
    if _flask_process is not None:
        pid = _flask_process.pid
        print(f"\n[Cleanup] Stopping Flask server (PID {pid})...")

        # Step 1: Try graceful termination
        try:
            _flask_process.terminate()
            _flask_process.wait(timeout=3)
            print("[Cleanup] Server terminated gracefully")
        except subprocess.TimeoutExpired:
            # Step 2: Force kill
            print("[Cleanup] Server didn't stop, force killing...")
            try:
                _flask_process.kill()
                _flask_process.wait(timeout=2)
            except Exception:
                pass

            # Step 3: Kill by PID as fallback (handles child processes)
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass  # Already dead
        except Exception as e:
            print(f"[Cleanup] Error during termination: {e}")
            # Still try to kill
            try:
                _flask_process.kill()
            except:
                pass

        # Step 4: Kill any child processes (Flask may spawn workers)
        try:
            import psutil
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except:
                    pass
        except ImportError:
            pass  # psutil not available
        except psutil.NoSuchProcess:
            pass  # Already dead
        except Exception:
            pass

        _flask_process = None
        print("[Cleanup] Server cleanup complete")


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


def wait_for_viewer_loaded(page, timeout_ms: int = 60000) -> tuple[bool, str]:
    """
    Wait for the viewer to finish loading by checking for specific elements.

    Uses deterministic selectors that reliably indicate results are ready.
    Takes screenshots even if results are collapsed.

    Returns:
        (success, reason) tuple
    """
    # Primary deterministic selectors - these reliably indicate results loaded
    # These are checked in order, first match wins
    deterministic_selectors = [
        # Most reliable: these elements only appear after prediction completes
        '#prediction-class',                    # Prediction class text
        '#confidence-value',                    # Confidence percentage
        '.prediction-result',                   # Result container
        '#predictionResult',                    # Alternative ID
        'h2:has-text("Prediction")',           # Heading with prediction
        '.card-header:has-text("Prediction")', # Card header
    ]

    # Secondary selectors - less specific but still valid
    secondary_selectors = [
        '.prediction-badge',
        '.reliability-badge',
        '[data-testid="prediction-result"]',
        '.confidence-bar',
        '.result-card',
        '.prediction-card',
    ]

    # GradCAM-specific selectors (image loaded)
    gradcam_selectors = [
        'img[src*="gradcam"]:not([src=""])',
        'img[src*="cam_overlay"]:not([src=""])',
        'img[src*="/output/"]:not([src=""])',
        '.gradcam-image img',
        '#gradcamImage[src]:not([src=""])',
    ]

    # Content-based checks (fallback)
    content_checks = [
        ('#results', 100),      # Results div with min content length
        ('.main-content', 200), # Main content area
    ]

    # Selectors that indicate an error state (still valid to screenshot)
    error_selectors = [
        '#error:visible',
        '.error-message:visible',
        '.alert-danger:visible',
        '.error-alert:visible',
    ]

    # Selectors that indicate page is still loading
    loading_selectors = [
        '#loading:visible',
        '.loading-spinner:visible',
        '.spinner:visible',
        '[data-loading="true"]',
    ]

    start_time = time.time()

    while True:
        elapsed_ms = int((time.time() - start_time) * 1000)
        if elapsed_ms >= timeout_ms:
            break

        # Check for error state (still counts as "loaded" - we want to capture it)
        for selector in error_selectors:
            try:
                loc = page.locator(selector)
                if loc.count() > 0 and loc.first.is_visible(timeout=50):
                    error_text = loc.first.text_content() or "Error displayed"
                    return True, f"error_state: {error_text[:80]}"
            except:
                pass

        # Check deterministic selectors first (most reliable)
        for selector in deterministic_selectors:
            try:
                loc = page.locator(selector)
                if loc.count() > 0:
                    first = loc.first
                    if first.is_visible(timeout=50):
                        text = first.text_content() or ""
                        if text.strip():  # Has actual content
                            return True, f"deterministic: {selector}"
            except:
                pass

        # Check secondary selectors
        for selector in secondary_selectors:
            try:
                loc = page.locator(selector)
                if loc.count() > 0 and loc.first.is_visible(timeout=50):
                    return True, f"secondary: {selector}"
            except:
                pass

        # Check GradCAM image loaded
        for selector in gradcam_selectors:
            try:
                loc = page.locator(selector)
                if loc.count() > 0 and loc.first.is_visible(timeout=50):
                    src = loc.first.get_attribute('src')
                    if src and len(src) > 10:  # Has actual src
                        return True, f"gradcam_loaded: {selector}"
            except:
                pass

        # Content-based fallback check
        for container_selector, min_length in content_checks:
            try:
                loc = page.locator(container_selector)
                if loc.count() > 0:
                    html = loc.first.inner_html()
                    if len(html) > min_length:
                        # Verify not just loading placeholders
                        if 'loading' not in html.lower()[:200]:
                            return True, f"content_loaded: {container_selector} ({len(html)} chars)"
            except:
                pass

        # Check if loading indicators have cleared
        loading_visible = False
        for selector in loading_selectors:
            try:
                loc = page.locator(selector)
                if loc.count() > 0 and loc.first.is_visible(timeout=50):
                    loading_visible = True
                    break
            except:
                pass

        # If no loading indicators and we've waited at least 3s, do final content check
        if not loading_visible and elapsed_ms > 3000:
            try:
                # Check if body has substantial content (not just boilerplate)
                body_html = page.locator('body').inner_html()
                # Look for prediction-related keywords
                keywords = ['prediction', 'confidence', 'glioma', 'meningioma', 'pituitary', 'notumor', 'tumor']
                if any(kw in body_html.lower() for kw in keywords):
                    return True, "keyword_content_detected"
            except:
                pass

        time.sleep(0.25)  # Short sleep to avoid busy-waiting

    # Timeout - but still allow screenshot capture
    return False, f"timeout after {timeout_ms}ms (capture anyway)"


def capture_screenshots(
    output_dir: Path,
    base_url: str = "http://localhost:5001",
    headless: bool = True,
    cases: List[str] = None,
    max_time_per_scenario: int = 120,
):
    """
    Capture UI screenshots for different demo scenarios.

    Always captures screenshots even if page doesn't fully load or results are collapsed.
    Handles 404 errors gracefully.
    """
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
            'required': True,
        },
        {
            'suffix': 'low_conf_warning',
            'params': '&force_low_conf=1',
            'description': 'Low confidence warning scenario',
            'required': True,
        },
        {
            'suffix': 'reliability_red',
            'params': '&force_unreliable=1',
            'description': 'Unreliable (red) badge scenario',
            'required': True,
        },
        {
            'suffix': 'no_cam_warning',
            'params': '&force_no_cam=1',
            'description': 'No CAM generated warning',
            'required': False,  # Optional - not all setups support this
        },
    ]

    # Build full scenario list
    scenarios = []
    for case_id in cases:
        for template in scenario_templates:
            scenarios.append({
                'name': f"ui_{template['suffix']}",
                'case_id': case_id,
                'params': template['params'],
                'description': f"{template['description']} ({case_id})",
                'required': template.get('required', True),
            })

    # Add 404-safe check scenario (tests error handling)
    scenarios.append({
        'name': 'ui_404_handling',
        'case_id': 'NONEXISTENT_CASE_12345',
        'params': '',
        'description': '404 error handling test',
        'required': False,
        'expect_error': True,
    })

    results = []
    browser = None

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                viewport={'width': 1400, 'height': 1000},
                device_scale_factor=2,  # High DPI for crisp screenshots
            )
            page = context.new_page()

            # Set default timeouts
            page.set_default_timeout(60000)
            page.set_default_navigation_timeout(45000)

            for scenario in scenarios:
                scenario_start = time.time()
                result = {
                    'name': scenario['name'],
                    'success': False,
                    'file': None,
                    'error': None,
                    'required': scenario.get('required', True),
                }
                expect_error = scenario.get('expect_error', False)

                print(f"\n{'='*60}")
                print(f"Capturing: {scenario['name']}")
                print(f"Description: {scenario['description']}")
                print(f"Max time: {max_time_per_scenario}s")
                print(f"{'='*60}")

                try:
                    # Build the debug viewer URL
                    viewer_url = f"{base_url}/debug/viewer?case={scenario['case_id']}{scenario['params']}"
                    print(f"  URL: {viewer_url}")

                    # Navigate with generous timeout
                    nav_timeout = min(45000, max_time_per_scenario * 1000 // 2)
                    response = page.goto(viewer_url, timeout=nav_timeout, wait_until='domcontentloaded')

                    # Check HTTP status
                    http_error = response and response.status >= 400

                    if http_error:
                        print(f"  HTTP {response.status} response")
                        if expect_error:
                            print(f"  (Expected for 404 test)")
                        else:
                            print(f"  WARNING: Unexpected HTTP error")

                    # Wait for network to settle (don't fail on timeout)
                    try:
                        page.wait_for_load_state('networkidle', timeout=20000)
                    except PlaywrightTimeout:
                        print("  Note: Network idle timeout (continuing anyway)")

                    # Wait for viewer to load with smart detection
                    remaining_time = max_time_per_scenario - (time.time() - scenario_start)
                    wait_timeout = max(15000, int(remaining_time * 1000 * 0.6))

                    loaded, reason = wait_for_viewer_loaded(page, timeout_ms=wait_timeout)
                    print(f"  Load status: {reason}")

                    # Check for Flask 404/error page
                    page_content = page.content()
                    is_flask_error = (
                        ('Not Found' in page_content and 'Flask' in page_content) or
                        ('404' in page_content and 'error' in page_content.lower()) or
                        ('werkzeug' in page_content.lower())
                    )

                    if is_flask_error and not expect_error:
                        print(f"  Detected Flask error page")
                        dump_debug_html(page, output_dir, scenario['name'])

                    # Determine if this is a valid capture
                    # We capture anyway - even partial loads or errors are useful
                    is_valid_capture = loaded or expect_error or is_flask_error

                    if not loaded and not expect_error:
                        print(f"  WARNING: Page may not have fully loaded")
                        dump_debug_html(page, output_dir, scenario['name'])

                    # Extra time for CSS animations to complete
                    page.wait_for_timeout(1000)

                    # Try to expand any collapsed sections before screenshot
                    try:
                        # Click expand buttons if present
                        expand_btns = page.locator('[data-toggle="collapse"], .collapse-toggle, .expand-btn')
                        for i in range(min(3, expand_btns.count())):
                            try:
                                if expand_btns.nth(i).is_visible(timeout=100):
                                    expand_btns.nth(i).click(timeout=500)
                                    page.wait_for_timeout(200)
                            except:
                                pass
                    except:
                        pass

                    # Capture screenshot - ALWAYS capture regardless of load state
                    if is_flask_error and not expect_error:
                        output_path = output_dir / f"{scenario['name']}_error.png"
                    elif http_error and not expect_error:
                        output_path = output_dir / f"{scenario['name']}_http{response.status}.png"
                    else:
                        output_path = output_dir / f"{scenario['name']}.png"

                    page.screenshot(path=str(output_path), full_page=True)
                    print(f"  Saved: {output_path}")

                    # Determine success
                    if expect_error:
                        # For 404 test, success means we captured the error state
                        result['success'] = True
                    elif is_flask_error or http_error:
                        result['success'] = False
                        result['error'] = "Flask error page" if is_flask_error else f"HTTP {response.status}"
                    elif loaded:
                        result['success'] = True
                    else:
                        # Partial load - still captured but mark as warning
                        result['success'] = True  # We got something
                        result['error'] = f"Partial load: {reason}"

                    result['file'] = str(output_path)

                except PlaywrightTimeout as e:
                    elapsed = time.time() - scenario_start
                    print(f"  TIMEOUT after {elapsed:.1f}s: {str(e)[:80]}")
                    result['error'] = f"Timeout: {str(e)[:50]}"

                    # Still try to capture what we can
                    try:
                        dump_debug_html(page, output_dir, scenario['name'])
                        timeout_path = output_dir / f"{scenario['name']}_timeout.png"
                        page.screenshot(path=str(timeout_path), full_page=True)
                        print(f"  Captured timeout state: {timeout_path}")
                        result['file'] = str(timeout_path)
                        # Timeout with capture is partial success for optional scenarios
                        if not result['required']:
                            result['success'] = True
                    except Exception as dump_err:
                        print(f"  Failed to capture timeout state: {dump_err}")

                except Exception as e:
                    elapsed = time.time() - scenario_start
                    print(f"  ERROR after {elapsed:.1f}s: {e}")
                    result['error'] = str(e)[:100]

                    # Try to capture error state
                    try:
                        dump_debug_html(page, output_dir, scenario['name'])
                        error_path = output_dir / f"{scenario['name']}_error.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        print(f"  Captured error state: {error_path}")
                        result['file'] = str(error_path)
                    except:
                        pass

                finally:
                    results.append(result)
                    elapsed = time.time() - scenario_start
                    status = "OK" if result['success'] else "FAIL"
                    print(f"  [{status}] Time: {elapsed:.1f}s")

            # Clean browser close
            try:
                context.close()
            except:
                pass
            try:
                browser.close()
            except:
                pass
            browser = None

    except Exception as e:
        print(f"\nFATAL ERROR in capture loop: {e}")
        import traceback
        traceback.print_exc()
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
        default=120,
        help='Max time per scenario in seconds (default: 120)'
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
            if not wait_for_server(f"{base_url}/health", timeout=90):
                # Try root URL as fallback
                print("  Health endpoint not responding, trying root URL...")
                if not wait_for_server(base_url, timeout=30):
                    print("Error: Flask server did not start within timeout")
                    return 1

            print("Flask server is ready!")
            time.sleep(3)  # Extra buffer for full initialization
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

        # Separate required and optional results
        required_results = [r for r in results if r.get('required', True)]
        optional_results = [r for r in results if not r.get('required', True)]

        required_success = sum(1 for r in required_results if r['success'])
        required_fail = len(required_results) - required_success
        optional_success = sum(1 for r in optional_results if r['success'])
        optional_fail = len(optional_results) - optional_success

        print(f"\nRequired scenarios: {required_success}/{len(required_results)} passed")
        if optional_results:
            print(f"Optional scenarios: {optional_success}/{len(optional_results)} passed")

        print(f"\nOutput directory: {args.output_dir}")

        print("\n--- Required Scenarios ---")
        for r in required_results:
            status = "OK" if r['success'] else "FAIL"
            if r['file']:
                print(f"  [{status}] {Path(r['file']).name}")
                if r['error']:
                    print(f"        Note: {r['error']}")
            else:
                print(f"  [{status}] {r['name']} - no file generated")
                if r['error']:
                    print(f"        Error: {r['error']}")

        if optional_results:
            print("\n--- Optional Scenarios ---")
            for r in optional_results:
                status = "OK" if r['success'] else "SKIP"
                if r['file']:
                    print(f"  [{status}] {Path(r['file']).name}")
                    if r['error']:
                        print(f"        Note: {r['error']}")
                else:
                    print(f"  [{status}] {r['name']} - no file generated")
                    if r['error']:
                        print(f"        Note: {r['error']}")

        # Exit code based on required scenarios only
        if required_fail > 0:
            print(f"\n⚠️  {required_fail} required scenario(s) failed")
            return 1
        else:
            print(f"\n✓ All required scenarios captured successfully")
            return 0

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
