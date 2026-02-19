#!/usr/bin/env python3
"""
UI Demo Pack Generator
======================

Creates a curated set of UI screenshots demonstrating different prediction
scenarios for stakeholder presentations.

Output:
    demo_artifacts/ui_pack/
        ui_ok_high_conf.png          - Normal high-confidence prediction
        ui_ok_high_conf.json         - Metadata for the screenshot
        ui_low_conf_warning.png      - Low confidence warning state
        ui_low_conf_warning.json
        ui_medium_conf.png           - Medium confidence (review needed)
        ui_medium_conf.json
        ui_unreliable_badge.png      - Unreliable (red) badge
        ui_unreliable_badge.json
        ui_entropy_warning.png       - High entropy uncertainty warning
        ui_entropy_warning.json
        ui_no_cam.png                - No GradCAM available
        ui_no_cam.json
        index.html                   - Gallery viewer for all screenshots

Usage:
    python scripts/make_ui_demo_pack.py
    python scripts/make_ui_demo_pack.py --output-dir demo_artifacts/ui_pack
    python scripts/make_ui_demo_pack.py --headless 0  # Show browser

Prerequisites:
    pip install playwright
    playwright install chromium
"""

import argparse
import subprocess
import sys
import time
import signal
import os
import json
import atexit
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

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
            _flask_process.kill()
            _flask_process.wait(timeout=2)
        except Exception as e:
            print(f"[Cleanup] Error: {e}")
        finally:
            _flask_process = None


atexit.register(cleanup_flask)


def signal_handler(signum, frame):
    print(f"\n[Signal] Received signal {signum}, cleaning up...")
    cleanup_flask()
    sys.exit(1)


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
    env['AUTOSCANAI_DEMO_MODE'] = '1'

    demo_script = ROOT / 'scripts' / 'run_demo_server.py'
    if demo_script.exists():
        cmd = [sys.executable, str(demo_script), '--port', str(port), '--host', '127.0.0.1']
    else:
        app_path = ROOT / 'app_flask.py'
        cmd = [sys.executable, str(app_path)]

    print(f"Starting Flask server on port {port}...")

    process = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    _flask_process = process
    return process


# Define the demo scenarios
DEMO_SCENARIOS = [
    {
        'name': 'ui_ok_high_conf',
        'title': 'High Confidence Prediction',
        'description': 'Normal case showing a high-confidence tumor classification with clear GradCAM visualization.',
        'params': '',
        'simulated_values': {
            'confidence': 0.95,
            'entropy': 0.15,
            'reliability': 'reliable',
            'reliability_color': '#28a745',
            'needs_review': False,
        },
    },
    {
        'name': 'ui_low_conf_warning',
        'title': 'Low Confidence Warning',
        'description': 'Demonstrates the low confidence warning state when the model is uncertain about its prediction.',
        'params': '&force_low_conf=1',
        'simulated_values': {
            'confidence': 0.35,
            'entropy': None,  # Not overridden
            'reliability': 'unreliable',
            'reliability_color': '#dc3545',
            'needs_review': True,
        },
    },
    {
        'name': 'ui_medium_conf',
        'title': 'Medium Confidence (Review Needed)',
        'description': 'Shows the "review needed" state for medium-confidence predictions that require specialist verification.',
        'params': '&force_medium_conf=1',
        'simulated_values': {
            'confidence': 0.72,
            'entropy': None,
            'reliability': 'review',
            'reliability_color': '#ffc107',
            'needs_review': True,
        },
    },
    {
        'name': 'ui_unreliable_badge',
        'title': 'Unreliable Prediction Badge',
        'description': 'Displays the red "UNRELIABLE" badge indicating the prediction should not be trusted.',
        'params': '&force_unreliable=1',
        'simulated_values': {
            'confidence': None,  # Original preserved
            'entropy': None,
            'reliability': 'unreliable',
            'reliability_color': '#dc3545',
            'needs_review': True,
            'guidance': 'This prediction should not be trusted. Seek specialist review.',
        },
    },
    {
        'name': 'ui_entropy_warning',
        'title': 'High Entropy (Uncertain)',
        'description': 'Shows high entropy warning when the model probability distribution is spread across multiple classes.',
        'params': '&force_high_entropy=1',
        'simulated_values': {
            'confidence': None,
            'entropy': 1.5,
            'reliability': 'review',
            'reliability_color': '#ffc107',
            'needs_review': True,
        },
    },
    {
        'name': 'ui_no_cam',
        'title': 'No GradCAM Available',
        'description': 'Demonstrates the UI state when GradCAM visualization cannot be generated.',
        'params': '&force_no_cam=1',
        'simulated_values': {
            'confidence': None,
            'entropy': None,
            'gradcam_available': False,
            'reliability': None,
        },
    },
]


def wait_for_viewer_loaded(page, timeout_ms: int = 45000) -> tuple:
    """Wait for the viewer to finish loading."""
    success_selectors = [
        '.prediction-badge',
        '.reliability-badge',
        '[data-testid="prediction-result"]',
        '#results:not(:empty)',
        '.result-card',
        '#results img',
        '#results .card',
    ]

    error_selectors = [
        '#error:visible',
        '.error-message:visible',
        '.alert-danger:visible',
    ]

    start_time = time.time()

    while (time.time() - start_time) * 1000 < timeout_ms:
        # Check for error state
        for selector in error_selectors:
            try:
                if page.locator(selector).first.is_visible(timeout=100):
                    error_text = page.locator(selector).first.text_content() or "Unknown"
                    return True, f"error: {error_text[:50]}"
            except:
                pass

        # Check for success
        for selector in success_selectors:
            try:
                if page.locator(selector).first.is_visible(timeout=100):
                    return True, f"found: {selector}"
            except:
                pass

        # Check if loading spinner gone and results have content
        try:
            loading = page.locator('#loading, .loading-spinner, .spinner').first
            if not loading.is_visible(timeout=100):
                time.sleep(0.3)
                if page.locator('#results').first.is_visible(timeout=300):
                    inner = page.locator('#results').inner_html()
                    if len(inner) > 50:
                        return True, "results_has_content"
        except:
            pass

        time.sleep(0.2)

    return False, f"timeout after {timeout_ms}ms"


def generate_gallery_html(scenarios: List[Dict], output_dir: Path) -> Path:
    """Generate an HTML gallery for viewing all screenshots."""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AutoScanAI UI Demo Pack</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            padding: 40px 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 {
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            text-align: center;
            color: #888;
            margin-bottom: 40px;
        }
        .gallery {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 30px;
        }
        .card {
            background: #16213e;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            transition: transform 0.3s ease;
        }
        .card:hover { transform: translateY(-5px); }
        .card img {
            width: 100%;
            height: auto;
            display: block;
            cursor: pointer;
        }
        .card-body { padding: 20px; }
        .card-title {
            font-size: 1.2em;
            margin-bottom: 8px;
            color: #fff;
        }
        .card-desc {
            color: #aaa;
            font-size: 0.9em;
            line-height: 1.5;
            margin-bottom: 15px;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 0.75em;
            font-weight: 600;
            margin-right: 8px;
        }
        .badge-reliable { background: #28a745; color: #fff; }
        .badge-review { background: #ffc107; color: #000; }
        .badge-unreliable { background: #dc3545; color: #fff; }
        .badge-neutral { background: #6c757d; color: #fff; }
        .meta {
            font-size: 0.8em;
            color: #666;
            margin-top: 10px;
        }
        .lightbox {
            display: none;
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(0,0,0,0.95);
            z-index: 1000;
            justify-content: center;
            align-items: center;
            cursor: zoom-out;
        }
        .lightbox.active { display: flex; }
        .lightbox img {
            max-width: 95%;
            max-height: 95%;
            object-fit: contain;
        }
        footer {
            text-align: center;
            margin-top: 50px;
            color: #555;
            font-size: 0.85em;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>AutoScanAI UI Demo Pack</h1>
        <p class="subtitle">UI states for different prediction scenarios</p>
        <div class="gallery">
"""

    for scenario in scenarios:
        name = scenario['name']
        title = scenario['title']
        desc = scenario['description']
        sim = scenario['simulated_values']

        # Determine badge
        reliability = sim.get('reliability', 'neutral')
        badge_class = {
            'reliable': 'badge-reliable',
            'review': 'badge-review',
            'unreliable': 'badge-unreliable',
        }.get(reliability, 'badge-neutral')
        badge_text = reliability.upper() if reliability else 'N/A'

        # Build meta info
        meta_parts = []
        if sim.get('confidence') is not None:
            meta_parts.append(f"Confidence: {sim['confidence']:.0%}")
        if sim.get('entropy') is not None:
            meta_parts.append(f"Entropy: {sim['entropy']:.2f}")
        meta_str = ' | '.join(meta_parts) if meta_parts else 'Original values preserved'

        html_content += f"""
            <div class="card">
                <img src="{name}.png" alt="{title}" onclick="openLightbox(this.src)">
                <div class="card-body">
                    <h3 class="card-title">{title}</h3>
                    <p class="card-desc">{desc}</p>
                    <span class="badge {badge_class}">{badge_text}</span>
                    <div class="meta">{meta_str}</div>
                </div>
            </div>
"""

    html_content += """
        </div>
    </div>
    <footer>
        Generated by AutoScanAI Demo Pack Generator<br>
        <span id="gen-date"></span>
    </footer>
    <div class="lightbox" id="lightbox" onclick="closeLightbox()">
        <img src="" id="lightbox-img">
    </div>
    <script>
        document.getElementById('gen-date').textContent = 'Generated: """ + datetime.now().strftime('%Y-%m-%d %H:%M') + """';
        function openLightbox(src) {
            document.getElementById('lightbox-img').src = src;
            document.getElementById('lightbox').classList.add('active');
        }
        function closeLightbox() {
            document.getElementById('lightbox').classList.remove('active');
        }
        document.addEventListener('keydown', e => { if (e.key === 'Escape') closeLightbox(); });
    </script>
</body>
</html>
"""

    gallery_path = output_dir / 'index.html'
    with open(gallery_path, 'w') as f:
        f.write(html_content)

    return gallery_path


def capture_demo_pack(
    output_dir: Path,
    base_url: str = "http://localhost:5001",
    case_id: str = "Te-no_0010",
    headless: bool = True,
    max_time_per_scenario: int = 90,
) -> List[Dict[str, Any]]:
    """Capture all demo screenshots."""
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    browser = None

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                viewport={'width': 1400, 'height': 900},
                device_scale_factor=2,
            )
            page = context.new_page()

            for scenario in DEMO_SCENARIOS:
                scenario_start = time.time()
                name = scenario['name']
                result = {
                    'name': name,
                    'success': False,
                    'screenshot': None,
                    'metadata_file': None,
                    'error': None,
                }

                print(f"\n{'='*60}")
                print(f"Capturing: {scenario['title']}")
                print(f"File: {name}.png")
                print(f"{'='*60}")

                try:
                    # Build URL
                    viewer_url = f"{base_url}/debug/viewer?case={case_id}{scenario['params']}"
                    print(f"  URL: {viewer_url}")

                    # Navigate
                    nav_timeout = min(60000, max_time_per_scenario * 1000 // 2)
                    response = page.goto(viewer_url, timeout=nav_timeout)

                    if response and response.status >= 400:
                        print(f"  ERROR: HTTP {response.status}")
                        result['error'] = f"HTTP {response.status}"
                        results.append(result)
                        continue

                    # Wait for network idle
                    try:
                        page.wait_for_load_state('networkidle', timeout=15000)
                    except PlaywrightTimeout:
                        print("  Warning: Network idle timeout")

                    # Wait for viewer to load
                    remaining = max_time_per_scenario - (time.time() - scenario_start)
                    wait_timeout = max(10000, int(remaining * 1000 * 0.7))

                    loaded, reason = wait_for_viewer_loaded(page, timeout_ms=wait_timeout)
                    print(f"  Load status: {reason}")

                    if not loaded:
                        print(f"  WARNING: Viewer did not fully load")

                    # Extra time for animations
                    page.wait_for_timeout(1500)

                    # Capture screenshot
                    screenshot_path = output_dir / f"{name}.png"
                    page.screenshot(path=str(screenshot_path), full_page=True)
                    print(f"  Screenshot: {screenshot_path.name}")
                    result['screenshot'] = str(screenshot_path)

                    # Save metadata JSON
                    metadata = {
                        'name': name,
                        'title': scenario['title'],
                        'description': scenario['description'],
                        'case_id': case_id,
                        'url_params': scenario['params'],
                        'simulated_values': scenario['simulated_values'],
                        'captured_at': datetime.now().isoformat(),
                        'demo_mode': True,
                        'note': 'Values shown are simulated for demonstration purposes.',
                    }
                    metadata_path = output_dir / f"{name}.json"
                    with open(metadata_path, 'w') as f:
                        json.dump(metadata, f, indent=2)
                    print(f"  Metadata: {metadata_path.name}")
                    result['metadata_file'] = str(metadata_path)

                    result['success'] = True

                except PlaywrightTimeout as e:
                    elapsed = time.time() - scenario_start
                    print(f"  TIMEOUT after {elapsed:.1f}s")
                    result['error'] = f"Timeout: {str(e)[:50]}"

                    # Try to capture anyway
                    try:
                        error_path = output_dir / f"{name}_timeout.png"
                        page.screenshot(path=str(error_path), full_page=True)
                        result['screenshot'] = str(error_path)
                    except:
                        pass

                except Exception as e:
                    print(f"  ERROR: {e}")
                    result['error'] = str(e)[:100]

                finally:
                    results.append(result)
                    elapsed = time.time() - scenario_start
                    print(f"  Time: {elapsed:.1f}s")

            browser.close()
            browser = None

    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        if browser:
            try:
                browser.close()
            except:
                pass
        raise

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Generate UI Demo Pack for stakeholder presentations',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/make_ui_demo_pack.py
    python scripts/make_ui_demo_pack.py --output-dir demo_artifacts/ui_pack
    python scripts/make_ui_demo_pack.py --headless 0  # Show browser window
        """
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'demo_artifacts' / 'ui_pack',
        help='Output directory (default: demo_artifacts/ui_pack)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=5001,
        help='Flask server port (default: 5001)'
    )
    parser.add_argument(
        '--case',
        type=str,
        default='Te-no_0010',
        help='Case ID to use for screenshots (default: Te-no_0010)'
    )
    parser.add_argument(
        '--headless',
        type=str,
        default='1',
        help='Headless mode: 1=headless (default), 0=visible browser'
    )
    parser.add_argument(
        '--no-server',
        action='store_true',
        help='Skip starting Flask server (assume already running)'
    )
    parser.add_argument(
        '--max-time',
        type=int,
        default=90,
        help='Max time per scenario in seconds (default: 90)'
    )

    args = parser.parse_args()

    headless = args.headless.lower() in ('1', 'true', 'yes')
    base_url = f"http://localhost:{args.port}"

    print("=" * 60)
    print("AutoScanAI UI Demo Pack Generator")
    print("=" * 60)
    print(f"Output: {args.output_dir}")
    print(f"Case: {args.case}")
    print(f"Headless: {headless}")
    print(f"Scenarios: {len(DEMO_SCENARIOS)}")

    try:
        # Check playwright
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("\nError: Playwright not installed. Install with:")
            print("  pip install playwright")
            print("  playwright install chromium")
            return 1

        # Start server
        if not args.no_server:
            start_flask_server(args.port)

            print(f"\nWaiting for Flask server at {base_url}...")
            if not wait_for_server(f"{base_url}/health", timeout=60):
                if not wait_for_server(base_url, timeout=10):
                    print("Error: Flask server did not start")
                    return 1

            print("Flask server is ready!")
            time.sleep(2)
        else:
            print(f"\nUsing existing server at {base_url}")

        # Capture screenshots
        results = capture_demo_pack(
            output_dir=args.output_dir,
            base_url=base_url,
            case_id=args.case,
            headless=headless,
            max_time_per_scenario=args.max_time,
        )

        # Generate gallery
        print("\n" + "=" * 60)
        print("Generating HTML gallery...")
        gallery_path = generate_gallery_html(DEMO_SCENARIOS, args.output_dir)
        print(f"Gallery: {gallery_path}")

        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)

        success = sum(1 for r in results if r['success'])
        failed = len(results) - success

        print(f"\nTotal: {len(results)} scenarios")
        print(f"Success: {success}")
        print(f"Failed: {failed}")

        print(f"\nOutput directory: {args.output_dir}")
        print("\nGenerated files:")

        for r in results:
            status = "OK" if r['success'] else "FAIL"
            print(f"  [{status}] {r['name']}.png")
            if r['success']:
                print(f"         {r['name']}.json")
            elif r['error']:
                print(f"         Error: {r['error']}")

        print(f"\n  [OK] index.html (gallery viewer)")

        print("\n" + "=" * 60)
        print("To view the demo pack:")
        print(f"  open {args.output_dir}/index.html")
        print("=" * 60)

        return 0 if failed == 0 else 1

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 1

    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        cleanup_flask()


if __name__ == '__main__':
    sys.exit(main())
