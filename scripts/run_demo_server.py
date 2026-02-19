#!/usr/bin/env python3
"""
Run the AutoScanAI Flask demo server locally.

Usage:
    python scripts/run_demo_server.py [--port PORT] [--host HOST] [--no-demo-mode]

Examples:
    python scripts/run_demo_server.py
    python scripts/run_demo_server.py --port 8080
    python scripts/run_demo_server.py --no-demo-mode
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description="Run AutoScanAI Flask demo server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Demo URLs (after starting):
  Main Page:     http://localhost:{port}/
  Health Check:  http://localhost:{port}/health
  Debug Viewer:  http://localhost:{port}/debug/viewer?case=Te-no_0010
  Demo Cases:    http://localhost:{port}/debug/demo_cases
  Single Case:   http://localhost:{port}/debug/demo_case/Te-no_0010

Force Scenarios (append to /debug/demo_case URLs):
  ?force_low_conf=1      - Simulate low confidence prediction
  ?force_medium_conf=1   - Simulate medium confidence prediction
  ?force_high_entropy=1  - Simulate high entropy (uncertain)
  ?force_no_cam=1        - Simulate missing GradCAM
  ?force_unreliable=1    - Force UNRELIABLE badge
  ?force_review=1        - Force REVIEW NEEDED badge
        """.replace("{port}", "5001")
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=5001,
        help="Port to run server on (default: 5001)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1 for local only; use 0.0.0.0 for network)"
    )
    parser.add_argument(
        "--no-demo-mode",
        action="store_true",
        help="Disable demo mode (force_* query params won't work)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode with auto-reload"
    )

    args = parser.parse_args()

    # Set environment variables before importing the app
    os.environ['FLASK_HOST'] = args.host
    os.environ['FLASK_PORT'] = str(args.port)

    if args.no_demo_mode:
        os.environ['AUTOSCANAI_DEMO_MODE'] = '0'
    else:
        os.environ['AUTOSCANAI_DEMO_MODE'] = '1'

    print("=" * 70)
    print("AutoScanAI Demo Server")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Host: {args.host}")
    print(f"  Port: {args.port}")
    print(f"  Demo Mode: {'ENABLED' if not args.no_demo_mode else 'DISABLED'}")
    print(f"  Debug: {'ENABLED' if args.debug else 'DISABLED'}")
    print()
    print("URLs to open in browser:")
    print(f"  Main Page:      http://localhost:{args.port}/")
    print(f"  Health Check:   http://localhost:{args.port}/health")
    print(f"  Debug Viewer:   http://localhost:{args.port}/debug/viewer?case=Te-no_0010")
    print(f"  Demo Cases:     http://localhost:{args.port}/debug/demo_cases")
    print(f"  Single Case:    http://localhost:{args.port}/debug/demo_case/Te-no_0010")
    print()
    print("Force Scenarios (append to /debug/demo_case/* URLs):")
    print("  ?force_low_conf=1      - Low confidence")
    print("  ?force_unreliable=1    - UNRELIABLE badge")
    print("  ?force_review=1        - REVIEW NEEDED badge")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 70)
    print()

    # Import and run the app
    try:
        from app_flask import app

        app.run(
            host=args.host,
            port=args.port,
            debug=args.debug,
            use_reloader=args.debug
        )
    except ImportError as e:
        print(f"Error: Could not import Flask app: {e}")
        print("\nMake sure you're running from the project root directory:")
        print("  cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
        print("  python scripts/run_demo_server.py")
        sys.exit(1)
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
