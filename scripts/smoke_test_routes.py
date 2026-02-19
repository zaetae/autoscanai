#!/usr/bin/env python3
"""
Smoke test script for AutoScanAI Flask routes.

Tests key endpoints to verify the server is running correctly.

Usage:
    python scripts/smoke_test_routes.py [--base-url URL] [--case CASE_ID]

Examples:
    python scripts/smoke_test_routes.py
    python scripts/smoke_test_routes.py --base-url http://localhost:8080
    python scripts/smoke_test_routes.py --case Tr-gl_0001
"""

import argparse
import sys
import json
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from dataclasses import dataclass
from typing import Optional


@dataclass
class TestResult:
    """Result of a single route test."""
    route: str
    status_code: Optional[int]
    success: bool
    error: Optional[str] = None
    content_type: Optional[str] = None
    response_size: Optional[int] = None


def test_route(base_url: str, path: str, expected_codes: tuple = (200,), timeout: int = 30) -> TestResult:
    """
    Test a single route.

    Args:
        base_url: Base URL of the server (e.g., http://localhost:5001)
        path: Route path to test (e.g., /health)
        expected_codes: Tuple of acceptable status codes
        timeout: Request timeout in seconds

    Returns:
        TestResult with status and details
    """
    url = f"{base_url.rstrip('/')}{path}"

    try:
        req = Request(url, headers={'User-Agent': 'AutoScanAI-SmokeTest/1.0'})
        with urlopen(req, timeout=timeout) as response:
            status_code = response.getcode()
            content_type = response.headers.get('Content-Type', 'unknown')
            content = response.read()
            response_size = len(content)

            success = status_code in expected_codes
            return TestResult(
                route=path,
                status_code=status_code,
                success=success,
                content_type=content_type,
                response_size=response_size,
                error=None if success else f"Unexpected status code: {status_code}"
            )

    except HTTPError as e:
        return TestResult(
            route=path,
            status_code=e.code,
            success=e.code in expected_codes,
            error=f"HTTP {e.code}: {e.reason}",
            content_type=e.headers.get('Content-Type', 'unknown')
        )
    except URLError as e:
        return TestResult(
            route=path,
            status_code=None,
            success=False,
            error=f"Connection failed: {e.reason}"
        )
    except TimeoutError:
        return TestResult(
            route=path,
            status_code=None,
            success=False,
            error=f"Request timed out after {timeout}s"
        )
    except Exception as e:
        return TestResult(
            route=path,
            status_code=None,
            success=False,
            error=f"Error: {str(e)}"
        )


def print_result(result: TestResult, verbose: bool = False):
    """Print a test result with colored output."""
    status_str = f"{result.status_code}" if result.status_code else "---"

    if result.success:
        icon = "\u2713"  # checkmark
        status = "PASS"
    else:
        icon = "\u2717"  # x mark
        status = "FAIL"

    # Basic output
    print(f"  {icon} [{status_str:>3}] {result.route:<50} {status}")

    # Error details
    if result.error and not result.success:
        print(f"         Error: {result.error}")

    # Verbose details
    if verbose and result.success:
        if result.content_type:
            print(f"         Content-Type: {result.content_type}")
        if result.response_size:
            print(f"         Response size: {result.response_size} bytes")


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test AutoScanAI Flask routes",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-url", "-u",
        type=str,
        default="http://localhost:5001",
        help="Base URL of the server (default: http://localhost:5001)"
    )
    parser.add_argument(
        "--case", "-c",
        type=str,
        default="Te-no_0010",
        help="Demo case ID to test (default: Te-no_0010)"
    )
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=30,
        help="Request timeout in seconds (default: 30)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show verbose output including response details"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Only test basic routes (skip demo case routes which can be slow)"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("AutoScanAI Route Smoke Tests")
    print("=" * 70)
    print(f"\nBase URL: {args.base_url}")
    print(f"Test Case: {args.case}")
    print(f"Timeout: {args.timeout}s")
    print()

    # Define routes to test
    basic_routes = [
        ("/", "Main page"),
        ("/health", "Health check"),
        ("/api/config", "API config"),
        ("/debug/demo_cases", "Demo cases list"),
    ]

    viewer_routes = [
        (f"/debug/viewer?case={args.case}", "Debug viewer"),
    ]

    demo_case_routes = [
        (f"/debug/demo_case/{args.case}", "Demo case (normal)"),
        (f"/debug/demo_case/{args.case}?force_low_conf=1", "Demo case (low conf)"),
        (f"/debug/demo_case/{args.case}?force_unreliable=1", "Demo case (unreliable)"),
    ]

    # Collect all results
    results = []

    # Test basic routes
    print("Basic Routes:")
    print("-" * 70)
    for path, description in basic_routes:
        result = test_route(args.base_url, path, timeout=args.timeout)
        print_result(result, args.verbose)
        results.append(result)

    print()

    # Test viewer routes
    print("Viewer Routes:")
    print("-" * 70)
    for path, description in viewer_routes:
        result = test_route(args.base_url, path, timeout=args.timeout)
        print_result(result, args.verbose)
        results.append(result)

    if not args.quick:
        print()

        # Test demo case routes (these can be slower as they run inference)
        print("Demo Case Routes (may be slow - running inference):")
        print("-" * 70)
        for path, description in demo_case_routes:
            result = test_route(args.base_url, path, timeout=60)  # Longer timeout for inference
            print_result(result, args.verbose)
            results.append(result)

    # Summary
    print()
    print("=" * 70)
    passed = sum(1 for r in results if r.success)
    failed = sum(1 for r in results if not r.success)
    total = len(results)

    print(f"Summary: {passed}/{total} passed, {failed}/{total} failed")

    if failed > 0:
        print("\nFailed routes:")
        for r in results:
            if not r.success:
                print(f"  - {r.route}: {r.error}")
        print()
        print("Troubleshooting:")
        print("  1. Make sure the server is running:")
        print("     python scripts/run_demo_server.py")
        print("  2. Check the server logs for errors")
        print("  3. Verify the case exists in test_data/")
        sys.exit(1)
    else:
        print("\nAll routes passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
