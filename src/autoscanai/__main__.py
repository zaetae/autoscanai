"""
Allow running autoscanai as a module.

Usage:
    python -m autoscanai.smoketest --help
"""

from .smoketest import main

if __name__ == "__main__":
    main()
