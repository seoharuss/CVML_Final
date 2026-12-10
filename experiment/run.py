#!/usr/bin/env python3
"""Portable entry point; paths never depend on the caller's working directory."""
from cvml.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
