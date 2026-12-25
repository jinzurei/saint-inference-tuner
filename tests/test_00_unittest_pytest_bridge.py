"""Install the standard-library pytest compatibility collector before other modules load.

unittest discovery imports test modules in sorted order and collects each module
immediately. Importing pytest here patches TestLoader so later pytest-style
modules are collected even when they do not import pytest themselves.
"""
import pytest  # noqa: F401
