"""Single place for the product name (locked 2026-12-08).
PRODUCT_NAME is the short name, PRODUCT_TITLE the full title, SLUG the package/command name.
pyproject.toml repeats the slug in `name` and `[project.scripts]` (packaging metadata cannot
read this file), and README.md / NOTICE spell the title out; change those together."""
PRODUCT_NAME = "Saint"
PRODUCT_TITLE = "Saint: automatic regime-aware tuning layer for local inference"
SLUG = "saint-inference-tuner"   # package / repo slug
CLI_COMMAND = "saint-tuner"          # command stays short; saint-observer is an alias
