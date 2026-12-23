.DEFAULT_GOAL := help
.PHONY: help site site-serve

help:  ## Show the available commands
	@awk -F ':.*  ## ' '/^[a-z-]+:.*  ## / {printf "%-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

site:  ## Create the fragments, build the site and check its links
	uv run scripts/build_docs.py
	uv run zensical build --clean --strict
	uv run scripts/check_site.py

site-serve:  ## Preview the site locally
	uv run scripts/build_docs.py
	uv run zensical serve
