"""Honor the CLI device filter even for multi-backend pytest parameters."""

import os


def pytest_collection_modifyitems(config, items):
    requested = os.getenv("EMBER_DEVICE")
    if requested:
        drop = [
            item
            for item in items
            if hasattr(item, "callspec") and str(item.callspec.params.get("device", requested)) != requested
        ]
        config.hook.pytest_deselected(items=drop)
        items[:] = [item for item in items if item not in drop]
