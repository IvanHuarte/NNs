"""Drive the launcher in memory with the Pilot of Textual."""

import asyncio

from launcher import launch
from launcher.app import LauncherApp
from launcher.fields import FieldRow


def drive(repo, catalog, scenario, size=(140, 50)):
    """Run scenario(app, pilot) on a fresh launcher."""

    async def session():
        app = LauncherApp(repo, catalog, launch.find_python(repo))
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(session())


def row(parent, label):
    """The row of parent with this label."""
    rows = [r for r in parent.query(FieldRow) if label in (r.entry.label, r.entry.key)]
    assert len(rows) == 1, f"{label}: {len(rows)} rows"
    return rows[0]


async def settle(pilot):
    for _ in range(3):
        await pilot.pause()
