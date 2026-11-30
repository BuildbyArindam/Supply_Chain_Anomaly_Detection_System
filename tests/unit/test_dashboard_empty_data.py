"""Day 28: every page callback survives an empty system and a data source that is down.

The pages used to be covered only by the browser smoke test. These tests call each callback of
the vehicles, inventory and alerts pages directly, as Dash would, with ``None`` / empty inputs and
with every data section failing, and assert that nothing raises and that the placeholders appear.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import dash
import pytest
from dash._callback_context import context_value
from dash._utils import AttributeDict
from dash.exceptions import PreventUpdate

from src.dashboard.app import create_dash_app
from tests.unit.test_dashboard_app import walk
from tests.unit.test_dashboard_data_service import FakeSource

ALL_SECTIONS = {"alerts", "health", "entities", "pipeline", "feedback", "models", "retraining"}


@contextmanager
def triggered_by(prop_id: str) -> Iterator[None]:
    """Run a callback as if the input ``prop_id`` (``"component.property"``) fired it."""
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id}]))
    try:
        yield
    finally:
        context_value.reset(token)


@pytest.fixture(params=["empty", "source_down"])
def rig(request: pytest.FixtureRequest) -> Any:
    """The app on an empty system, and on one whose every data section is failing."""
    source = FakeSource()
    if request.param == "source_down":
        source.fail = set(ALL_SECTIONS)
    app = create_dash_app(source, public_api_url="", start_poller=False)
    app.scad_service.refresh()
    return app


def page(name: str) -> Any:
    """The page module as Dash loaded it (importing it directly would register the page twice)."""
    return sys.modules[dash.page_registry[f"pages.{name}"]["module"]]


def call(app: Any, func: Callable[..., Any], *args: Any, trigger: str = "live-interval.x") -> Any:
    """Invoke a callback inside a request and callback context; ``PreventUpdate`` is fine."""
    with app.server.test_request_context(), triggered_by(trigger):
        try:
            return func(*args)
        except PreventUpdate:
            return None


def text_of(component: Any) -> str:
    """All visible strings in a component tree."""
    parts: list[str] = []
    for node in walk(component):
        children = getattr(node, "children", None)
        if isinstance(children, str):
            parts.append(children)
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Vehicles
# --------------------------------------------------------------------------- #
def test_vehicles_focus_and_refresh_with_no_data(rig):
    vehicles = page("vehicles")

    options, value = call(rig, vehicles.update_focus, None, None, None, None)
    assert options == [{"label": "Whole fleet", "value": "all"}]  # the only choice without data
    assert value is dash.no_update or value in (None, "all")

    # A click on an empty map has no points; the callback must not index into them.
    call(rig, vehicles.update_focus, 1, {"points": []}, None, None, trigger="veh-map.clickData")
    call(rig, vehicles.update_focus, 1, {}, "ghost", None, trigger="veh-map.clickData")

    figure, signature, info, fleet = call(rig, vehicles.refresh_page, None, None, None)
    assert figure is not dash.no_update and signature
    assert "No vehicles" in text_of(fleet) + text_of(info) + str(figure.layout.annotations)


# --------------------------------------------------------------------------- #
# Inventory
# --------------------------------------------------------------------------- #
def test_inventory_selectors_gauges_and_waterfall_with_no_data(rig):
    inventory = page("inventory")

    result = call(rig, inventory.update_selectors, None, None, None, None, None, None, None)
    assert len(result) == 6

    gauges, gauge_sig, table = call(rig, inventory.refresh_gauges, None, None)
    assert gauges is not dash.no_update and gauge_sig
    assert table is not None

    waterfall, wf_sig = call(rig, inventory.refresh_waterfall, None, None, None)
    assert waterfall is not dash.no_update and wf_sig
    call(rig, inventory.refresh_waterfall, 3, "SKU-NOT-THERE", None)


# --------------------------------------------------------------------------- #
# Alerts
# --------------------------------------------------------------------------- #
def test_alert_grid_filters_and_selection_with_no_data(rig):
    alerts = page("alerts")
    blank = (None, None, None, None, None)

    rows, summary, signature = call(
        rig, alerts.update_grid, *blank, 1, None, None, trigger="alerts-severity.value"
    )
    assert rows == [] and summary and signature is not None

    # Timer refresh with nothing changed, and with rows selected (the table must pause).
    call(rig, alerts.update_grid, *blank, 1, None, signature)
    paused = call(rig, alerts.update_grid, *blank, 1, [{"event_id": "x"}], None)
    assert all(item is dash.no_update for item in paused)

    assert call(rig, alerts.show_selection, None)[0] is True  # bulk button disabled
    assert call(rig, alerts.show_selection, [])[0] is True


def test_alert_bulk_verdicts_and_modal_with_no_data(rig):
    alerts = page("alerts")

    notice, deselect = call(rig, alerts.bulk_false_positive, None, None, None)
    assert notice is not None and deselect is True
    call(rig, alerts.bulk_false_positive, 1, [{"event_id": "e1", "status": "Open"}], "   ")

    assert call(rig, alerts.toggle_modal, None, None, None, None, None)[0] is False
    call(rig, alerts.toggle_modal, None, 1, None, None, "e1", trigger="alert-modal-close.n_clicks")
    call(rig, alerts.toggle_modal, {}, None, None, None, None, trigger="alerts-grid.cellClicked")
    opened = call(
        rig,
        alerts.toggle_modal,
        {"rowId": "missing", "colId": "severity"},
        None,
        None,
        None,
        None,
        trigger="alerts-grid.cellClicked",
    )
    assert opened[0] is True and opened[3] == "missing"  # "alert not found", not a crash

    assert call(rig, alerts.modal_feedback, None, None, None, None) is dash.no_update
    call(rig, alerts.modal_feedback, 1, None, "missing", None, trigger="alert-modal-fp.n_clicks")
    call(rig, alerts.modal_feedback, None, 1, "missing", "", trigger="alert-modal-tp.n_clicks")


def test_alert_export_with_no_alerts_gives_a_header_only_csv(rig):
    alerts = page("alerts")
    download = call(rig, alerts.export_csv, 1, None, None, None, None, None)
    content = download["content"]
    assert content.count("\n") <= 2 and "event_id" in content
