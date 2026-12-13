from datetime import datetime

import pytest
from conftest import FakeAdb, ui_xml

from codi_demo.data import KST
from codi_demo.phone import AdbPhoneDriver, NotAnEmulatorError, SendActionRefused, UiNode, UnsafeRecipientError
from codi_demo.phone.adb import (
    calendar_insert_command,
    is_emulator,
    parse_adb_devices,
    parse_bounds,
    parse_ui_dump,
    sms_compose_command,
    to_epoch_ms,
    visible_texts,
)

BEGIN = datetime(2026, 12, 20, 14, 0, tzinfo=KST)
END = datetime(2026, 12, 20, 15, 30, tzinfo=KST)
DEMO = "codi.demo.calendar@example.com"
ENV_EMU = {"CODI_DEMO_CALENDAR_ACCOUNT": DEMO}


def driver(adb, **kw):
    kw.setdefault("environ", dict(ENV_EMU))
    return AdbPhoneDriver(runner=adb, sleep=lambda s: None, ui_wait_attempts=3, **kw)


# --- parsing -------------------------------------------------------------------------

def test_parse_ui_dump_reads_nodes_and_ignores_leading_noise():
    # given a dump with a status line before the XML
    xml = "UI hierchary dumped to: /dev/tty\n" + ui_xml(
        {"text": "저장", "resource-id": "a:id/save", "clickable": "true", "bounds": "[10,20][110,80]"},
        {"text": "", "content-desc": "뒤로", "bounds": "[0,0][5,5]"},
    )
    # when
    nodes = parse_ui_dump(xml)
    # then
    assert nodes[0].text == "저장" and nodes[0].clickable and nodes[0].center == (60, 50)
    assert visible_texts(nodes) == ["저장", "뒤로"]


def test_parse_ui_dump_returns_empty_for_garbage():
    # given / when / then
    assert parse_ui_dump("ERROR: null root node") == []


def test_parse_bounds_handles_bad_input():
    # given / when / then
    assert parse_bounds("[1,2][3,4]") == (1, 2, 3, 4)
    assert parse_bounds("nope") == (0, 0, 0, 0)


def test_parse_adb_devices_lists_only_ready_devices():
    # given
    out = "List of devices attached\nemulator-5554\tdevice\nR5CX\tunauthorized\n\n"
    # when / then
    assert parse_adb_devices(out) == ["emulator-5554"]


@pytest.mark.parametrize("serial,kq,bq,expected", [
    ("emulator-5554", "", "", True), ("R5CX123", "1", "", True), ("R5CX123", "", "1", True),
    ("R5CX123", "0", "", False), ("R5CX123", "", "", False),
])
def test_is_emulator(serial, kq, bq, expected):
    # given device props / when / then
    assert is_emulator(serial, kq, bq) is expected


def test_to_epoch_ms_requires_timezone():
    # given a naive datetime / when / then
    with pytest.raises(ValueError):
        to_epoch_ms(datetime(2026, 12, 20, 14, 0))
    assert to_epoch_ms(BEGIN) == 1797742800000


def test_calendar_insert_command_quotes_korean_and_spaces():
    # given / when
    cmd = calendar_insert_command("보강: 학생A (반)", BEGIN, END, "메모 내용")
    # then
    assert "android.intent.action.INSERT" in cmd and "vnd.android.cursor.item/event" in cmd
    assert "'보강: 학생A (반)'" in cmd and "--el beginTime 1797742800000" in cmd


def test_sms_compose_command_uses_sendto_and_refuses_real_numbers():
    # given a fake number / when / then
    cmd = sms_compose_command("010-0000-0001", "안내 문자")
    assert "android.intent.action.SENDTO" in cmd and "sms:01000000001" in cmd
    with pytest.raises(UnsafeRecipientError):
        sms_compose_command("012-9876-5432", "안내")


# --- device safety --------------------------------------------------------------------

def test_emulator_is_accepted():
    # given an emulator / when / then
    info = driver(FakeAdb()).ensure_safe_device()
    assert info["emulator"] is True and info["device"] == "emulator-5554"


def test_real_device_refused_by_default():
    # given a real phone without --allow-real-device / when / then
    with pytest.raises(NotAnEmulatorError, match="not an emulator"):
        driver(FakeAdb(serial="R5CX123", qemu="")).ensure_safe_device()


def test_real_device_needs_serial_marker():
    # given --allow-real-device but no CODI_DEMO_DEVICE_SERIAL / when / then
    d = driver(FakeAdb(serial="R5CX123", qemu=""), allow_real_device=True, confirm=lambda q: True)
    with pytest.raises(NotAnEmulatorError, match="CODI_DEMO_DEVICE_SERIAL"):
        d.ensure_safe_device()


def test_real_device_marker_must_match_serial():
    # given a marker for another phone / when / then
    env = {**ENV_EMU, "CODI_DEMO_DEVICE_SERIAL": "OTHER"}
    d = driver(FakeAdb(serial="R5CX123", qemu=""), allow_real_device=True, environ=env, confirm=lambda q: True)
    with pytest.raises(NotAnEmulatorError):
        d.ensure_safe_device()


def test_real_device_requires_human_confirmation_showing_model():
    # given a marked real phone and a human who says no
    questions = []
    env = {**ENV_EMU, "CODI_DEMO_DEVICE_SERIAL": "R5CX123"}
    adb = FakeAdb(serial="R5CX123", qemu="", model="TEST-PHONE-01")
    d = driver(adb, allow_real_device=True, environ=env, confirm=lambda q: questions.append(q) or False)
    # when / then refused, and the question named the model
    with pytest.raises(NotAnEmulatorError, match="not confirmed"):
        d.ensure_safe_device()
    assert "TEST-PHONE-01" in questions[0]


def test_real_device_confirmed_once_then_cached():
    # given a marked real phone and a human who says yes
    asked = []
    env = {**ENV_EMU, "CODI_DEMO_DEVICE_SERIAL": "R5CX123"}
    d = driver(FakeAdb(serial="R5CX123", qemu=""), allow_real_device=True, environ=env,
               confirm=lambda q: asked.append(q) or True)
    # when checked twice / then asked only once
    d.ensure_safe_device()
    d.ensure_safe_device()
    assert len(asked) == 1


def test_android_serial_env_selects_device():
    # given ANDROID_SERIAL / when / then adb is called with -s
    adb = FakeAdb(serial="emulator-5556")
    d = driver(adb, environ={**ENV_EMU, "ANDROID_SERIAL": "emulator-5556"})
    d.ensure_safe_device()
    assert adb.calls[0][:3] == ["adb", "-s", "emulator-5556"]


# --- actions --------------------------------------------------------------------------

EDITOR_DEMO = ui_xml({"text": "보강", "bounds": "[0,0][10,10]"},
                     {"text": DEMO, "resource-id": "c:id/calendar", "bounds": "[0,100][500,150]"},
                     {"text": "저장", "resource-id": "c:id/save", "bounds": "[900,50][1000,110]"})
EDITOR_OWNER = ui_xml({"text": "owner@example.com", "resource-id": "c:id/calendar", "bounds": "[0,100][500,150]"},
                      {"text": "저장", "resource-id": "c:id/save", "bounds": "[900,50][1000,110]"})
ACCOUNT_LIST = ui_xml({"text": "owner@example.com", "bounds": "[0,200][500,250]"},
                      {"text": DEMO, "bounds": "[0,300][500,350]"})


def test_add_calendar_event_saves_when_demo_account_selected():
    # given the editor already on the demo account
    adb = FakeAdb(screens=[EDITOR_DEMO, EDITOR_DEMO, EDITOR_DEMO])
    # when
    result = driver(adb).add_calendar_event("보강", BEGIN, END, "메모")
    # then it opened the INSERT intent and tapped Save's center
    assert result["saved"] is True
    assert any("android.intent.action.INSERT" in c for c in adb.shell_commands())
    assert adb.taps() == ["input tap 950 80"]


def test_add_calendar_event_switches_account_before_saving():
    # given the editor on the owner's account
    adb = FakeAdb(screens=[EDITOR_OWNER, EDITOR_OWNER, ACCOUNT_LIST, EDITOR_DEMO, EDITOR_DEMO])
    # when
    result = driver(adb).add_calendar_event("보강", BEGIN, END, "메모")
    # then: tap selector, tap demo account, tap save
    assert result["saved"] is True
    assert adb.taps() == ["input tap 250 125", "input tap 250 325", "input tap 950 80"]


def test_add_calendar_event_stops_without_save_when_account_not_confirmed():
    # given a phone without the demo account in the list
    owner_only = ui_xml({"text": "owner@example.com", "bounds": "[0,200][500,250]"})
    adb = FakeAdb(screens=[EDITOR_OWNER, EDITOR_OWNER, owner_only])
    # when
    result = driver(adb).add_calendar_event("보강", BEGIN, END, "메모")
    # then Save was never tapped
    assert result["saved"] is False and result["stopped"] is True
    assert "input tap 950 80" not in adb.taps()


def test_add_calendar_event_requires_account_env():
    # given no CODI_DEMO_CALENDAR_ACCOUNT
    adb = FakeAdb()
    # when
    result = driver(adb, environ={}).add_calendar_event("보강", BEGIN, END, "메모")
    # then nothing was opened on the phone
    assert result["saved"] is False
    assert not any("INSERT" in c for c in adb.shell_commands())


def test_prepare_sms_opens_composer_only():
    # given / when
    adb = FakeAdb()
    result = driver(adb).prepare_sms("010-0000-0001", "안내")
    # then one SENDTO intent and no taps at all
    assert result == {"composer_opened": True, "sent": False}
    assert any("SENDTO" in c for c in adb.shell_commands()) and adb.taps() == []


def test_prepare_sms_refuses_real_number_before_touching_phone():
    # given / when / then
    adb = FakeAdb()
    with pytest.raises(UnsafeRecipientError):
        driver(adb).prepare_sms("012-2222-3333", "안내")
    assert not any("SENDTO" in c for c in adb.shell_commands())


def test_adb_tap_refuses_send_button():
    # given a send button from a messaging app
    adb = FakeAdb()
    send = UiNode(resource_id="com.google.android.apps.messaging:id/send_message_button_icon",
                  bounds=(900, 1800, 1000, 1900))
    # when / then refused and no input tap issued
    with pytest.raises(SendActionRefused):
        driver(adb).tap(send)
    assert adb.taps() == []


def test_read_screen_returns_visible_text():
    # given
    adb = FakeAdb(screens=[EDITOR_DEMO])
    # when / then
    assert driver(adb).read_screen() == ["보강", DEMO, "저장"]


def test_wireless_device_matches_marker_by_hardware_serial():
    # given a phone connected over Wi-Fi (adb serial ip:port) marked by its hardware serial
    env = {**ENV_EMU, "CODI_DEMO_DEVICE_SERIAL": "R5CX123"}
    adb = FakeAdb(serial="192.168.0.12:40123", qemu="")
    adb.props["ro.serialno"] = "R5CX123"
    d = driver(adb, allow_real_device=True, environ=env, confirm=lambda q: True)
    # when
    info = d.ensure_safe_device()
    # then it is accepted as the registered demo phone
    assert info["device"] == "192.168.0.12:40123" and info["emulator"] is False


def test_wireless_device_with_other_hardware_serial_is_refused():
    # given a Wi-Fi phone whose hardware serial is not the registered one
    env = {**ENV_EMU, "CODI_DEMO_DEVICE_SERIAL": "R5CX123"}
    adb = FakeAdb(serial="192.168.0.12:40123", qemu="")
    adb.props["ro.serialno"] = "OTHERPHONE"
    d = driver(adb, allow_real_device=True, environ=env, confirm=lambda q: True)
    # when / then
    with pytest.raises(NotAnEmulatorError, match="not marked"):
        d.ensure_safe_device()
