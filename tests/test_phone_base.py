import pytest

from codi_demo.phone import (
    FakePhoneDriver,
    FlakyScreenDriver,
    SendActionRefused,
    UiNode,
    UnsafeRecipientError,
    find_save_button,
    is_send_element,
    require_fake_number,
    select_calendar_account,
)


@pytest.mark.parametrize("node", [
    UiNode(text="보내기"),
    UiNode(text="전송"),
    UiNode(text="Send"),
    UiNode(text="SEND SMS"),
    UiNode(content_desc="Send message"),
    UiNode(resource_id="com.google.android.apps.messaging:id/send_message_button_icon"),
    UiNode(resource_id="com.vendor.messaging:id/send_button1"),
])
def test_is_send_element_detects_send_buttons(node):
    # given a send-like element / when checked / then it is flagged
    assert is_send_element(node) is True


@pytest.mark.parametrize("node", [
    UiNode(text="저장"), UiNode(text="Save"), UiNode(text="Sender name"), UiNode(resource_id="x:id/save"),
])
def test_is_send_element_ignores_other_elements(node):
    # given a non-send element / when checked / then it is not flagged
    assert is_send_element(node) is False


def test_tap_refuses_send_element_and_never_reaches_device():
    # given a phone and a send button
    phone = FakePhoneDriver()
    send = UiNode(text="보내기", resource_id="x:id/send_message_button")
    # when tapping it / then the guard refuses and nothing was tapped
    with pytest.raises(SendActionRefused):
        phone.tap(send)
    assert phone.taps == []


def test_find_save_button_prefers_label_and_skips_send():
    # given an editor with a send-like and a save button
    nodes = [UiNode(text="Send"), UiNode(text="취소"), UiNode(text="저장", bounds=(0, 0, 10, 10))]
    # when searching / then the save button is returned
    assert find_save_button(nodes).text == "저장"


def test_find_save_button_falls_back_to_resource_id():
    # given a save icon without text
    nodes = [UiNode(resource_id="com.google.android.calendar:id/save")]
    # when / then
    assert find_save_button(nodes).resource_id.endswith("save")


def test_find_save_button_returns_none_when_absent():
    # given no save button / when / then
    assert find_save_button([UiNode(text="뒤로")]) is None


@pytest.mark.parametrize("number", ["010-0000-0001", "010-0000-0008"])
def test_require_fake_number_accepts_demo_numbers(number):
    # given a fake demo number / when validated / then it passes
    assert require_fake_number(number) == number


@pytest.mark.parametrize("number", ["012-3456-7890", "01000000001", "+82-10-0000-0001", "112", ""])
def test_require_fake_number_refuses_everything_else(number):
    # given a real-looking or malformed number / when validated / then it is refused
    with pytest.raises(UnsafeRecipientError):
        require_fake_number(number)


class _Screens:
    """Minimal UI for select_calendar_account: editor -> list -> editor."""

    def __init__(self, selected, accounts):
        self.selected, self.accounts, self.mode, self.taps = selected, accounts, "editor", []

    def dump(self):
        if self.mode == "editor":
            return [UiNode(text="일정 추가"), UiNode(text=self.selected), UiNode(text="저장")]
        return [UiNode(text=a) for a in self.accounts]

    def tap(self, node):
        self.taps.append(node.text)
        if self.mode == "editor":
            self.mode = "list"
        else:
            self.selected, self.mode = node.text, "editor"


def test_select_calendar_account_already_selected():
    # given the demo account already shown
    ui = _Screens("demo@example.com", ["demo@example.com"])
    # when
    ok, detail = select_calendar_account(ui.dump, ui.tap, "demo@example.com")
    # then nothing is tapped
    assert ok and ui.taps == []
    assert "demo@example.com" not in detail


def test_select_calendar_account_switches_from_owner_account():
    # given the owner's personal account selected
    ui = _Screens("owner@example.com", ["owner@example.com", "demo@example.com"])
    # when
    ok, _ = select_calendar_account(ui.dump, ui.tap, "demo@example.com")
    # then it opened the selector and picked the demo account
    assert ok and ui.selected == "demo@example.com"


def test_select_calendar_account_fails_when_demo_account_missing():
    # given a phone without the demo account
    ui = _Screens("owner@example.com", ["owner@example.com"])
    # when
    ok, detail = select_calendar_account(ui.dump, ui.tap, "demo@example.com")
    # then it is not confirmed
    assert not ok and "not in the calendar list" in detail


def test_select_calendar_account_requires_configuration():
    # given no account configured / when / then
    ok, detail = select_calendar_account(lambda: [], lambda n: None, "")
    assert not ok and "CODI_DEMO_CALENDAR_ACCOUNT" in detail


def test_flaky_screen_driver_returns_empty_first_then_real_text():
    # given a flaky wrapper around a fake phone
    phone = FlakyScreenDriver(FakePhoneDriver(), empty_reads=1)
    # when reading twice / then the first read is empty and the second is not
    assert phone.read_screen() == []
    assert phone.read_screen() == ["홈 화면"]
