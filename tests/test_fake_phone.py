from datetime import datetime

import pytest

from codi_demo.data import KST
from codi_demo.phone import FakePhoneDriver, SendActionRefused, UiNode, UnsafeRecipientError
from codi_demo.phone.fake import DEFAULT_DEMO_ACCOUNT, OWNER_ACCOUNT

BEGIN = datetime(2026, 12, 20, 14, 0, tzinfo=KST)
END = datetime(2026, 12, 20, 15, 30, tzinfo=KST)


def test_add_calendar_event_switches_to_demo_account_then_saves():
    # given a phone whose editor defaults to the owner's personal account
    phone = FakePhoneDriver()
    # when adding an event
    result = phone.add_calendar_event("보강: 학생A", BEGIN, END, "메모")
    # then it was saved to the demo account, never the personal one
    assert result["saved"] is True
    assert phone.calendar[0]["account"] == DEFAULT_DEMO_ACCOUNT
    assert "보강: 학생A" in phone.read_screen()


def test_add_calendar_event_stops_without_saving_when_demo_account_missing():
    # given a phone that has only the personal account
    phone = FakePhoneDriver(accounts_on_phone=(OWNER_ACCOUNT,))
    # when adding an event
    result = phone.add_calendar_event("보강: 학생A", BEGIN, END, "메모")
    # then nothing is saved and the result says it stopped
    assert result["saved"] is False and result["stopped"] is True
    assert phone.calendar == []


def test_prepare_sms_opens_composer_and_never_sends():
    # given a phone
    phone = FakePhoneDriver()
    # when preparing a message
    result = phone.prepare_sms("010-0000-0001", "안내")
    # then the composer shows the send button but nothing was sent or tapped
    assert result == {"composer_opened": True, "sent": False}
    assert "보내기" in phone.read_screen()
    assert phone.sent == [] and phone.taps == []


def test_prepare_sms_refuses_non_demo_number():
    # given a real-looking number / when / then
    with pytest.raises(UnsafeRecipientError):
        FakePhoneDriver().prepare_sms("012-3456-7890", "안내")


def test_send_button_on_composer_cannot_be_tapped():
    # given an open composer
    phone = FakePhoneDriver()
    phone.prepare_sms("010-0000-0001", "안내")
    send = next(n for n in phone.screen if n.text == "보내기")
    # when tapping send / then refused
    with pytest.raises(SendActionRefused):
        phone.tap(send)
    assert phone.sent == []


def test_ensure_safe_device_reports_fake():
    # given / when / then
    assert FakePhoneDriver().ensure_safe_device()["emulator"] is True


def test_read_screen_skips_empty_labels():
    # given a screen with an empty node
    phone = FakePhoneDriver()
    phone.screen = [UiNode(text=""), UiNode(content_desc="아이콘")]
    # when / then
    assert phone.read_screen() == ["아이콘"]
