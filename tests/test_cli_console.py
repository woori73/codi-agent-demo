import io

from codi_demo.cli import safe_console


def test_safe_console_replaces_symbols_a_cp949_console_cannot_show():
    # given a console stream that only knows cp949
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp949")
    # when it is made safe and asked to print an em dash with Korean text
    safe_console(stream)
    stream.write("코디 — 시작")
    stream.flush()
    # then nothing crashes, Korean stays, and the dash becomes a replacement mark
    assert raw.getvalue().decode("cp949") == "코디 ? 시작"
