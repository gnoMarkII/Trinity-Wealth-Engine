"""ตรวจ PII redaction — Thai ID checksum, email, phone, credit card"""
from core.security import _is_valid_thai_id, anonymize_pii


class TestThaiIDChecksum:
    def test_valid_known_id(self):
        # digits = "112345678912X"
        # sum = 13+12+22+30+36+40+42+42+40+36+3+4 = 320
        # check = (11 - 320%11) % 10 = (11 - 1) % 10 = 0
        assert _is_valid_thai_id("1123456789120") is True

    def test_invalid_checksum(self):
        assert _is_valid_thai_id("1234567890123") is False

    def test_wrong_length(self):
        assert _is_valid_thai_id("12345") is False

    def test_non_digit(self):
        assert _is_valid_thai_id("1abc456789012") is False


class TestAnonymize:
    def test_email_redacted(self):
        text = "ส่งเมลถึง user@example.com แล้วนะ"
        out, found = anonymize_pii(text)
        assert "[REDACTED_EMAIL]" in out
        assert "user@example.com" not in out
        assert found is True

    def test_thai_mobile_redacted(self):
        text = "เบอร์ 081-234-5678 ของฉัน"
        out, found = anonymize_pii(text)
        assert "[REDACTED_PHONE]" in out
        assert found is True

    def test_credit_card_redacted(self):
        text = "บัตร 4111 1111 1111 1111"
        out, found = anonymize_pii(text)
        assert "[REDACTED_CREDIT_CARD]" in out
        assert found is True

    def test_no_pii(self):
        text = "ตลาดวันนี้เป็นยังไงบ้าง"
        out, found = anonymize_pii(text)
        assert out == text
        assert found is False

    def test_valid_thai_id_redacted(self):
        text = "เลข 1-1234-56789-12-0 ของฉัน"
        out, found = anonymize_pii(text)
        assert "[REDACTED_THAI_ID]" in out
        assert found is True

    def test_invalid_thai_id_not_redacted(self):
        # 13 digits แต่ checksum ผิด → ไม่ใช่เลข ปชช จริง
        text = "เลข 1-2345-67890-12-3 ของฉัน"
        out, _ = anonymize_pii(text)
        assert "[REDACTED_THAI_ID]" not in out

    def test_thai_adjacent_phone_and_id_redacted(self):
        # Thai characters are Unicode word characters, verify non-digit boundary matches without space
        text_id = "เลขบัตร1123456789120ของผม"
        out_id, found_id = anonymize_pii(text_id)
        assert "[REDACTED_THAI_ID]" in out_id
        assert found_id is True

        text_phone = "ติดต่อเบอร์0812345678ได้เลย"
        out_phone, found_phone = anonymize_pii(text_phone)
        assert "[REDACTED_PHONE]" in out_phone
        assert found_phone is True


class TestEgressSecurityHardening:
    def test_redacts_discord_webhook_url(self):
        from core.security import redact_for_egress

        raw = "Failed POST https://discord.com/api/webhooks/123456789/AbCdEfGhIjKlMnOpQrStUvWxYz"
        cleaned, found = redact_for_egress(raw)
        assert found is True
        assert "123456789" not in cleaned
        assert "[REDACTED_DISCORD_WEBHOOK]" in cleaned

    def test_redacts_structured_dict_and_list_values(self):
        from core.security import redact_structured_for_egress

        payload = {
            "email": "user@example.com",
            "nested": [{"token": "Bearer supersecrettoken123456", "count": 42}],
        }
        cleaned = redact_structured_for_egress(payload)
        assert cleaned["email"] == "[REDACTED_EMAIL]"
        assert cleaned["nested"][0]["token"] == "Bearer [REDACTED_TOKEN]"
        assert cleaned["nested"][0]["count"] == 42

    def test_sanitizes_untrusted_email_html(self):
        from core.security import sanitize_untrusted_html

        raw = '<div onclick="alert(1)"><script>steal()</script><a href="javascript:alert(2)">Click</a><p>OK</p></div>'
        cleaned = sanitize_untrusted_html(raw)
        assert "<script>" not in cleaned.lower()
        assert "onclick" not in cleaned.lower()
        assert "javascript:" not in cleaned.lower()
        assert "<p>OK</p>" in cleaned

    def test_validates_email_identifier(self):
        import pytest
        from core.security import validate_email_identifier

        assert validate_email_identifier("12345_att-1", "message_id") == "12345_att-1"
        for bad in ["123\r\nNOOP", "../etc/passwd", "id with space", 'bad"quote']:
            with pytest.raises(ValueError):
                validate_email_identifier(bad, "message_id")

    def test_logger_redaction_filter_scrubs_secrets(self):
        import logging
        from core.logger import _EgressRedactionFilter

        rec = logging.LogRecord(
            name="test",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="Key leaked: %s",
            args=("AIzaSyDummySecretKey1234567890ABCDEF",),
            exc_info=None,
        )
        assert _EgressRedactionFilter().filter(rec) is True
        assert "AIzaSy" not in rec.getMessage()
        assert "[REDACTED_API_KEY]" in rec.getMessage()


def test_json_egress_preserves_financial_numbers_and_redacts_string_values():
    import json
    from decimal import Decimal
    from langchain_core.messages import ToolMessage
    from core.security import redact_for_egress, sanitize_messages_for_llm

    raw = '{"projected_gross_profit":1123456789120.76,"revenue":4111111111111111,"email":"user@example.com","note":"เลขบัตร1123456789120"}'
    cleaned, found = redact_for_egress(raw)
    payload = json.loads(cleaned, parse_float=Decimal)
    assert found
    assert payload["projected_gross_profit"] == Decimal("1123456789120.76")
    assert payload["revenue"] == 4111111111111111
    assert payload["email"] == "[REDACTED_EMAIL]"
    assert payload["note"] == "เลขบัตร[REDACTED_THAI_ID]"
    message = ToolMessage(content=raw, name="compute_equity_quant_signals", tool_call_id="quant")
    sanitized = sanitize_messages_for_llm([message])[0]
    assert json.loads(sanitized.content, parse_float=Decimal) == payload
    assert message.content == raw


def test_json_without_sensitive_strings_is_preserved_byte_for_byte():
    from core.security import redact_for_egress

    raw = '{ "projected_gross_profit": 1123456789120.76, "revenue": 4111111111111111 }'
    assert redact_for_egress(raw) == (raw, False)


def test_json_egress_redacts_dict_keys_and_preserves_high_precision_numbers():
    from core.security import redact_for_egress, redact_structured_for_egress

    raw = '{"user@example.com": 100, "exact_val": 1234567890123456.78, "trailing": 12.50, "email": "a@b.com"}'
    cleaned, found = redact_for_egress(raw)
    assert found is True
    assert '"[REDACTED_EMAIL]": 100' in cleaned
    assert '"email": "[REDACTED_EMAIL]"' in cleaned
    assert "1234567890123456.78" in cleaned
    assert "12.50" in cleaned
    assert "user@example.com" not in cleaned
    assert "a@b.com" not in cleaned

    escaped_cleaned, escaped_found = redact_for_egress('{"email": "user\\u0040example.com"}')
    assert escaped_found is True
    assert escaped_cleaned == '{"email": "[REDACTED_EMAIL]"}'

    assert redact_structured_for_egress({"user@example.com": 100}) == {"[REDACTED_EMAIL]": 100}
