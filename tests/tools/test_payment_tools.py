"""Contract tests for payment tools."""

from src.tools.payment_tools import ConfirmPaymentTool, CreatePaymentIntentTool


class TestCreatePaymentIntent:
    def test_creates_intent(self):
        tool = CreatePaymentIntentTool(mock=True)
        result = tool.execute(amount=1000.0, currency="USD")
        assert result["status"] == "intent_created"
        assert result["amount"] == 1000.0
        assert "payment_intent_id" in result

    def test_schema(self):
        tool = CreatePaymentIntentTool(mock=True)
        result = tool.execute(amount=500.0)
        required = {"payment_intent_id", "amount", "currency", "status", "idempotency_key"}
        assert required.issubset(set(result.keys()))

    def test_idempotency_key_passthrough(self):
        tool = CreatePaymentIntentTool(mock=True)
        result = tool.execute(amount=100.0, idempotency_key="idem-test-123")
        assert result["idempotency_key"] == "idem-test-123"

    def test_unique_intent_ids(self):
        tool = CreatePaymentIntentTool(mock=True)
        r1 = tool.execute(amount=100.0)
        r2 = tool.execute(amount=100.0)
        assert r1["payment_intent_id"] != r2["payment_intent_id"]


class TestConfirmPayment:
    def test_confirms_payment(self):
        tool = ConfirmPaymentTool(mock=True)
        result = tool.execute(payment_intent_id="pi-abc123")
        assert result["status"] == "confirmed"
        assert result["payment_intent_id"] == "pi-abc123"
        assert "transaction_id" in result

    def test_schema(self):
        tool = ConfirmPaymentTool(mock=True)
        result = tool.execute(payment_intent_id="pi-test")
        required = {"payment_intent_id", "status", "transaction_id"}
        assert required.issubset(set(result.keys()))
