from __future__ import annotations

import asyncio
import os
import re
from typing import Optional

import httpx
import litellm
from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth

_SPEND_PATTERN = re.compile(
    r"Spend=([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)",
    re.IGNORECASE,
)
_BUDGET_PATTERN = re.compile(
    r"Budget=([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)",
    re.IGNORECASE,
)
_END_USER_PATTERN = re.compile(r"End User=([^, ]+)", re.IGNORECASE)


def _parse_float(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        return float(value.strip())
    except ValueError:
        return None


def _format_usd(value: Optional[float]) -> str:
    if value is None:
        return "unknown"
    if value == 0:
        return "0"

    # Avoid scientific notation for small numbers in user-facing messages.
    formatted = f"{value:.12f}".rstrip("0").rstrip(".")
    return formatted if formatted else "0"


def _extract_email_from_request(request_data: dict) -> Optional[str]:
    candidate = request_data.get("user")
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip().lower()

    proxy_req = request_data.get("proxy_server_request")
    if not isinstance(proxy_req, dict):
        return None

    headers = proxy_req.get("headers")
    if not isinstance(headers, dict):
        return None

    for header_name, header_value in headers.items():
        if not isinstance(header_name, str):
            continue
        if header_name.lower() == "x-openwebui-user-email":
            if isinstance(header_value, str) and header_value.strip():
                return header_value.strip().lower()
    return None


class CreditEnforcerCallback(CustomLogger):
    ZERO_BUDGET_ID = "customer-budget-zero-default"
    ADMIN_BASE_URL = os.environ.get("LITELLM_ADMIN_URL", "http://127.0.0.1:4000").rstrip("/")

    def __init__(self) -> None:
        super().__init__()
        self._provision_lock = asyncio.Lock()

    def _is_budget_exceeded(self, exc: Exception) -> bool:
        if isinstance(exc, litellm.BudgetExceededError):
            return True
        if isinstance(exc, ProxyException) and exc.type == "budget_exceeded":
            return True
        if getattr(exc, "type", None) == "budget_exceeded":
            return True
        return "exceededbudget" in str(exc).lower()

    def _extract_spend(self, exc: Exception) -> Optional[float]:
        direct = _parse_float(getattr(exc, "current_cost", None))
        if direct is not None:
            return direct

        message = str(getattr(exc, "message", str(exc)))
        match = _SPEND_PATTERN.search(message)
        if not match:
            return None
        return _parse_float(match.group(1))

    def _extract_budget(self, exc: Exception) -> Optional[float]:
        direct = _parse_float(getattr(exc, "max_budget", None))
        if direct is not None:
            return direct

        message = str(getattr(exc, "message", str(exc)))
        match = _BUDGET_PATTERN.search(message)
        if not match:
            return None
        return _parse_float(match.group(1))

    def _extract_end_user_from_exception(self, exc: Exception) -> Optional[str]:
        message = str(getattr(exc, "message", str(exc)))
        match = _END_USER_PATTERN.search(message)
        if not match:
            return None
        end_user = match.group(1).strip()
        if not end_user:
            return None
        return end_user.lower()

    def _build_budget_exceeded_http_exception(
        self,
        email: str,
        usage_usd: Optional[float],
        credit_limit_usd: Optional[float],
    ) -> HTTPException:
        message_parts = ["Credits exhausted"]
        if email:
            message_parts.append(f"for {email}")
        message_parts.append(
            f"(usage_usd={_format_usd(usage_usd)}, credit_limit_usd={_format_usd(credit_limit_usd)})"
        )
        exc = HTTPException(status_code=400, detail=" ".join(message_parts))
        setattr(exc, "type", "budget_exceeded")
        setattr(exc, "param", None)
        return exc

    def _admin_headers(self) -> dict[str, str]:
        master_key = os.environ.get("LITELLM_MASTER_KEY", "").strip()
        if not master_key:
            raise RuntimeError("LITELLM_MASTER_KEY is required for zero-budget auto-provisioning.")

        return {
            "Authorization": f"Bearer {master_key}",
            "Content-Type": "application/json",
        }

    async def _admin_call(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
    ) -> tuple[int, object]:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.request(
                method,
                f"{self.ADMIN_BASE_URL}{path}",
                headers=self._admin_headers(),
                params=params,
                json=json_body,
            )
        try:
            payload: object = response.json()
        except Exception:
            payload = response.text
        return response.status_code, payload

    async def _get_customer_record(self, email: str) -> Optional[dict]:
        status, payload = await self._admin_call(
            "GET",
            "/customer/info",
            params={"end_user_id": email},
        )
        if status == 404:
            return None
        if status >= 400:
            raise RuntimeError(f"customer/info failed (status={status}, payload={payload})")
        if isinstance(payload, dict):
            return payload
        raise RuntimeError("customer/info returned a non-object response")

    async def _ensure_zero_budget_customer(self, email: str) -> Optional[dict]:
        async with self._provision_lock:
            existing = await self._get_customer_record(email)
            if existing is not None:
                return existing

            budget_payload = {"budget_id": self.ZERO_BUDGET_ID, "max_budget": 0.0}
            status, payload = await self._admin_call("POST", "/budget/update", json_body=budget_payload)
            if status >= 400:
                raise RuntimeError(f"budget upsert failed (status={status}, payload={payload})")

            customer_payload = {"user_id": email, "budget_id": self.ZERO_BUDGET_ID, "blocked": False}
            status, payload = await self._admin_call("POST", "/customer/new", json_body=customer_payload)
            if status >= 400:
                status, payload = await self._admin_call("POST", "/customer/update", json_body=customer_payload)
                if status >= 400:
                    raise RuntimeError(f"customer upsert failed (status={status}, payload={payload})")

        return await self._get_customer_record(email)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache,
        data: dict,
        call_type,
    ):
        _ = cache
        _ = call_type

        email = _extract_email_from_request(data)
        if not email:
            return data

        authenticated_budget = _parse_float(getattr(user_api_key_dict, "end_user_max_budget", None))
        if authenticated_budget is not None and authenticated_budget > 0:
            return data

        try:
            customer = await self._get_customer_record(email)
            if customer is None:
                customer = await self._ensure_zero_budget_customer(email)
                if customer is None:
                    raise RuntimeError("customer provisioning returned no record")
        except Exception:
            failure = HTTPException(
                status_code=503,
                detail="Credit enforcement unavailable: failed to verify or provision customer budget.",
            )
            setattr(failure, "type", "service_unavailable")
            setattr(failure, "param", None)
            return failure

        spend = _parse_float(customer.get("spend")) if isinstance(customer, dict) else None
        if spend is None:
            spend = 0.0

        budget_obj = customer.get("litellm_budget_table") if isinstance(customer, dict) else None
        budget = _parse_float(budget_obj.get("max_budget")) if isinstance(budget_obj, dict) else None
        if budget is None:
            budget = authenticated_budget

        if budget is None or budget <= 0.0:
            return self._build_budget_exceeded_http_exception(
                email=email,
                usage_usd=spend,
                credit_limit_usd=0.0 if budget is None else budget,
            )

        return data

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: Optional[str] = None,
    ):
        _ = traceback_str
        if not self._is_budget_exceeded(original_exception):
            return None

        usage_usd = self._extract_spend(original_exception)
        credit_limit_usd = self._extract_budget(original_exception)

        end_user_id = getattr(user_api_key_dict, "end_user_id", None)
        if not isinstance(end_user_id, str) or not end_user_id.strip():
            end_user_id = _extract_email_from_request(request_data)
        if (not isinstance(end_user_id, str) or not end_user_id.strip()) and isinstance(
            original_exception,
            Exception,
        ):
            end_user_id = self._extract_end_user_from_exception(original_exception)
        elif isinstance(end_user_id, str):
            end_user_id = end_user_id.strip().lower()

        message_parts = ["Credits exhausted"]
        if isinstance(end_user_id, str) and end_user_id:
            message_parts.append(f"for {end_user_id}")
        message_parts.append(
            f"(usage_usd={_format_usd(usage_usd)}, credit_limit_usd={_format_usd(credit_limit_usd)})"
        )
        normalized_message = " ".join(message_parts)

        setattr(original_exception, "message", normalized_message)
        setattr(original_exception, "args", (normalized_message,))

        if isinstance(original_exception, ProxyException):
            existing_fields = {}
            provider_specific = getattr(original_exception, "provider_specific_fields", None)
            if isinstance(provider_specific, dict):
                existing_fields.update(provider_specific)
            existing_fields.update(
                {
                    "usage_usd": usage_usd,
                    "credit_limit_usd": credit_limit_usd,
                    "end_user_id": end_user_id,
                }
            )
            setattr(original_exception, "provider_specific_fields", existing_fields)

        return None


credit_enforcer = CreditEnforcerCallback()
