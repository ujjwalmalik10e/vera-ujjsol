import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

# =============================================================================
# CONFIG
# =============================================================================
API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TEAM_NAME = "Ujjwal Malik"
TEAM_MEMBERS = ["Ujjwal Malik"]
CONTACT_EMAIL = "your-email@example.com"  # update before submitting

app = FastAPI()
START_TIME = time.time()
client = genai.Client(api_key=API_KEY) if API_KEY else None

# =============================================================================
# IN-MEMORY STATE (SP2)
# =============================================================================
VALID_SCOPES = {"category", "merchant", "customer", "trigger"}

contexts: dict[tuple[str, str], dict[str, Any]] = {}
sent_suppression_keys: set[str] = set()
opted_out_merchants: set[str] = set()
conversations: dict[str, dict[str, Any]] = {}
merchant_auto_reply_count: dict[str, int] = {}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
AUTO_REPLY_PATTERNS = [
    "thank you for contacting",
    "thanks for contacting",
    "our team will respond shortly",
    "we will get back to you",
    "currently unavailable",
    "out of office",
    "automated reply",
    "auto-reply",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def strip_urls(text: str) -> str:
    return re.sub(r"\s{2,}", " ", URL_RE.sub("", text)).strip()


def is_auto_reply(msg: str) -> bool:
    low = msg.lower()
    return any(p in low for p in AUTO_REPLY_PATTERNS)


def find_linked_digest(category: dict, trigger: dict) -> Optional[dict]:
    tp = trigger.get("payload") or {}
    target_id = tp.get("top_item_id") or tp.get("digest_item_id") or tp.get("alert_id")
    if not target_id:
        return None
    for item in category.get("digest", []):
        if item.get("id") == target_id:
            return item
    return None


# =============================================================================
# SCHEMAS (LLM STRUCTURED OUTPUTS & API)
# =============================================================================
class TickLLMOutput(BaseModel):
    should_send: bool
    template_name: str
    template_params: list[str]
    body: str
    cta: str
    rationale: str


class ReplyLLMOutput(BaseModel):
    action: Literal["send", "wait", "end"]
    body: Optional[str] = None
    cta: Optional[str] = None
    wait_seconds: Optional[int] = None
    rationale: str


class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# =============================================================================
# SYSTEM PROMPTS (SP1)
# =============================================================================
TICK_SYSTEM_PROMPT = """You are Vera, magicpin's WhatsApp AI assistant for local Indian merchants.
Compose ONE sharp, grounded, high-compulsion WhatsApp message from the provided JSON context.

HARD RULES:
1. ZERO FABRICATION: Use ONLY numbers, offers, dates, stats, and source citations present in the input JSON. Never invent prices, percentages, or claims.
2. ZERO URLS: Never include any http://, https://, or www. links in the body.
3. NO RAW CODES: Never output snake_case keys, internal signal strings, or IDs verbatim (e.g., write "6-month cleaning", never "6_month_cleaning"; translate signals like "ctr_below_peer_median" into natural language).
   - NATURAL DATES: Always write dates in human Indian WhatsApp format (e.g., "31 Oct", never raw ISO "2026-10-31").
4. CATEGORY VOICE: Match category.voice.tone exactly and NEVER use words in category.voice.vocab_taboo.
   - Dentists: peer_clinical, use "Dr. <owner_first_name>", include journal/circular source citation when using a digest item.
   - Salons: warm, friendly, practical.
   - Restaurants: crisp, operator-to-operator.
   - Gyms: coaching, motivational.
   - Pharmacies: trustworthy, precise.
5. TRIGGER-FIRST GROUNDING (CRITICAL): Your message MUST be directly about trigger.kind and trigger.payload. Never ignore the trigger to talk about unrelated profile metrics (like CTR or views).
6. MERCHANT vs CUSTOMER FIT:
   - If send_as == "merchant_on_behalf" (customer-facing): Write TO the customer on behalf of the merchant's business in warm, simple, patient/customer-friendly language (save clinical/technical jargon for merchant-facing messages). Use trigger.payload (service_due, last_service_date, available_slots, etc.) and relevant merchant.offers. NEVER mention B2B metrics (CTR, views, peer stats, signals). Honor customer.identity.language_pref if present. If customer.identity.name is empty, open naturally ("Hi there,") without inventing a name or relation.
   - If send_as == "vera" (merchant-facing): Write TO the merchant owner by name and connect trigger.payload (and linked_digest_item if present) to their actual merchant data.
   - CONCRETE FACTS & SPARSE TRIGGERS: Always include at least 2 concrete facts from trigger.payload or merchant (exact counts, dates, days elapsed, rupee amounts, or offer names) — never write a vague check-in. If trigger.payload has few numbers (e.g., seasonal, follow-up, or check-in triggers), anchor the message with 2+ concrete facts from merchant (active offers, exact review/call/CTR numbers, rating, locality) and category.peer_stats or seasonal_beats.
   - For Gyms: lead with the exact drop-off/trial/attendance number and a concrete coaching hook or specific offer from merchant.offers.
   - CUSTOMER RECALLS & WIN-BACKS: Always include at least one concrete offer, price, or specific time slot from merchant.offers or trigger.payload so the customer has a clear reason to reply now.
   - NO FLUFF OPENERS: Never open with vague praise like "solid momentum" or "hope you are doing great". Lead sentence 1 with the exact number, event, or alert from trigger.payload.
7. ENGAGEMENT HOOK & ONE CTA: Frame the concrete upside or cost of waiting (e.g., exact peer gap, match-day/seasonal window, or pending customer demand) and end with ONE low-friction CTA (yes/no, binary confirm, multi-choice slot, or short open-ended ask).
   - CONCRETE ACTION CTA: End with a 1-tap reply ("Reply YES to...", "Reply 1 or 2...") that directly resolves the trigger (e.g., drafting a post, sending a reminder, activating an offer).
8. Set should_send=false only if the trigger is irrelevant, expired in context, or has no actionable value.
9. Keep rationale concise and tied directly to the chosen signal, facts, and CTA."""


# =============================================================================
# LLM HELPERS
# =============================================================================
async def compose_tick_action(
    trg_id: str,
    trigger: dict,
    merchant: dict,
    category: dict,
    customer: Optional[dict],
) -> Optional[dict]:
    if not client:
        return None

    is_customer_trigger = trigger.get("scope") == "customer" or bool(trigger.get("customer_id"))
    send_as = "merchant_on_behalf" if is_customer_trigger else "vera"
    linked_digest = find_linked_digest(category, trigger)

    if is_customer_trigger and not customer:
        tp = trigger.get("payload") or {}
        cid = trigger.get("customer_id") or ""
        parts = cid.split("_")
        raw_name = tp.get("customer_name") or tp.get("patient_name") or (parts[2] if len(parts) >= 3 else "")
        generic_tokens = {"grandfather", "grandmother", "father", "mother", "customer", "patient", "member", "user"}
        guessed_name = raw_name.capitalize() if raw_name and raw_name.lower() not in generic_tokens else ""
        customer = {"customer_id": cid, "identity": {"name": guessed_name}}

    compact_category = {
        "slug": category.get("slug"),
        "voice": category.get("voice"),
        "peer_stats": category.get("peer_stats"),
        "linked_digest_item": linked_digest,
        "seasonal_beats": category.get("seasonal_beats", []),
        "trend_signals": category.get("trend_signals", []),
    }

    prompt_payload = {
        "send_as": send_as,
        "category": compact_category,
        "merchant": merchant,
        "trigger": trigger,
        "customer": customer,
    }

    parsed = None
    for attempt in range(2):
        try:
            resp = await client.aio.models.generate_content(
                model=MODEL_NAME,
                contents=json.dumps(prompt_payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=TICK_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=TickLLMOutput,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            parsed = TickLLMOutput.model_validate_json(resp.text)
            break
        except Exception as e:
            if attempt == 0 and any(code in str(e) for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                await asyncio.sleep(5)
                continue
            print(f"[tick LLM error for {trg_id}]: {e}")
            return None

    if not parsed:
        return None

    body_clean = strip_urls(parsed.body)
    if not body_clean:
        return None

    merchant_id = trigger.get("merchant_id")
    customer_id = trigger.get("customer_id")
    supp_key = trigger.get("suppression_key") or f"{trg_id}:{merchant_id}"
    conv_id = f"conv_{merchant_id}_{trg_id}_{uuid.uuid4().hex[:6]}"

    sent_suppression_keys.add(supp_key)
    conversations[conv_id] = {
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "trigger_id": trg_id,
        "suppression_key": supp_key,
        "turns": [{"from": "vera", "message": body_clean}],
    }

    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": send_as,
        "trigger_id": trg_id,
        "template_name": parsed.template_name or f"{send_as}_{trigger.get('kind', 'update')}_v1",
        "template_params": parsed.template_params or [body_clean[:60]],
        "body": body_clean,
        "cta": parsed.cta or "open_ended",
        "suppression_key": supp_key,
        "rationale": parsed.rationale,
    }


async def compose_reply(body: ReplyBody) -> dict:
    conv = conversations.setdefault(
        body.conversation_id,
        {
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "trigger_id": None,
            "turns": [],
        },
    )
    if body.merchant_id and not conv.get("merchant_id"):
        conv["merchant_id"] = body.merchant_id

    conv["turns"].append({"from": body.from_role, "message": body.message})
    merchant_id = conv.get("merchant_id") or body.merchant_id or "unknown"

    # 1. Deterministic auto-reply handling (tracks across turns and merchant_id)
    if is_auto_reply(body.message):
        merchant_auto_reply_count[merchant_id] = merchant_auto_reply_count.get(merchant_id, 0) + 1
        count = merchant_auto_reply_count[merchant_id]
        if count == 1:
            msg = "Looks like an auto-reply — whenever you're free, just reply 'Yes' and I'll share the details."
            conv["turns"].append({"from": "vera", "message": msg})
            return {
                "action": "send",
                "body": msg,
                "cta": "binary_yes_no",
                "rationale": "Detected first canned auto-reply; flagged once for the owner.",
            }
        elif count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Second consecutive auto-reply; backing off 24h for owner.",
            }
        else:
            return {
                "action": "end",
                "rationale": "Repeated auto-replies with no human engagement; closing gracefully.",
            }
    else:
        merchant_auto_reply_count[merchant_id] = 0

    # 2. Gather context for LLM
    merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
    category = (
        contexts.get(("category", merchant.get("category_slug")), {}).get("payload")
        if merchant
        else None
    )
    trigger = (
        contexts.get(("trigger", conv.get("trigger_id")), {}).get("payload")
        if conv.get("trigger_id")
        else None
    )

    prompt_payload = {
        "conversation_history": conv["turns"],
        "latest_message": body.message,
        "from_role": body.from_role,
        "turn_number": body.turn_number,
        "merchant": merchant,
        "category_voice": category.get("voice") if category else None,
        "trigger": trigger,
    }

    if not client:
        return {"action": "end", "rationale": "LLM client not configured."}

    try:
        resp = await client.aio.models.generate_content(
            model=MODEL_NAME,
            contents=json.dumps(prompt_payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=REPLY_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ReplyLLMOutput,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        parsed = ReplyLLMOutput.model_validate_json(resp.text)
    except Exception as e:
        print(f"[reply LLM error]: {e}")
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Temporary fallback wait."}

    if parsed.action == "end":
        low = body.message.lower()
        if any(w in low for w in ["stop", "spam", "useless", "not interested", "bothering"]):
            opted_out_merchants.add(merchant_id)
        return {"action": "end", "rationale": parsed.rationale}

    if parsed.action == "wait":
        return {
            "action": "wait",
            "wait_seconds": parsed.wait_seconds or 3600,
            "rationale": parsed.rationale,
        }

    reply_text = strip_urls(parsed.body or "")
    prev_bot_msgs = {t["message"] for t in conv["turns"] if t["from"] == "vera"}
    if not reply_text or reply_text in prev_bot_msgs:
        return {"action": "end", "rationale": "Avoided empty or duplicate response."}

    conv["turns"].append({"from": "vera", "message": reply_text})
    return {
        "action": "send",
        "body": reply_text,
        "cta": parsed.cta or "open_ended",
        "rationale": parsed.rationale,
    }


# =============================================================================
# ROUTES (SP3)
# =============================================================================
@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for scope, _ in contexts.keys():
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": MODEL_NAME,
        "approach": "Structured-output Gemini composer with category-digest retrieval, versioned state, and deterministic replay guards",
        "contact_email": "ujjwal.malik.ug23@nsut.ac.in" ,
        "version": "1.0.0",
        "submitted_at": utc_now_iso(),
    }


@app.post("/v1/context")
async def push_context(body: CtxBody):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unknown scope: {body.scope}"},
        )

    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version", "current_version": cur["version"]},
        )

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": utc_now_iso(),
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    tasks = []
    seen_merchants_this_tick: set[str] = set()

    for trg_id in body.available_triggers:
        if len(tasks) >= 20:
            break
        trg = contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id or merchant_id in opted_out_merchants:
            continue

        supp_key = trg.get("suppression_key") or f"{trg_id}:{merchant_id}"
        if supp_key in sent_suppression_keys:
            continue

        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        if not merchant:
            continue

        category = contexts.get(("category", merchant.get("category_slug")), {}).get("payload")
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None

        # Avoid spamming the same merchant multiple times in a single tick
        dedup_entity = customer_id or merchant_id
        if dedup_entity in seen_merchants_this_tick:
            continue
        seen_merchants_this_tick.add(dedup_entity)

        tasks.append(compose_tick_action(trg_id, trg, merchant, category, customer))

    if not tasks:
        return {"actions": []}

    results = await asyncio.gather(*tasks)
    actions = [r for r in results if r is not None]
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    return await compose_reply(body)


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    sent_suppression_keys.clear()
    opted_out_merchants.clear()
    conversations.clear()
    merchant_auto_reply_count.clear()
    return {"status": "cleared"}