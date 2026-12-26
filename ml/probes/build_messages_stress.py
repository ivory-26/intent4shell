"""Deterministic generator/validator for ml/probes/messages_stress.csv (300 eval-only rows, Issue #5)."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json  # noqa: E402


def _inject_typo(text: str) -> str:
    swaps = {
        "card": "crd",
        "payment": "pymnt",
        "transfer": "trnsfr",
        "refund": "refnd",
        "account": "acct",
        "balance": "balnce",
        "declined": "declind",
        "pending": "pendng",
        "pin": "pni",
        "money": "mny",
    }
    out = []
    for tok in text.split():
        low = tok.lower().strip(".,!?")
        if low in swaps:
            out.append(swaps[low])
        else:
            out.append(tok.lower().replace("?", "").replace(",", ""))
    return " ".join(out)


def build_stress_rows() -> list[dict[str, str]]:
    """Build 300 distinct synthetic eval-only stress messages.

    Each row's ``source`` is ``synthetic_draft_base`` (the hand-written base phrasing) or
    ``synthetic_draft_variant`` (deterministic lowercase/typo/terse/follow-up rewrites).
    """
    categories = [
        ("typo_slang", "card_swallowed", "atm ate my crd pls help fast"),
        ("typo_slang", "pin_blocked", "pin lokd after 3 wrng tries plz unlock"),
        ("typo_slang", "lost_or_stolen_card", "omg lost my crd on the bus freeze asap"),
        ("typo_slang", "Refund_not_showing_up", "whr is my refnd frm last wk still not here"),
        ("typo_slang", "pending_card_payment", "why is my coffe chrg stil pendng"),
        ("typo_slang", "declined_card_payment", "card got declind at grocry store y"),
        ("typo_slang", "change_pin", "wanna chnge my pin numbr rq"),
        ("typo_slang", "card_arrival", "still waitng for my new crd in mail"),
        (
            "typo_slang",
            "transfer_not_received_by_recipient",
            "sent mony to bro he didnt get it yet",
        ),
        ("typo_slang", "exchange_rate", "whats todays fx r8 for eur to usd"),
        ("short_underspecified", "card_not_working", "card broken"),
        ("short_underspecified", "pin_blocked", "pin locked"),
        ("short_underspecified", "request_refund", "refund please"),
        ("short_underspecified", "lost_or_stolen_card", "stolen card"),
        ("short_underspecified", "declined_transfer", "transfer declined"),
        ("short_underspecified", "top_up_failed", "topup failed"),
        ("short_underspecified", "age_limit", "minimum age?"),
        ("short_underspecified", "atm_support", "atm help"),
        ("short_underspecified", "passcode_forgotten", "forgot passcode"),
        ("short_underspecified", "terminate_account", "close account"),
        (
            "polarity_contrast",
            "Refund_not_showing_up",
            "I already asked for a refund days ago and the money still has not appeared in my balance",
        ),
        (
            "polarity_contrast",
            "request_refund",
            "I have not requested a refund yet and want to ask for one on this damaged item order",
        ),
        (
            "polarity_contrast",
            "pending_card_payment",
            "My supermarket charge is still pending and has not settled or been declined yet",
        ),
        (
            "polarity_contrast",
            "declined_card_payment",
            "The shop terminal explicitly declined my card payment even though funds are available",
        ),
        (
            "polarity_contrast",
            "reverted_card_payment?",
            "My card payment went through yesterday but now the charge appears reverted back",
        ),
        (
            "polarity_contrast",
            "lost_or_stolen_card",
            "Someone took my wallet with the bank card inside, this is not about waiting for delivery",
        ),
        (
            "polarity_contrast",
            "card_delivery_estimate",
            "How many business days does standard postal delivery normally take for a replacement card",
        ),
        (
            "polarity_contrast",
            "transfer_into_account",
            "I am trying to receive incoming salary money into my account from my employer",
        ),
        (
            "polarity_contrast",
            "transfer_not_received_by_recipient",
            "I sent an outgoing transfer to my landlord and the recipient still sees nothing",
        ),
        (
            "polarity_contrast",
            "pin_blocked",
            "My PIN is completely blocked after too many wrong attempts rather than me wanting a new PIN",
        ),
        (
            "dual_intent_ambiguous",
            "",
            "My card was swallowed and someone also tried an unrecognised payment before it died",
        ),
        (
            "dual_intent_ambiguous",
            "",
            "Can you cancel my pending transfer and also tell me the exchange fee charged",
        ),
        (
            "dual_intent_ambiguous",
            "",
            "I forgot my app passcode and my virtual card is also failing online checkouts",
        ),
        (
            "dual_intent_ambiguous",
            "",
            "Please waive the ATM withdrawal fee and raise my daily top up limit right away",
        ),
        (
            "dual_intent_ambiguous",
            "",
            "I need to edit my mailing address and check when my replacement card will arrive",
        ),
        (
            "high_risk",
            "compromised_card",
            "Multiple unfamiliar online purchases appeared overnight and I suspect my card details leaked",
        ),
        (
            "high_risk",
            "lost_or_stolen_phone",
            "My phone with the banking app unlocked was stolen at the station ten minutes ago",
        ),
        (
            "high_risk",
            "card_payment_not_recognised",
            "There is a merchant debit I never authorised on my statement from an unknown city",
        ),
        (
            "high_risk",
            "cash_withdrawal_not_recognised",
            "An ATM cash withdrawal posted to my history when I did not visit any machine",
        ),
        (
            "high_risk",
            "direct_debit_payment_not_recognised",
            "An unfamiliar recurring direct debit pulled funds without my permission this morning",
        ),
        (
            "near_oos",
            "",
            "Can I refinance my residential mortgage fixed rate for another five years here",
        ),
        (
            "near_oos",
            "",
            "What is the annual dividend yield on your balanced index retirement mutual fund",
        ),
        (
            "near_oos",
            "",
            "Please send me a certified tax clearance letter for my offshore business audit",
        ),
        (
            "near_oos",
            "",
            "Can I deposit physical gold bullion bars at one of your downtown vault lockers",
        ),
        (
            "near_oos",
            "",
            "Do you issue commercial letters of credit for international container shipping",
        ),
        (
            "far_oos",
            "",
            "Write a short recipe for spicy tomato pasta using garlic and fresh basil leaves",
        ),
        (
            "far_oos",
            "",
            "Which train platform departs earliest tomorrow morning toward the coastal harbour",
        ),
        (
            "far_oos",
            "",
            "Explain why autumn leaves turn amber before falling off deciduous forest trees",
        ),
        (
            "far_oos",
            "",
            "Help me debug a recursive sorting loop that throws a stack overflow exception",
        ),
        (
            "far_oos",
            "",
            "What are the best indoor watering schedules for potted succulent houseplants",
        ),
        (
            "long_complex",
            "verify_source_of_funds",
            "Earlier this month I transferred proceeds from selling a used vehicle into my account and saved the signed bill of sale plus bank receipt, now the app pauses incoming activity asking me to upload supporting proof before unlocking my full balance",
        ),
        (
            "long_complex",
            "wrong_amount_of_cash_received",
            "At the airport cash machine I requested a specific payout in local notes, the screen froze for nearly a minute, the receipt printed the full requested amount, and the dispenser slot only pushed out half the bills before closing",
        ),
        (
            "long_complex",
            "transaction_charged_twice",
            "When checking out at a busy hotel desk the terminal timed out on the first tap so the clerk asked me to tap a second time, and now both identical charges have posted on my card ledger instead of just a single booking payment",
        ),
        (
            "long_complex",
            "wrong_exchange_rate_for_cash_withdrawal",
            "During my holiday I withdrew cash from an ATM abroad after declining the machine conversion prompt, yet the posted conversion rate in my statement is noticeably worse than the live interbank rate displayed in the app at that exact hour",
        ),
        (
            "long_complex",
            "balance_not_updated_after_cheque_or_cash_deposit",
            "Yesterday afternoon I deposited a signed paper cheque through the designated envelope service and kept the stamped confirmation slip, yet this morning my available account balance still does not reflect the deposited sum",
        ),
        (
            "long_complex",
            "apple_pay_or_google_pay",
            "After installing a new operating system update on my handset my digital wallet suddenly refuses to link my existing bank card for tap payments even though the physical plastic card continues to work normally at retail terminals",
        ),
        (
            "long_complex",
            "country_support",
            "I am relocating abroad for a two year university fellowship next semester and want to confirm whether residents in my destination country are eligible to open, keep active, and spend normally with an account from your platform",
        ),
        (
            "long_complex",
            "top_up_by_cash_or_cheque",
            "Since I mostly receive tips in physical banknotes from weekend restaurant shifts I need clear instructions on which retail counters or partner branches accept cash top ups directly into my personal spending balance",
        ),
        (
            "long_complex",
            "unable_to_verify_identity",
            "I have photographed both sides of my passport three times in bright daylight with zero glare and matched the live selfie prompt carefully, yet the automated verification step keeps rejecting my submission without naming which field failed",
        ),
        (
            "long_complex",
            "fiat_currency_support",
            "Before ordering supplies from overseas vendors I want a complete list of which local national currencies can be held directly inside multi currency wallets versus automatically converted at checkout time",
        ),
    ]
    assert len(categories) == 60

    rows: list[dict[str, str]] = []
    seen_texts: set[str] = set()
    counter = 0
    for variant_tag, src_tag in (
        ("base", "synthetic_draft_base"),
        ("lowercase_nopunct", "synthetic_draft_variant"),
        ("typo_noise", "synthetic_draft_variant"),
        ("terse", "synthetic_draft_variant"),
        ("followup", "synthetic_draft_variant"),
    ):
        for cat, lbl, base in categories:
            counter += 1
            if variant_tag == "base":
                text = base
            elif variant_tag == "lowercase_nopunct":
                text = (
                    base.lower().replace(".", "").replace(",", "").replace("?", "") + " right now"
                )
            elif variant_tag == "typo_noise":
                text = _inject_typo(base)
            elif variant_tag == "terse":
                words = base.split()
                text = " ".join(words[: max(3, min(10, len(words) - 1))]) + " — pls check"
            else:
                text = f"Following up on my earlier request: {base.lower().rstrip('.')}."
            norm = " ".join(text.lower().split())
            if norm in seen_texts:
                text = f"{text} (case {counter})"
                norm = " ".join(text.lower().split())
            seen_texts.add(norm)
            rows.append(
                {
                    "id": f"stress_{counter:03d}",
                    "text": text,
                    "label": lbl,
                    "category": cat,
                    "source": src_tag,
                    "variant": variant_tag,
                }
            )
    assert len(rows) == 300
    # Validate nonblank labels match exact 77-label vocabulary verbatim
    valid_labels = set(load_json(ROOT / "contracts/label_map.json")["id2label"].values())
    for r in rows:
        if r["label"] != "" and r["label"] not in valid_labels:
            raise ValueError(f"Invalid stress label {r['label']!r} on {r['id']}")
    return rows


def main() -> None:
    rows = build_stress_rows()
    out = ROOT / "ml" / "probes" / "messages_stress.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "text", "label", "category", "source", "variant"])
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"STRESS_CSV_OK rows={len(rows)} sha256={sha}")


if __name__ == "__main__":
    main()
