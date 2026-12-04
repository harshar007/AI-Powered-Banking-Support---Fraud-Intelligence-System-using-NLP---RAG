"""Action recommendation engine mapping NLP, risk, and policy signals to next steps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ActionRecommendation:
    """Structured agent action recommendation."""

    primary_action: str
    recommended_actions: list[str]
    escalation_required: bool
    assigned_team: str
    sla_target: str


def recommend_actions(
    query_text: str,
    intent: str,
    risk_level: str,
    sentiment: str,
    tx_fraud_prob: float | None = None,
) -> ActionRecommendation:
    """Determine concrete next operational actions for support agents."""
    lower = query_text.lower()
    escalation_required = risk_level == "High" or sentiment in {"Urgent", "Angry"}

    if intent == "Fraud/Unauthorized":
        if "otp" in lower or "cvv" in lower or "sim swap" in lower or "phishing" in lower:
            return ActionRecommendation(
                primary_action="Suspend account access & escalate to Fraud Risk Team",
                recommended_actions=[
                    "Suspend net/mobile banking access immediately to prevent account takeover.",
                    "Block all active debit/credit cards within 30 minutes (Fraud Policy §4.2).",
                    "Escalate to Fraud Risk Team within 1 hour & log caller/phishing details.",
                    "Advise customer to change PIN/credentials and file a police complaint (FIR) if compromised.",
                ],
                escalation_required=True,
                assigned_team="Fraud Risk & Cyber Security Team",
                sla_target="Immediate block (< 30 mins); team alert < 1 hr",
            )
        if "multiple small" in lower or "skimming" in lower or risk_level == "High":
            return ActionRecommendation(
                primary_action="Block card immediately, raise dispute & escalate",
                recommended_actions=[
                    "Block payment card immediately and dispatch replacement card.",
                    "Raise unauthorized transaction dispute & issue unique complaint reference.",
                    "Initiate chargeback with acquiring bank within 24 hours & issue provisional credit in 10 working days.",
                    "Escalate to Fraud Risk Team; lodge FIR on customer's behalf for skimming/high-value fraud.",
                ],
                escalation_required=True,
                assigned_team="Fraud Operations & Chargeback Desk",
                sla_target="Acknowledge < 1 hr; block < 30 mins; provisional credit <= 10 working days",
            )
        return ActionRecommendation(
            primary_action="Raise merchant/transaction dispute & verify recurring charges",
            recommended_actions=[
                "Verify transaction merchant and check for active recurring subscriptions.",
                "Raise chargeback dispute with acquiring bank within 5 days (Refund Policy §3.2).",
                "Process provisional credit within 10 working days for amounts > ₹1,000.",
                "Provide customer update every 7 days until final resolution (30–45 working days).",
            ],
            escalation_required=escalation_required,
            assigned_team="Dispute Resolution Desk",
            sla_target="Acknowledge < 1 hr; resolution 30–45 working days",
        )

    if intent == "KYC":
        if "frozen" in lower or "restricted" in lower or risk_level in {"High", "Medium"}:
            return ActionRecommendation(
                primary_action="Check OVD/KYC verification queue & escalate if > 48 hours",
                recommended_actions=[
                    "Verify submitted OVD documents (Aadhaar/PAN) in KYC compliance queue.",
                    "Escalate to Compliance Officer for priority unfreeze if pending > 48 hours.",
                    "If name mismatch exists, request gazette notification or court affidavit at branch.",
                    "Confirm account restriction removal (₹10,000 limit) upon verification.",
                ],
                escalation_required=True,
                assigned_team="KYC & AML Compliance Desk",
                sla_target="Verification within 48 hours; name update <= 5 working days",
            )
        if "video" in lower or "v-cip" in lower:
            return ActionRecommendation(
                primary_action="Re-send V-CIP link & share live verification checklist",
                recommended_actions=[
                    "Generate and send a fresh Video-KYC (V-CIP) session link.",
                    "Share V-CIP requirements: stable 4G/WiFi, bright lighting, original Aadhaar/PAN, geolocation enabled.",
                    "Offer physical branch KYC verification as fallback if V-CIP fails repeatedly.",
                ],
                escalation_required=False,
                assigned_team="Digital Onboarding & V-CIP Support",
                sla_target="Immediate link re-issue; completion same day",
            )
        return ActionRecommendation(
            primary_action="Share KYC document checklist & periodic review schedule",
            recommended_actions=[
                "Provide Officially Valid Document (OVD) checklist (Aadhaar mandatory, PAN for > ₹50,000).",
                "Inform customer of risk-based refresh cycle (High: 2 yrs, Medium: 8 yrs, Low: 10 yrs, NRI: 1 yr).",
                "Ensure Aadhaar masking compliance (display last 4 digits only).",
            ],
            escalation_required=False,
            assigned_team="Frontline Customer Support",
            sla_target="First-contact resolution",
        )

    if intent == "Loan":
        if "lost my job" in lower or "pause" in lower or "moratorium" in lower or risk_level == "High":
            return ActionRecommendation(
                primary_action="Initiate EMI moratorium / loan restructuring request",
                recommended_actions=[
                    "Log financial hardship & EMI restructuring request under RBI guidelines.",
                    "Connect customer with assigned Relationship Manager for priority evaluation.",
                    "Request employment separation letter and latest 6-month bank statement.",
                    "Evaluate up to 3-month EMI moratorium option and share revised schedule.",
                ],
                escalation_required=True,
                assigned_team="Retail Credit & Relationship Management",
                sla_target="RM outreach within 24 hours",
            )
        if "rejected" in lower:
            return ActionRecommendation(
                primary_action="Share formal rejection reasons & credit improvement plan",
                recommended_actions=[
                    "Ensure rejection letter with specific reasons is issued within 3 working days (Loan Policy §6.5).",
                    "Advise customer on CIBIL minimum thresholds (Personal: 720, Home/Business: 700, Car: 680).",
                    "Suggest adding a co-applicant, lowering requested amount, or reapplying after 6 months.",
                ],
                escalation_required=False,
                assigned_team="Retail Loan Advisory",
                sla_target="Rejection reason notice <= 3 working days",
            )
        return ActionRecommendation(
            primary_action="Provide loan status, eligibility & document checklist",
            recommended_actions=[
                "Check application milestone and share product SLA (Personal: 3–5 days, Home: 15–21 days).",
                "Share required KYC, income, and collateral/property document checklist.",
                "Confirm foreclosure rules if requested (zero penalty on floating-rate loans per RBI).",
            ],
            escalation_required=False,
            assigned_team="Retail Loan Processing Desk",
            sla_target="Status update immediate; standard SLA per product",
        )

    # Account Access / General
    if "salary" in lower or "neft" in lower or "rtgs" in lower or "upi" in lower:
        return ActionRecommendation(
            primary_action="Trace NEFT/RTGS/UPI settlement & check auto-reversal SLA",
            recommended_actions=[
                "Confirm with customer whether employer payroll batch has been released.",
                "Trace UTR/NEFT reference if debited from sender and not credited by EOD.",
                "Apply RBI auto-reversal SLA (UPI/IMPS: T+1 day; NEFT: 2 hrs; ATM: T+5 days + ₹100/day penalty).",
            ],
            escalation_required=escalation_required,
            assigned_team="Payments & Clearing Operations",
            sla_target="Trace within 4 hours; auto-reversal per RBI T+1/T+5 SLA",
        )

    base_actions = [
        "Verify customer identity without requesting full OTP, PIN, or CVV.",
        "Guide customer through IPIN reset via ATM, IVR helpline, or nearest branch with ID proof.",
        "Confirm immediate restoration of net/mobile banking access after credential reset.",
    ]
    if tx_fraud_prob is not None and tx_fraud_prob >= 0.7:
        base_actions.insert(0, "Review flagged account transaction with Fraud Operations before unlocking.")
        escalation_required = True

    return ActionRecommendation(
        primary_action="Guide customer through secure credential / IPIN reset",
        recommended_actions=base_actions,
        escalation_required=escalation_required,
        assigned_team="Digital Banking Support",
        sla_target="Immediate self-service or < 15 min helpline resolution",
    )
