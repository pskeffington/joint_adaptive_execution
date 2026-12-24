OPERATOR_REQUEST = "operator_request"
EVIDENCE_UNAVAILABLE = "evidence_unavailable"
DEGRADATION_CONFIRMED = "degradation_confirmed"
UNVALIDATED_EXAMINATION = "unvalidated_examination"
AWAITING_EVIDENCE = "awaiting_evidence"
EXAMINING = "examining"
READY = "ready"


def examination_state(*, judged: int, required: int, minimum: int, elapsed: int, limit: int, unjudged: int, blind_limit: int, stale: bool) -> str:
    if unjudged >= blind_limit:
        return EVIDENCE_UNAVAILABLE
    if judged >= required:
        return READY
    if elapsed < limit:
        return EXAMINING
    if stale:
        return AWAITING_EVIDENCE
    return READY if judged >= minimum else UNVALIDATED_EXAMINATION
