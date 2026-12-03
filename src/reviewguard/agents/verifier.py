"""从固定快照核对位置，并构造独立验证请求。"""

import json

from pydantic import BaseModel, ConfigDict

from reviewguard.agents.agent_loop import AgentTools
from reviewguard.context.review import ReviewPrompt
from reviewguard.prompts.verification import VERIFIER_INSTRUCTIONS
from reviewguard.schemas.agent import AgentHistory, InstructionMessage
from reviewguard.schemas.model import ToolCall
from reviewguard.schemas.review import (
    Candidate,
    CandidateVerification,
    NonBlankText,
    ReviewSnapshot,
    Verdict,
    VerificationEvidence,
    VerificationRunStatus,
)


class VerifierDecision(BaseModel):
    """独立验证输出，原候选及证据身份由应用持有。"""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    verdict: Verdict
    reason: NonBlankText
    evidence_ids: tuple[NonBlankText, ...]

    def bind(
        self, candidate: Candidate, evidence: tuple[VerificationEvidence, ...]
    ) -> CandidateVerification:
        """将返回的证据 ID 校验到给定候选和快照证据。"""
        return CandidateVerification(
            candidate=candidate,
            status=VerificationRunStatus.COMPLETED,
            verdict=self.verdict,
            reason=self.reason,
            evidence=evidence,
            cited_evidence_ids=self.evidence_ids,
        )


async def extract_evidence(
    tools: AgentTools,
    snapshot: ReviewSnapshot,
    repository_id: str,
    prompt: ReviewPrompt,
    candidate: Candidate,
) -> tuple[VerificationEvidence, ...]:
    """读取候选的固定 Diff 位置，全文和版本均须与快照工具结果一致。"""
    location = candidate.finding.location
    side = location.side.value
    version = snapshot.head if side == "head" else snapshot.base_index
    commit_id = snapshot.base_commit if side == "base" else None
    if version is not None and version.kind == "commit":
        commit_id = version.commit_id
    if commit_id is not None:
        expected_source = {"commit_id": commit_id}
        snapshot_id = commit_id
    else:
        assert version is not None and version.kind != "commit"
        snapshot_id = version.snapshot_id
        expected_source = {"tree_id": snapshot_id}

    nearby_lines = {}
    for line in prompt.included_lines:
        position = line.location.head if side == "head" else line.location.base
        if (
            position is not None
            and position.path == location.path
            and location.start_line - 3 <= position.line <= location.end_line + 3
        ):
            nearby_lines[position.line] = line.text + ("\n" if line.has_newline else "")
    anchor = range(location.start_line, location.end_line + 1)
    if len(anchor) > len(nearby_lines) or any(
        number not in nearby_lines for number in anchor
    ):
        return ()
    start, end = location.start_line, location.end_line
    while start - 1 in nearby_lines:
        start -= 1
    while end + 1 in nearby_lines:
        end += 1
    excerpt_location = location.model_copy(
        update={"start_line": start, "end_line": end}
    )
    excerpt_args = excerpt_location.model_dump(mode="json")
    result = await tools.dispatch(
        ToolCall(
            id=candidate.candidate_id,
            name="read_file",
            arguments=excerpt_args,
        )
    )
    if result.error or result.truncated or not result.content:
        return ()
    try:
        header, *lines = (
            json.loads(line) for line in result.content.split("\n") if line
        )
    except ValueError:
        return ()
    if not isinstance(header, dict) or header.get("snapshot") != expected_source:
        return ()
    if any(header.get(key) != value for key, value in excerpt_args.items()):
        return ()
    if lines != [
        {"line": number, "text": nearby_lines[number]}
        for number in range(start, end + 1)
    ]:
        return ()
    primary = VerificationEvidence(
        evidence_id=f"{candidate.candidate_id}-anchor",
        repository_id=repository_id,
        snapshot_id=snapshot_id,
        location=location,
        snippet="".join(nearby_lines[number] for number in anchor),
    )
    if excerpt_location == location:
        return (primary,)
    context = VerificationEvidence(
        evidence_id=f"{candidate.candidate_id}-context",
        repository_id=repository_id,
        snapshot_id=snapshot_id,
        location=excerpt_location,
        snippet="".join(nearby_lines[number] for number in range(start, end + 1)),
    )
    return primary, context


def verification_history(
    candidate: Candidate,
    evidence: tuple[VerificationEvidence, ...],
    *,
    compact: bool = False,
) -> AgentHistory:
    """构造独立验证输入。紧凑模式保留证据 ID、位置和正文。"""
    excluded = {"repository_id", "snapshot_id"} if compact else None
    return AgentHistory(
        schema_version="1.0",
        messages=(
            InstructionMessage(role="system", content=VERIFIER_INSTRUCTIONS),
            InstructionMessage(
                role="user",
                content=json.dumps(
                    {
                        "candidate": candidate.model_dump(mode="json"),
                        "evidence": [
                            item.model_dump(mode="json", exclude=excluded)
                            for item in evidence
                        ],
                    },
                    ensure_ascii=not compact,
                    separators=(",", ":"),
                ),
            ),
        ),
    )
