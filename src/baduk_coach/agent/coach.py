"""Multi-turn interactive BadukCoachAgent orchestrating Tool-Calling, VLM images, and Verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from baduk_coach.coords import extract_gtp_coords
from baduk_coach.core.board import GoBoard
from baduk_coach.tools.schemas import TOOLS_SCHEMA
from baduk_coach.tools.toolkit import BadukToolkit, ToolInvocationRecord
from baduk_coach.verifier.checker import HallucinationVerifier, VerificationResult

from .llm_backends import LLMBackend
from .prompts import SYSTEM_PROMPT_KO, build_textbook_system_prompt


@dataclass
class AgentTurnResult:
    answer: str
    tool_calls: list[dict[str, Any]]
    rendered_images: list[str]
    verification: VerificationResult
    messages_delta: list[dict[str, Any]] = field(default_factory=list)
    diagrams: list[dict[str, Any]] = field(default_factory=list)
    textbook_principles: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrajectoryRecord:
    """Complete multi-turn trajectory suitable for SFT/DPO export."""

    board_query_base: dict[str, Any]
    messages: list[dict[str, Any]]
    rendered_images: list[str]
    verifications: list[dict[str, Any]]
    all_passed: bool

    def to_sharegpt_dict(self) -> dict[str, Any]:
        return {
            "board": self.board_query_base,
            "tools": TOOLS_SCHEMA,
            "messages": self.messages,
            "images": self.rendered_images,
            "verifications": self.verifications,
            "all_passed": self.all_passed,
        }


class BadukCoachAgent:
    """Interactive multi-turn Go QA agent with active tool verification and anti-hallucination retry."""

    def __init__(
        self,
        board: GoBoard,
        toolkit: BadukToolkit,
        backend: LLMBackend,
        verifier: HallucinationVerifier | None = None,
        system_prompt: str | None = None,
        skill_level: str = "중급",
        max_tool_steps: int = 6,
        auto_retry_on_hallucination: bool = True,
    ) -> None:
        self.board = board
        self.toolkit = toolkit
        self.backend = backend
        self.verifier = verifier or HallucinationVerifier()
        self.skill_level = skill_level
        self.system_prompt = system_prompt if system_prompt is not None else build_textbook_system_prompt(skill_level)
        self.max_tool_steps = max_tool_steps
        self.auto_retry_on_hallucination = auto_retry_on_hallucination
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        self.turn_context: dict[str, Any] = {
            "last_coords": [],
            "last_weak_anchor": None,
            "skill_level": skill_level,
        }
        self.verifications: list[dict[str, Any]] = []
        self.rendered_images: list[str] = []

    def ask(self, user_question: str) -> AgentTurnResult:
        """Ask a free-form or follow-up question and run active tool verification."""
        self.toolkit.reset_trace()
        start_idx = len(self.messages)

        user_coords, _ = extract_gtp_coords(user_question, self.board.size)
        if user_coords:
            self.turn_context["last_coords"] = user_coords

        user_msg: dict[str, Any] = {"role": "user", "content": user_question}
        self.messages.append(user_msg)

        turn_tool_calls: list[dict[str, Any]] = []
        turn_images: list[str] = []
        turn_diagrams: list[dict[str, Any]] = []
        turn_principles: list[dict[str, Any]] = []
        final_answer = ""
        retried_once = False

        for _ in range(self.max_tool_steps):
            resp = self.backend.generate(
                messages=self.messages,
                tools=TOOLS_SCHEMA,
                board=self.board,
                turn_context=self.turn_context,
            )

            if resp.tool_calls:
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or "",
                        "tool_calls": resp.tool_calls,
                    }
                )
                pending_images: list[str] = []
                for tc in resp.tool_calls:
                    fn = tc.get("function", {})
                    t_name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        t_out = self.toolkit.dispatch(t_name, raw_args)
                    except Exception as exc:
                        t_out = {"error": str(exc), "tool": t_name}

                    turn_tool_calls.append({"name": t_name, "arguments": raw_args, "result": t_out})
                    self._update_context_from_tool(t_name, t_out)

                    if t_name == "render_board_image" and isinstance(t_out, dict) and t_out.get("image_path"):
                        img_p = str(t_out["image_path"])
                        turn_images.append(img_p)
                        self.rendered_images.append(img_p)
                        pending_images.append(img_p)
                    elif t_name == "build_textbook_diagrams" and isinstance(t_out, dict):
                        sheet_p = t_out.get("sheet_image_path")
                        if sheet_p:
                            pending_images.append(str(sheet_p))
                        for d in t_out.get("diagrams") or []:
                            turn_diagrams.append(d)
                            if d.get("image_path"):
                                img_p = str(d["image_path"])
                                turn_images.append(img_p)
                                self.rendered_images.append(img_p)
                    elif t_name == "retrieve_textbook_principles" and isinstance(t_out, dict):
                        turn_principles = list(t_out.get("principles") or [])

                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{len(turn_tool_calls)}"),
                            "name": t_name,
                            "content": json.dumps(t_out, ensure_ascii=False),
                        }
                    )

                if pending_images:
                    self.messages.append(
                        {
                            "role": "user",
                            "content": "방금 생성한 바둑판/교과서 비교 도면(<1도>~<4도>) 이미지를 함께 참고하여 수읽기 근거를 설명해 주세요.",
                            "image_paths": pending_images,
                        }
                    )
                continue

            final_answer = resp.content.strip()
            ver = self.verifier.verify(final_answer, self.board, self.toolkit.trace)
            if not ver.passed and self.auto_retry_on_hallucination and not retried_once:
                retried_once = True
                issue_txt = "; ".join(i.message for i in ver.issues)
                self.messages.append({"role": "assistant", "content": final_answer})
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[시스템 검증 경고] 직전 답변에 다음 팩트/형식 모순이 감지되었습니다: {issue_txt}. "
                            "도구 출력과 정확히 일치하도록 좌표, 활로, 승률, 집 차이, 도면 번호를 수정해 순수 한국어로 다시 답변하세요."
                        ),
                    }
                )
                continue

            self.messages.append({"role": "assistant", "content": final_answer})
            self.verifications.append(ver.to_dict())
            return AgentTurnResult(
                answer=final_answer,
                tool_calls=turn_tool_calls,
                rendered_images=turn_images,
                verification=ver,
                messages_delta=self.messages[start_idx:],
                diagrams=turn_diagrams,
                textbook_principles=turn_principles,
            )

        # Fallback if max_tool_steps exhausted
        ver = self.verifier.verify(final_answer, self.board, self.toolkit.trace)
        self.verifications.append(ver.to_dict())
        return AgentTurnResult(
            answer=final_answer or "도구 호출 단계 상한에 도달했습니다.",
            tool_calls=turn_tool_calls,
            rendered_images=turn_images,
            verification=ver,
            messages_delta=self.messages[start_idx:],
            diagrams=turn_diagrams,
            textbook_principles=turn_principles,
        )

    def _update_context_from_tool(self, tool_name: str, result: dict[str, Any]) -> None:
        if tool_name == "analyze_position":
            wgs = result.get("weak_groups") or []
            if wgs:
                self.turn_context["last_weak_anchor"] = wgs[0].get("anchor")
        elif tool_name == "check_group_vitality" and "group" in result:
            self.turn_context["last_weak_anchor"] = result["group"].get("anchor")

    def export_trajectory(self) -> TrajectoryRecord:
        return TrajectoryRecord(
            board_query_base=self.board.to_katago_query_base(),
            messages=list(self.messages),
            rendered_images=list(self.rendered_images),
            verifications=list(self.verifications),
            all_passed=all(v.get("passed", False) for v in self.verifications) if self.verifications else False,
        )
