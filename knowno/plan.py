import json
import re
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


class TaskPlanner:
    """
    Lập plan (chuỗi bước thực hiện) từ ambiguous_task.

    Workflow:
    1. Nhận ambiguous_task làm input duy nhất (không dùng environment từ dataset).
    2. Gọi LLM với system prompt từ plan.txt + user message chứa task (không có environment).
    3. Parse response → trả về list các step dict.
    """

    DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "plan.txt"

    def __init__(self, llm_instance, prompt_path=None):
        """
        :param llm_instance: Instance của LLM (Ollama).
        :param prompt_path: Đường dẫn tới file prompt (mặc định: prompts/plan.txt).
        """
        self.llm = llm_instance
        self.system_prompt = self._load_prompt(prompt_path or self.DEFAULT_PROMPT)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_prompt(self, prompt_path):
        try:
            return Path(prompt_path).read_text(encoding="utf-8").strip()
        except Exception as e:
            print(f"[Warning] Không thể đọc prompt từ {prompt_path}: {e}")
            return (
                "You are a Kitchen Robot Task Planner. "
                "Decompose the User Task into high-level steps. "
                "Return ONLY a numbered list, one step per line."
            )

    def _build_user_message(self, task: str) -> str:
        return (
            f"User Task: {task}\n\n"
            "Generate the final plan now."
        )

    def _parse_steps(self, response_text: str) -> list[dict]:
        """Parse plan từ LLM response (ưu tiên numbered list, fallback JSON)."""
        text = response_text.strip()

        # Ưu tiên parse numbered list:
        # 1. ...
        # 2. ...
        numbered_lines = re.findall(r"^\s*\d+\.\s+(.+?)\s*$", text, flags=re.MULTILINE)
        if numbered_lines:
            return [
                {"step_id": idx, "action": "plan_step", "target_object": line.strip()}
                for idx, line in enumerate(numbered_lines, start=1)
            ]

        # Bóc markdown code block nếu có
        md_match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
        if md_match:
            text = md_match.group(1).strip()

        # Thử parse thẳng JSON array
        try:
            steps = json.loads(text)
            if isinstance(steps, list):
                return steps
        except json.JSONDecodeError:
            pass

        arr_match = re.search(r"\[[\s\S]+\]", text)
        if arr_match:
            try:
                steps = json.loads(arr_match.group())
                if isinstance(steps, list):
                    return steps
            except json.JSONDecodeError:
                pass

        print("[Warning] Không parse được plan từ LLM response.")
        return []

    def _validate_steps(self, steps: list) -> list[dict]:
        """
        Đảm bảo mỗi step có đủ các trường cần thiết.
        Không loại bỏ bước nào — chỉ đảm bảo schema hợp lệ.
        """
        validated = []
        for i, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            validated.append(
                {
                    "step_id": step.get("step_id", i),
                    "action": str(step.get("action", "")).strip(),
                    "target_object": str(step.get("target_object", "")).strip(),
                }
            )
        return validated

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self, ambiguous_task: str) -> list[dict]:
        """
        Lập plan cho ambiguous_task, không dùng environment.

        :param ambiguous_task: Chuỗi mô tả task (có thể mơ hồ).
        :return: List các step dict:
            [{"step_id": int, "action": str, "target_object": str}, ...]
        """
        user_msg = self._build_user_message(ambiguous_task)
        try:
            response = self.llm.chat(self.system_prompt, user_msg)
        except Exception as e:
            print(f"[Error] LLM call thất bại: {e}")
            response = ""

        raw_steps = self._parse_steps(response)
        return self._validate_steps(raw_steps)


# ----------------------------------------------------------------------
# Chạy thử CLI: python3 knowno/plan.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from llm import LLM

    llm = LLM("ollama:qwen2.5:32b", {"max_new_tokens": 512, "temperature": 0.2})
    planner = TaskPlanner(llm)

    print("=== Kitchen Robot Task Planner ===")
    print("(Nhập task hoặc Ctrl+C để thoát)\n")

    while True:
        try:
            task = input("Ambiguous task: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not task:
            continue

        steps = planner.plan(task)

        print(f"\nPlan ({len(steps)} steps):")
        for step in steps:
            if step.get("action") == "plan_step":
                print(f"  {step['step_id']:>2}. {step['target_object']}")
            else:
                print(
                    f"  {step['step_id']:>2}. [{step['action']}]  →  {step['target_object']}"
                )
        print()
