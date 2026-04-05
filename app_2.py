import sys
sys.dont_write_bytecode = True

import re
import html as _html
import base64
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from llm import LLM
from knowno.pipeline import EntityExtractor, TaskHandler, ResponseGenerator
from knowno.embedding import EnvironmentMatcher, EmbeddingSelector
from knowno.classify import AmbiguityClassifier
from knowno.plan import TaskPlanner
from memory.session_store import SessionStore

# ── Constants ─────────────────────────────────────────────────────────────────
DATASET_PATH = Path(__file__).parent / "ambik_dataset" / "ambik_test_900.csv"
GREETING  = "hey, robot kitchen"
FAREWELL  = "thank you, robot kitchen"
BOT_NAME  = "Robot Kitchen"

# Step status constants
STATUS_PENDING   = "pending"
STATUS_RUNNING   = "running"
STATUS_DONE      = "done"
STATUS_AMBIGUOUS = "ambiguous"


def _img_b64(path: Path) -> str:
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:
        return ""


ROBOT_AVATAR_B64 = _img_b64(Path(__file__).with_name("robot.png"))
USER_AVATAR_B64  = _img_b64(Path(__file__).with_name("user.png"))

# ── Page config ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    st.set_page_config(
        page_title="Robot Kitchen – Autonomous Flow",
        page_icon="🤖",
        layout="wide",
    )

    # ── CSS ──────────────────────────────────────────────────────────────────
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* ── Page background ─────────────────────────────────────────── */
.stApp {
  background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
  min-height: 100vh;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 1rem !important;
  max-width: 1400px !important;
}

/* ── Hide Streamlit default chat message ─────────────────────── */
[data-testid="stChatMessage"] { display: none !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border: none !important;
  background: transparent !important;
}

/* ── Panel card ──────────────────────────────────────────────── */
.panel-card {
  background: rgba(255,255,255,0.05);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 20px;
  overflow: hidden;
  height: 100%;
}

/* ── Panel header ────────────────────────────────────────────── */
.panel-header {
  background: linear-gradient(90deg, #7c3aed, #4f46e5);
  padding: 14px 20px;
  display: flex;
  align-items: center;
  gap: 12px;
}
.panel-header-title {
  color: #fff;
  font-weight: 700;
  font-size: 15px;
  letter-spacing: 0.3px;
}
.panel-header-sub {
  color: rgba(255,255,255,0.70);
  font-size: 12px;
  margin-top: 1px;
}
.bot-avatar-hdr {
  width: 36px; height: 36px;
  border-radius: 50%;
  overflow: hidden;
  background: rgba(255,255,255,0.15);
  flex-shrink: 0;
}

/* ── Chat area ───────────────────────────────────────────────── */
.chat-area {
  padding: 16px 14px 8px;
  height: 920px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

/* scrollbar */
.chat-area::-webkit-scrollbar { width: 4px; }
.chat-area::-webkit-scrollbar-track { background: transparent; }
.chat-area::-webkit-scrollbar-thumb { background: rgba(124,58,237,0.4); border-radius: 4px; }

/* Bot bubble */
.bot-row { display: flex; align-items: flex-start; gap: 10px; margin: 8px 0 4px; }
.bot-icon {
  width: 34px; height: 34px; flex-shrink: 0;
  background: linear-gradient(135deg,#7c3aed,#4f46e5);
  border-radius: 50%; overflow: hidden;
  display: flex; align-items: center; justify-content: center;
}
.bot-body { display: flex; flex-direction: column; max-width: 76%; }
.bot-label { font-size: 11px; color: rgba(255,255,255,0.45); margin-bottom: 4px; font-weight: 500; }
.bot-bubble {
  background: rgba(255,255,255,0.10);
  color: #f1f5f9;
  padding: 10px 14px;
  border-radius: 4px 18px 18px 18px;
  font-size: 14px; line-height: 1.55;
  word-break: break-word;
  border: 1px solid rgba(255,255,255,0.08);
}

/* User bubble */
.user-row { display: flex; justify-content: flex-end; align-items: flex-end; gap: 8px; margin: 8px 0; }
.user-bubble {
  background: linear-gradient(135deg,#7c3aed,#4f46e5);
  color: #ffffff;
  padding: 10px 16px;
  border-radius: 18px 18px 4px 18px;
  font-size: 14px; line-height: 1.55;
  max-width: 76%;
  word-break: break-word;
  box-shadow: 0 4px 15px rgba(124,58,237,0.35);
}
.user-icon {
  width: 30px; height: 30px; border-radius: 50%;
  overflow: hidden; flex-shrink: 0;
  background: rgba(255,255,255,0.15);
}

/* ── Tracker panel ────────────────────────────────────────────── */
.tracker-body {
  padding: 16px;
  height: 820px;
  overflow-y: auto;
}
.tracker-body::-webkit-scrollbar { width: 4px; }
.tracker-body::-webkit-scrollbar-thumb { background: rgba(124,58,237,0.4); border-radius: 4px; }

/* Environment section */
.env-section { margin-bottom: 18px; }
.section-title {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: rgba(255,255,255,0.45);
  margin-bottom: 8px;
  font-weight: 600;
}
.env-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.env-chip {
  background: rgba(99,102,241,0.18);
  border: 1px solid rgba(99,102,241,0.35);
  color: #a5b4fc;
  padding: 3px 10px;
  border-radius: 20px;
  font-size: 12px;
}

/* Plan steps */
.plan-section { }
.plan-step {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 12px;
  margin-bottom: 8px;
  border: 1px solid transparent;
  transition: all 0.3s ease;
}
/* pending */
.step-pending {
  background: rgba(255,255,255,0.04);
  border-color: rgba(255,255,255,0.07);
}
/* running */
.step-running {
  background: rgba(99,102,241,0.12);
  border-color: rgba(99,102,241,0.35);
  animation: pulse-glow 1.5s ease-in-out infinite;
}
@keyframes pulse-glow {
  0%,100% { box-shadow: 0 0 0 0 rgba(99,102,241,0.0); }
  50%      { box-shadow: 0 0 0 4px rgba(99,102,241,0.2); }
}
/* done */
.step-done {
  background: rgba(16,185,129,0.08);
  border-color: rgba(16,185,129,0.25);
}
/* ambiguous / paused */
.step-ambiguous {
  background: rgba(245,158,11,0.10);
  border-color: rgba(245,158,11,0.35);
  animation: pulse-warn 1.5s ease-in-out infinite;
}
@keyframes pulse-warn {
  0%,100% { box-shadow: 0 0 0 0 rgba(245,158,11,0.0); }
  50%      { box-shadow: 0 0 0 4px rgba(245,158,11,0.18); }
}

.step-icon { font-size: 17px; margin-top: 1px; flex-shrink: 0; line-height: 1; }
.step-content { flex: 1; }
.step-id {
  font-size: 10px;
  color: rgba(255,255,255,0.35);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  margin-bottom: 2px;
}
.step-text {
  font-size: 13px;
  color: #e2e8f0;
  line-height: 1.4;
}
.step-text-done { color: rgba(255,255,255,0.55); text-decoration: line-through; }
.step-badge {
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 10px;
  font-weight: 600;
  white-space: nowrap;
  margin-top: 4px;
  display: inline-block;
}
.badge-done     { background: rgba(16,185,129,0.2);  color: #6ee7b7; }
.badge-paused   { background: rgba(245,158,11,0.2);  color: #fcd34d; }
.badge-running  { background: rgba(99,102,241,0.25); color: #a5b4fc; }

/* ── Input area ───────────────────────────────────────────────── */
.stChatInputContainer {
  background: rgba(255,255,255,0.05) !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  border-radius: 14px !important;
  padding: 2px 4px !important;
  margin-top: 10px !important;
}
.stChatInputContainer textarea {
  background: transparent !important;
  color: #f1f5f9 !important;
  -webkit-text-fill-color: #f1f5f9 !important;
  font-size: 14px !important;
  border: none !important;
}
.stChatInputContainer textarea::placeholder { color: rgba(255,255,255,0.35) !important; }

/* ── Buttons ──────────────────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(135deg,#7c3aed,#4f46e5) !important;
  border: none !important;
  color: #fff !important;
  -webkit-text-fill-color: #fff !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Quick-reply pills */
.quick-reply-row .stButton > button {
  background: transparent !important;
  border: 1.5px solid rgba(124,58,237,0.7) !important;
  color: #a78bfa !important;
  -webkit-text-fill-color: #a78bfa !important;
  border-radius: 20px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}
.quick-reply-row .stButton > button:hover {
  background: rgba(124,58,237,0.15) !important;
}

/* ── Divider ──────────────────────────────────────────────────── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* Status bar */
.status-bar {
  padding: 6px 14px;
  background: rgba(0,0,0,0.2);
  border-top: 1px solid rgba(255,255,255,0.06);
  display: flex; align-items: center; gap: 8px;
}
.status-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: #10b981;
}
.status-dot-busy { background: #f59e0b; animation: blink 1s ease-in-out infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
.status-text { font-size: 11px; color: rgba(255,255,255,0.5); }

/* No plan placeholder */
.no-plan {
  text-align: center;
  color: rgba(255,255,255,0.25);
  font-size: 13px;
  margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

    # ── Pipeline (cached) ─────────────────────────────────────────────────────
    @st.cache_resource
    def load_pipeline():
        llm         = LLM("ollama:qwen2.5:32b",          {"max_new_tokens": 512, "temperature": 0.2})
        embed_model = LLM("ollama:mxbai-embed-large:latest", {})
        planner     = TaskPlanner(llm)
        extractor   = EntityExtractor(llm)
        env_matcher = EnvironmentMatcher(DATASET_PATH)
        emb_sel     = EmbeddingSelector(embed_model)
        classifier  = AmbiguityClassifier(llm)
        responder   = ResponseGenerator(llm)
        handler     = TaskHandler(extractor, env_matcher, emb_sel, classifier)
        return planner, handler, responder

    planner, handler, responder = load_pipeline()

    # ── Session state ─────────────────────────────────────────────────────────
    def init_state():
        defaults = {
            "stage":                "idle",          # idle | awaiting_task | planning | executing | clarifying | done
            "session_id":           None,
            "task":                 None,
            "messages":             [],              # chat messages
            "session_store":        None,
            "conversation_history": [],
            "pending_input":        None,
            "last_viable_objects":  [],
            # Autonomous plan execution
            "plan_steps":           [],              # list of {step_id, action, target_object, status, resolved_text}
            "step_index":           0,               # current step being executed
            "clarification_pending": False,
            "pending_step":         None,
            "pending_entities":     None,
            "pending_top_objects":  None,
            "environment":          [],
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    init_state()
    if st.session_state.session_store is None:
        st.session_state.session_store = SessionStore()

    def add_message(role: str, content: str):
        st.session_state.messages.append({"role": role, "content": content})

    # ── HTML helpers ──────────────────────────────────────────────────────────
    def _md(text: str) -> str:
        text = _html.escape(text)
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        text = re.sub(r'\*(.+?)\*',     r'<em>\1</em>', text)
        text = re.sub(r'`([^`]+)`',
            r'<code style="background:rgba(255,255,255,0.1);padding:1px 5px;border-radius:3px;">\1</code>', text)
        text = text.replace('\n', '<br>')
        return text

    def bot_html(text: str) -> str:
        return f"""
<div class="bot-row">
  <div class="bot-icon">
    <img src="data:image/png;base64,{ROBOT_AVATAR_B64}" style="width:100%;height:100%;object-fit:cover;display:block;" />
  </div>
  <div class="bot-body">
    <div class="bot-label">{BOT_NAME}</div>
    <div class="bot-bubble">{_md(text)}</div>
  </div>
</div>"""

    def user_html(text: str) -> str:
        return f"""
<div class="user-row">
  <div class="user-bubble">{_md(text)}</div>
  <div class="user-icon">
    <img src="data:image/png;base64,{USER_AVATAR_B64}" style="width:100%;height:100%;object-fit:cover;display:block;" />
  </div>
</div>"""

    def render_chat_html(include_thinking: bool = False) -> str:
        parts = []
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                parts.append(user_html(msg["content"]))
            else:
                parts.append(bot_html(msg["content"]))
        if include_thinking:
            parts.append(bot_html("⏳ Thinking..."))
        inner = "\n".join(parts)
        return f"""
<div class="chat-area" id="chat-scroll">{inner}</div>
<script>
(function(){{
  var d = document.getElementById('chat-scroll');
  if (d) d.scrollTop = d.scrollHeight;
}})();
</script>"""

    # ── Plan Tracker HTML ─────────────────────────────────────────────────────
    def step_icon(status: str) -> str:
        return {
            STATUS_PENDING:   "⏳",
            STATUS_RUNNING:   "🔄",
            STATUS_DONE:      "✅",
            STATUS_AMBIGUOUS: "⚠️",
        }.get(status, "⏳")

    def step_css_class(status: str) -> str:
        return {
            STATUS_PENDING:   "step-pending",
            STATUS_RUNNING:   "step-running",
            STATUS_DONE:      "step-done",
            STATUS_AMBIGUOUS: "step-ambiguous",
        }.get(status, "step-pending")

    def render_plan_tracker() -> str:
        steps      = st.session_state.plan_steps
        env_items  = st.session_state.environment

        # Environment chips
        if env_items:
            chips_html = "".join(f'<span class="env-chip">{_html.escape(o)}</span>' for o in env_items)
            env_html = f"""
<div class="env-section">
  <div class="section-title">🌍 Environment</div>
  <div class="env-chips">{chips_html}</div>
</div>
<hr>"""
        else:
            env_html = ""

        # Plan steps
        if not steps:
            plan_html = '<div class="no-plan">No plan generated yet.<br>Assign a task to begin.</div>'
        else:
            rows = []
            for s in steps:
                status    = s.get("status", STATUS_PENDING)
                css       = step_css_class(status)
                icon      = step_icon(status)
                text      = _html.escape(s.get("resolved_text") or s.get("target_object", ""))
                text_cls  = "step-text-done" if status == STATUS_DONE else "step-text"
                badge_map = {
                    STATUS_DONE:      '<span class="step-badge badge-done">Completed</span>',
                    STATUS_AMBIGUOUS: '<span class="step-badge badge-paused">Paused</span>',
                    STATUS_RUNNING:   '<span class="step-badge badge-running">Processing…</span>',
                    STATUS_PENDING:   "",
                }
                badge = badge_map.get(status, "")
                rows.append(f"""
<div class="plan-step {css}">
  <div class="step-icon">{icon}</div>
  <div class="step-content">
    <div class="step-id">Step {s['step_id']}</div>
    <div class="{text_cls}">{text}</div>
    {badge}
  </div>
</div>""")
            plan_html = f"""
<div class="plan-section">
  <div class="section-title">📋 Current Plan</div>
  {''.join(rows)}
</div>"""

        # Status bar
        stage = st.session_state.stage
        status_map = {
            "idle":          ("Online", False),
            "awaiting_task": ("Ready — awaiting task", False),
            "planning":      ("Generating plan…", True),
            "executing":     ("Executing plan…", True),
            "clarifying":    ("Waiting for clarification", True),
            "done":          ("All tasks completed ✓", False),
        }
        status_label, busy = status_map.get(stage, ("Online", False))
        dot_cls = "status-dot-busy" if busy else "status-dot"

        return f"""
<div class="tracker-body">
  {env_html}
  {plan_html}
</div>
<div class="status-bar">
  <div class="{dot_cls}"></div>
  <div class="status-text">{_html.escape(status_label)}</div>
</div>"""

    # ── Core: execute next plan step ──────────────────────────────────────────
    def execute_next_step():
        """
        Process one step from the plan:
        - Classify it.
        - If Ambiguous → pause, ask user.
        - If Unambiguous → mark done, move to next.
        Returns True when there are more steps to process automatically, False otherwise.
        """
        steps = st.session_state.plan_steps
        idx   = st.session_state.step_index

        if idx >= len(steps):
            # All done
            st.session_state.stage = "done"
            add_message("assistant", "🎉 All tasks have been completed successfully! What's next?")
            return False

        step = steps[idx]
        step_query = step.get("target_object") or step.get("action", f"step {step['step_id']}")

        # Mark running
        st.session_state.plan_steps[idx]["status"] = STATUS_RUNNING

        result = handler.handle_step(step_query, history=st.session_state.conversation_history)

        entities = result.get("entities", {})
        actions  = entities.get("actions", []) if isinstance(entities, dict) else []
        cls      = result.get("classification")

        if cls and cls.get("status") == "Ambiguous":
            # ── PAUSED ──
            st.session_state.plan_steps[idx]["status"] = STATUS_AMBIGUOUS
            st.session_state.stage = "clarifying"

            viable = cls.get("viable_objects", [])
            action_str    = ", ".join(actions) if actions else ""
            robot_response = responder.generate(
                step_query, cls, action_str,
                history=st.session_state.conversation_history,
            )
            add_message("assistant", robot_response)

            st.session_state.clarification_pending = True
            st.session_state.pending_step        = step_query
            st.session_state.pending_entities    = entities
            st.session_state.pending_top_objects = result.get("top_objects", [])
            st.session_state.last_viable_objects = viable

            st.session_state.conversation_history.append(
                {"user_message": step_query, "robot_message": robot_response}
            )
            st.session_state.conversation_history = st.session_state.conversation_history[-3:]
            return False  # wait for user

        else:
            # ── DONE ──
            st.session_state.plan_steps[idx]["status"] = STATUS_DONE
            action_str     = ", ".join(actions) if actions else ""
            robot_response = ""
            if cls:
                robot_response = responder.generate(
                    step_query, cls, action_str,
                    history=st.session_state.conversation_history,
                )
            st.session_state.conversation_history.append(
                {"user_message": step_query, "robot_message": robot_response or f"Completed: {step_query}"}
            )
            st.session_state.conversation_history = st.session_state.conversation_history[-3:]
            st.session_state.step_index += 1

            # Automatically continue to next step
            return True

    # ── Process pending user input ────────────────────────────────────────────
    def process_pending():
        user_input = st.session_state.pending_input
        stage      = st.session_state.stage
        store      = st.session_state.session_store

        # ── IDLE: wait for greeting ──────────────────────────────────────────
        if stage == "idle":
            if user_input.strip().lower() == GREETING:
                st.session_state.session_id = store.new_session_id()
                st.session_state.stage      = "awaiting_task"
                add_message("assistant",
                    f"👋 Hi! I'm **{BOT_NAME}**.\n\nPlease assign me a task and I will automatically generate a plan and execute it step by step.")
            else:
                add_message("assistant", f'Please say **"{GREETING}"** to begin.')

        # ── AWAITING TASK ────────────────────────────────────────────────────
        elif stage == "awaiting_task":
            task = user_input.strip()
            st.session_state.task  = task
            st.session_state.stage = "planning"

            # Inform user
            add_message("assistant",
                f"Got it! I'm analyzing the task and generating a plan… ⏳")

            # start_task: finds environment for classify stage
            handler.start_task(task)
            st.session_state.environment = handler.environment or []

            # Generate plan steps via TaskPlanner (no env)
            raw_steps = planner.plan(task)
            plan_steps = [
                {
                    "step_id":       s["step_id"],
                    "action":        s.get("action", ""),
                    "target_object": s.get("target_object", ""),
                    "status":        STATUS_PENDING,
                    "resolved_text": None,   # filled after clarification
                }
                for s in raw_steps
            ]
            st.session_state.plan_steps  = plan_steps
            st.session_state.step_index  = 0
            st.session_state.stage       = "executing"

            store.save_session({
                "session_id":  st.session_state.session_id,
                "task":        task,
                "environment": st.session_state.environment,
                "history":     [],
            })

            # Compose plan description for chat
            if plan_steps:
                plan_lines = "\n".join(
                    f"⏳ Step {s['step_id']}: {s['target_object']}" for s in plan_steps
                )
                add_message("assistant",
                    f"I have analyzed the environment and generated the following plan:\n\n{plan_lines}")
            else:
                add_message("assistant", "⚠️ I could not generate a plan for this task. Please try again.")
                st.session_state.stage = "awaiting_task"

        # ── CLARIFYING: user answered the ambiguity question ─────────────────
        elif stage == "clarifying":
            if not st.session_state.clarification_pending:
                return

            result = handler.clarify_step(
                user_input,
                st.session_state.pending_step,
                st.session_state.pending_entities,
                st.session_state.pending_top_objects,
                history=st.session_state.conversation_history,
            )

            st.session_state.clarification_pending = False
            st.session_state.last_viable_objects   = []

            idx  = st.session_state.step_index
            cls  = result.get("classification")
            entities = result.get("entities", {})
            actions  = entities.get("actions", []) if isinstance(entities, dict) else []

            if cls and cls.get("status") == "Ambiguous":
                # Still ambiguous → remain paused, ask again
                viable = cls.get("viable_objects", [])
                action_str     = ", ".join(actions)
                robot_response = responder.generate(
                    st.session_state.pending_step, cls, action_str,
                    history=st.session_state.conversation_history,
                )
                add_message("assistant", robot_response)
                st.session_state.clarification_pending = True
                st.session_state.last_viable_objects   = viable
                st.session_state.conversation_history.append(
                    {"user_message": user_input, "robot_message": robot_response}
                )
                st.session_state.conversation_history = st.session_state.conversation_history[-3:]
            else:
                # Resolved → mark step done with clarified text
                resolved = f"{st.session_state.plan_steps[idx]['target_object']} [using: {user_input}]"
                st.session_state.plan_steps[idx]["status"]        = STATUS_DONE
                st.session_state.plan_steps[idx]["resolved_text"] = resolved

                # Release clarification state
                st.session_state.pending_step        = None
                st.session_state.pending_entities    = None
                st.session_state.pending_top_objects = None

                action_str     = ", ".join(actions) if actions else ""
                robot_response = ""
                if cls:
                    robot_response = responder.generate(
                        resolved, cls, action_str,
                        history=st.session_state.conversation_history,
                    )
                add_message("assistant", robot_response or f"Understood. Proceeding with: **{user_input}**.")
                st.session_state.conversation_history.append(
                    {"user_message": user_input, "robot_message": robot_response or resolved}
                )
                st.session_state.conversation_history = st.session_state.conversation_history[-3:]
                st.session_state.step_index += 1
                st.session_state.stage = "executing"

        st.session_state.pending_input = None

    # ── Auto-execute loop (runs after re-render triggered by execute flag) ────
    def run_execution_loop():
        """Called when stage == 'executing'. Runs steps until pause or done."""
        iteration_limit = 20   # safety cap
        for _ in range(iteration_limit):
            if st.session_state.stage != "executing":
                break
            if st.session_state.step_index >= len(st.session_state.plan_steps):
                st.session_state.stage = "done"
                add_message("assistant", "🎉 All tasks have been completed successfully! What's next?")
                break
            should_continue = execute_next_step()
            if not should_continue:
                break

    # ── Layout: 2 columns ─────────────────────────────────────────────────────
    col_chat, col_tracker = st.columns([1.0, 0.85], gap="large")

    # ════════════════════════════════════════════════════════
    # LEFT COLUMN – Chat Interface
    # ════════════════════════════════════════════════════════
    with col_chat:
        # Header
        st.markdown(f"""
<div class="panel-card" style="border-radius:20px 20px 0 0; overflow:hidden;">
  <div class="panel-header">
    <div class="bot-avatar-hdr">
      <img src="data:image/png;base64,{ROBOT_AVATAR_B64}" style="width:100%;height:100%;object-fit:cover;display:block;" />
    </div>
    <div>
      <div class="panel-header-title">{BOT_NAME}</div>
      <div class="panel-header-sub">🟢 Online — Autonomous Mode</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

        # ── State machine step: process input → rendering ──────────────────
        if st.session_state.pending_input is not None:
            # Show thinking bubble while processing
            st.markdown(render_chat_html(include_thinking=True), unsafe_allow_html=True)
            process_pending()
            # If we just entered executing stage, run the loop
            if st.session_state.stage == "executing":
                run_execution_loop()
            st.rerun()
        elif st.session_state.stage == "executing":
            # Triggered by plan generation — kick off execution
            st.markdown(render_chat_html(include_thinking=True), unsafe_allow_html=True)
            run_execution_loop()
            st.rerun()
        else:
            st.markdown(render_chat_html(include_thinking=False), unsafe_allow_html=True)

        # Quick-reply pills for ambiguous options
        viable = st.session_state.last_viable_objects
        if viable and st.session_state.clarification_pending:
            st.markdown('<div class="quick-reply-row">', unsafe_allow_html=True)
            cols = st.columns(len(viable))
            for i, obj in enumerate(viable):
                with cols[i]:
                    if st.button(obj, key=f"vobj_{i}", use_container_width=True):
                        add_message("user", obj)
                        st.session_state.pending_input        = obj
                        st.session_state.last_viable_objects  = []
                        st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Chat input
        stage = st.session_state.stage
        if stage != "done":
            placeholder = {
                "idle":          f'Say "{GREETING}"…',
                "awaiting_task": "Describe your task…",
                "planning":      "Generating plan…",
                "executing":     "Executing…",
                "clarifying":    "Your answer…",
            }.get(stage, "")
            disabled = stage in ("planning", "executing")
            if not disabled:
                if user_input := st.chat_input(placeholder):
                    add_message("user", user_input)
                    st.session_state.pending_input       = user_input
                    st.session_state.last_viable_objects = []
                    st.rerun()
            else:
                st.chat_input(placeholder, disabled=True)
        else:
            if st.button("🔄 Start New Session", use_container_width=True):
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()

        if st.session_state.session_id:
            st.caption(f"Session: `{st.session_state.session_id}`")

    # ════════════════════════════════════════════════════════
    # RIGHT COLUMN – Robot State / Plan Tracker
    # ════════════════════════════════════════════════════════
    with col_tracker:
        st.markdown(f"""
<div class="panel-card" style="border-radius:20px 20px 0 0; overflow:hidden;">
  <div class="panel-header">
    <div style="font-size:22px;">🧠</div>
    <div>
      <div class="panel-header-title">Robot State</div>
      <div class="panel-header-sub">Environment · Plan Tracker</div>
    </div>
  </div>
  {render_plan_tracker()}
</div>""", unsafe_allow_html=True)

        # Reset button (small, bottom)
        st.markdown("")
        if st.button("↻  Reset", key="btn_reset"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
