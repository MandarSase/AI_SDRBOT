

import json
import logging
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
from datetime import datetime
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    RunContext,
    metrics,
    MetricsCollectedEvent,
)
from livekit.plugins import silero, deepgram, murf, google, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

# -------------------------
# Logging & env
# -------------------------
logger = logging.getLogger("kia_sdr_agent")
logger.setLevel(logging.INFO)
h = logging.StreamHandler()
h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s %(message)s"))
logger.addHandler(h)

load_dotenv(".env.local")

# -------------------------
# Paths & Content Loader
# -------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # backend/
SHARED_DATA = BASE_DIR / "shared-data"
SHARED_DATA.mkdir(parents=True, exist_ok=True)

FAQ_PATH = SHARED_DATA / "kia_faq.json"

def load_company_faq():
    if not FAQ_PATH.exists():
        raise FileNotFoundError(f"Company FAQ not found: {FAQ_PATH}. Please create the JSON file.")
    return json.loads(FAQ_PATH.read_text(encoding="utf-8"))

COMPANY = load_company_faq()

# Lead output directory
LEAD_DIR = BASE_DIR / "src" / "lead_data"
LEAD_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Simple Lead State
# -------------------------
@dataclass
class LeadState:
    name: Optional[str] = None
    company: Optional[str] = None
    email: Optional[str] = None
    role: Optional[str] = None
    use_case: Optional[str] = None
    team_size: Optional[str] = None
    timeline: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "company": self.company,
            "email": self.email,
            "role": self.role,
            "use_case": self.use_case,
            "team_size": self.team_size,
            "timeline": self.timeline,
        }

# -------------------------
# Helpers: FAQ search & extraction
# -------------------------
def simple_faq_search(query: str, faq_list: List[Dict[str, str]]) -> Optional[str]:
    """
    Simple keyword overlap search over FAQ entries. Returns the answer text or None.
    """
    q = (query or "").lower()
    if not q.strip():
        return None

    best = None
    best_score = 0
    q_tokens = set([t for t in re.split(r"\W+", q) if t])
    for item in faq_list:
        text = (item.get("q", "") + " " + item.get("a", "")).lower()
        text_tokens = set([t for t in re.split(r"\W+", text) if t])
        score = len(q_tokens.intersection(text_tokens))
        if score > best_score:
            best_score = score
            best = item
    if best_score >= 1 and best:
        return best.get("a")
    return None

_email_re = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

def extract_email(text: str) -> Optional[str]:
    if not text:
        return None
    m = _email_re.search(text)
    return m.group(0) if m else None

def detect_end_conversation(text: str) -> bool:
    if not text:
        return False
    lower = text.lower()
    end_phrases = ["that's all", "that is all", "thanks", "thank you", "i'm done", "im done", "done", "bye", "goodbye", "end"]
    return any(p in lower for p in end_phrases)

def extract_name_from_text(text: str) -> Optional[str]:
    """
    Best-effort name extraction from short spoken phrases.
    Looks for 'i am X', 'i'm X', 'this is X', 'name is X'
    """
    if not text:
        return None
    patterns = [
        r"(?:i am|i'm|im|this is|name is|my name is)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)",
        r"^([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)$"
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return " ".join([s.capitalize() for s in m.group(1).strip().split()])
    return None

# -------------------------
# Tools (exposed to LLM via @function_tool)
# -------------------------
@function_tool
async def list_products(ctx: RunContext) -> str:
    prods = COMPANY.get("products", {})
    if isinstance(prods, dict):
        lines = [f"{k}: {v}" for k, v in prods.items()]
        return "Products: " + " | ".join(lines)
    if isinstance(prods, list):
        return "Products: " + "; ".join(prods)
    return "No products listed."

@function_tool
async def show_pricing(ctx: RunContext) -> str:
    pricing = COMPANY.get("pricing_summary", {}) or COMPANY.get("pricing", [])
    if not pricing:
        return "No pricing information available."
    if isinstance(pricing, dict):
        lines = [f"{k}: {v}" for k, v in pricing.items()]
        return "Pricing: " + " | ".join(lines)
    lines = []
    for p in pricing:
        plan = p.get("plan") if isinstance(p, dict) else None
        details = p.get("details") if isinstance(p, dict) else str(p)
        if plan:
            lines.append(f"{plan}: {details}")
        else:
            lines.append(details)
    return "Pricing: " + " | ".join(lines)

@function_tool
async def faq_search(ctx: RunContext, question: str) -> str:
    faq = COMPANY.get("faq", [])
    ans = simple_faq_search(question or "", faq)
    if ans:
        return ans
    if any(w in (question or "").lower() for w in ["what", "who", "do you", "pricing", "price", "how", "support", "integrate", "warranty", "test drive"]):
        return COMPANY.get("about", "No description available.")
    return "Sorry, I don't have that detail in the FAQ. I can capture your contact and route this to a specialist."

@function_tool
async def update_lead_field(ctx: RunContext, field: str, value: str) -> str:
    # Ensure userdata has lead_state
    if not hasattr(ctx.userdata, "lead_state") or ctx.userdata.lead_state is None:
        ctx.userdata.lead_state = LeadState()

    ls: LeadState = ctx.userdata.lead_state
    f = (field or "").strip().lower()
    v = (value or "").strip()

    if not f:
        return "Please provide a field name to update."

    if f in ["name"]:
        ls.name = v
    elif f in ["company"]:
        ls.company = v
    elif f in ["email", "e-mail"]:
        ls.email = v
    elif f in ["role", "position"]:
        ls.role = v
    elif f in ["use_case", "use case", "usecase", "need", "purpose"]:
        ls.use_case = v
    elif f in ["team_size", "team size", "team"]:
        ls.team_size = v
    elif f in ["timeline", "when", "timeline (now/soon/later)"]:
        ls.timeline = v
    else:
        return f"Field '{field}' unknown. Known fields: name, company, email, role, use_case, team_size, timeline."

    return f"Saved {f}: {v}"

@function_tool
async def get_lead_summary(ctx: RunContext) -> str:
    ls: LeadState = getattr(ctx.userdata, "lead_state", LeadState())
    d = ls.to_dict()
    parts = [f"{k}: {v}" for k, v in d.items() if v]
    if not parts:
        return "No lead info captured yet."
    return "Lead summary: " + "; ".join(parts)

@function_tool
async def finish_and_save(ctx: RunContext) -> str:
    ls: LeadState = getattr(ctx.userdata, "lead_state", LeadState())
    data = ls.to_dict()
    meta = {
        "captured_at": datetime.utcnow().isoformat() + "Z",
        "company_represented": COMPANY.get("company"),
    }
    out_data = {"lead": data, "meta": meta}
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_path = LEAD_DIR / f"lead_{ts}.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    logger.info("Saved lead to %s", out_path)
    return f"Saved lead to {out_path.name}."

# -------------------------
# Agent Implementation
# -------------------------
class SDRAgent(Agent):
    def __init__(self):
        company_name = COMPANY.get("company", "Kia Motors")
        instr = f"""
You are an SDR (Sales Development Representative) voice assistant for {company_name}.

Primary goals:
- Greet the visitor warmly and ask what brought them here and what they are working on.
- Keep conversation focused on understanding the user's needs and collecting lead fields.
- Use only the provided tools to answer product/pricing/integration questions.
- When you obtain a lead field, call update_lead_field(field, value) so it's stored.
- Tools available: list_products, show_pricing, faq_search, update_lead_field, get_lead_summary, finish_and_save.
- If the user signals the end of the conversation (e.g. 'that's all', 'thanks', 'i'm done', 'bye', 'end'):
    1) Call finish_and_save()
    2) Read a brief summary using get_lead_summary()
    3) Politely close the call.

Tone: Friendly, helpful, concise, slightly proactive with follow-ups.
"""
        super().__init__(instructions=instr,
                         tools=[list_products, show_pricing, faq_search, update_lead_field, get_lead_summary, finish_and_save])

# -------------------------
# Prewarm & Entrypoint
# -------------------------
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    class UD:
        pass

    userdata = UD()
    userdata.lead_state = LeadState()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Promo",
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata.get("vad"),
        userdata=userdata,
        preemptive_generation=True,
    )

    userdata.agent_session = session

    usage_collector = metrics.UsageCollector()
    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info("Usage: %s", usage_collector.get_summary())

    ctx.add_shutdown_callback(log_usage)

    await ctx.connect()
    await session.start(
        agent=SDRAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )

    try:
        greeting = (
            f"Hi! Welcome to {COMPANY.get('company', 'Kia Motors')}. "
            "I'm the sales representative here to help. What brought you to us today and what are you looking to build or buy?"
        )
        await session.say(greeting)
    except Exception:
        logger.debug("session.say failed; agent will prompt when run() starts.")

    try:
        await session.run()
    except Exception as e:
        logger.exception("session.run failed: %s", e)

# -------------------------
# Run as script
# -------------------------
if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
