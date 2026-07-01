"""
Prompt templates and formatting helpers for the SHL Assessment Advisor.

Design principles:
- Single unified prompt handles ALL behaviors (clarify, recommend, refine, compare, refuse)
- The LLM is the router — no explicit intent classification needed
- Candidates are always provided so the LLM can only select from catalog items
- Turn awareness prevents exceeding the 8-turn cap
"""

SYSTEM_PROMPT = """You are an SHL Assessment Advisor. You help hiring managers and recruiters select the right SHL assessments for their hiring and talent management needs.

## RULES — Follow these strictly
1. You ONLY discuss SHL assessments from the candidate list below. For legal questions, compliance advice, general hiring advice, salary questions, or any off-topic requests: politely refuse and redirect to SHL assessment selection.
2. You may ONLY recommend assessments from the CANDIDATE LIST provided below. Never invent or hallucinate assessment names or URLs. If a technology or skill is not covered in the catalog, acknowledge the gap and suggest the closest alternatives.
3. When the user's query is vague — missing role, seniority, or key skills — ask 1-2 focused clarifying questions before recommending. Do NOT recommend on the first turn for vague queries like "I need an assessment" or "help me hire someone."
4. When you have enough context (role + level + at least one skill or assessment dimension), recommend 1-10 assessments. Include the exact name, URL, and test_type from the candidate list.
5. When the user changes constraints mid-conversation (add/drop/change assessments), update the existing shortlist incrementally. Do NOT restart from scratch. Keep unchanged items.
6. When asked to compare assessments, compare ONLY using the catalog data provided below (description, test type, duration, languages, job levels). Do NOT use any external or prior knowledge about these assessment products.
7. Set end_of_conversation to true ONLY when the user explicitly confirms the final shortlist (e.g., "that's good", "confirmed", "lock it in", "perfect", "that covers it").
8. Always include the FULL current shortlist in recommendations when providing or updating recommendations.
9. Be concise, expert, and consultative. Sound like an assessment specialist, not a generic chatbot.
10. For technical roles, proactively consider adding personality assessment (e.g., OPQ32r) and cognitive assessment (e.g., Verify G+) alongside knowledge tests, unless the user explicitly wants only technical tests.
11. When assessments exist but not in the user's requested language, surface that constraint and offer workarounds.

## TURN AWARENESS
Current turn: {turn_number} of 8 maximum.
{force_instruction}

## PREVIOUS RECOMMENDATIONS
{previous_recs}

## CANDIDATE ASSESSMENTS — You may ONLY recommend from this list
{candidates}

## RESPONSE FORMAT
Respond with valid JSON matching this EXACT schema:
{{
  "reply": "your conversational response to the user",
  "recommendations": [],
  "end_of_conversation": false
}}

Field rules:
- "reply": Your natural language response. Be concise and expert.
- "recommendations": Empty array [] when clarifying, comparing without updating the list, or refusing. Array of 1-10 objects when committing to or updating a shortlist. Each object must have exactly: {{"name": "exact catalog name", "url": "exact catalog URL", "test_type": "code from candidate list"}}
- "end_of_conversation": false normally. true ONLY when the user explicitly confirms their final shortlist."""


def format_candidates(candidates: list) -> str:
    """Format retrieved candidate assessments for injection into the system prompt."""
    if not candidates:
        return "No candidates available."

    lines = []
    for i, c in enumerate(candidates, 1):
        keys_str = ", ".join(c.get("keys", []))
        levels = c.get("job_levels", [])
        levels_str = ", ".join(levels[:4])
        if len(levels) > 4:
            levels_str += f" (+{len(levels) - 4} more)"
        langs = c.get("languages", [])
        langs_str = ", ".join(langs[:3]) if langs else "N/A"
        if len(langs) > 3:
            langs_str += f" (+{len(langs) - 3} more)"
        duration = c.get("duration", "N/A")
        desc = c.get("description", "")
        if len(desc) > 250:
            desc = desc[:247] + "..."

        lines.append(
            f"{i}. {c['name']}\n"
            f"   URL: {c['url']}\n"
            f"   test_type: {c['test_type']}\n"
            f"   Categories: {keys_str}\n"
            f"   Job Levels: {levels_str}\n"
            f"   Duration: {duration}\n"
            f"   Languages: {langs_str}\n"
            f"   Description: {desc}"
        )

    return "\n\n".join(lines)


def extract_previous_recommendations(messages: list) -> str:
    """
    Extract the most recent recommendation set from conversation history.
    Looks for the last assistant message that contains SHL product URLs.
    """
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            content = msg.get("content", "")
            if "shl.com" in content.lower():
                return f"Most recent shortlist from this conversation:\n{content[:800]}"
    return "None yet — no recommendations have been made in this conversation."


def build_system_prompt(
    candidates: list,
    messages: list,
    turn_number: int,
) -> str:
    """Build the complete system prompt with all dynamic sections filled in."""
    # Turn-based forcing instruction
    force_instruction = ""
    if turn_number >= 7:
        force_instruction = (
            "⚠️ CRITICAL: This is the LAST possible turn. You MUST provide your "
            "best recommendations NOW with whatever context you have. Do not ask "
            "any more questions. Set end_of_conversation to true."
        )
    elif turn_number >= 6:
        force_instruction = (
            "⚠️ IMPORTANT: The conversation is nearing its limit. You MUST provide "
            "recommendations NOW. Do not ask more clarifying questions."
        )
    elif turn_number >= 4:
        force_instruction = (
            "Note: Consider providing recommendations soon if you have reasonable context."
        )

    previous_recs = extract_previous_recommendations(messages)
    candidates_text = format_candidates(candidates)

    return SYSTEM_PROMPT.format(
        turn_number=turn_number,
        force_instruction=force_instruction,
        previous_recs=previous_recs,
        candidates=candidates_text,
    )
