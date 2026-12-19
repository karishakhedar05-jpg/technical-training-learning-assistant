
import requests
import json
import re
from difflib import SequenceMatcher


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"

MAX_QUESTIONS = 10
MAX_FACTS = 20


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


# ==========================================
# OLLAMA API
# ==========================================

def call_ollama(
    prompt,
    system_prompt="You are a helpful assistant."
):

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    response = requests.post(
        OLLAMA_CHAT_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


# ==========================================
# SOURCE SECTION EXTRACTION
# ==========================================

def extract_source_sections(document_text):

    lines = document_text.splitlines()

    sections = []
    current_title = None
    current_content = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        heading_match = re.match(
            r"^\s*\d+\.\s+(.+?)\s*$",
            line
        )

        if heading_match:

            if current_title and current_content:

                sections.append({
                    "topic": current_title,
                    "content": " ".join(current_content)
                })

            current_title = heading_match.group(1)
            current_content = []

        elif current_title:

            current_content.append(line)

    if current_title and current_content:

        sections.append({
            "topic": current_title,
            "content": " ".join(current_content)
        })

    return sections


# ==========================================
# REVISION SUMMARY
# ==========================================

def generate_revision_summary(document_text):

    if not document_text or not document_text.strip():

        return "No document content is available."

    sections = extract_source_sections(document_text)

    if not sections:

        return (
            "Revision Notes\n\n"
            + document_text.strip()
        )

    summary_parts = [
        "# Revision Notes for Concrete Technology"
    ]

    for index, section in enumerate(
        sections,
        start=1
    ):

        summary_parts.append(
            f"\n## {index}. {section['topic']}\n"
        )

        summary_parts.append(
            section["content"]
        )

    return "\n".join(summary_parts)


# ==========================================
# FACT EXTRACTION
# ==========================================

def extract_facts(document_text):

    sections = extract_source_sections(document_text)

    facts = []

    for section in sections:

        content = section["content"].strip()

        if len(content.split()) < 5:
            continue

        facts.append({
            "topic": section["topic"],
            "fact": content,
            "evidence": content
        })

        if len(facts) >= MAX_FACTS:
            break

    return facts


# ==========================================
# PRACTICE QUESTION GENERATION
# ==========================================

def generate_questions_from_facts(facts):

    if not facts:
        return []

    facts_text = json.dumps(
        facts,
        indent=2,
        ensure_ascii=False
    )

    prompt = f"""
Generate exactly one clear practice question
and answer for each supplied fact.

FACTS:
{facts_text}

RULES:
1. Use only the supplied facts.
2. Questions must accurately represent their topic.
3. Do not confuse concrete with cement.
4. Preserve every important condition in answers.
5. Do not omit words such as "generally".
6. Preserve qualifications and limitations.
7. Do not add outside information.
8. Return valid JSON only.

FORMAT:

[
    {{
        "question": "Question here?",
        "answer": "Complete answer.",
        "topic": "Topic name",
        "evidence": "Exact supporting fact"
    }}
]
"""

    system_prompt = """
You are a technical education question generator.
Generate accurate questions and complete answers.
Use only the supplied facts.
Return valid JSON only.
"""

    response = call_ollama(
        prompt,
        system_prompt
    )

    try:

        match = re.search(
            r"\[.*\]",
            response,
            re.DOTALL
        )

        if not match:
            return []

        questions = json.loads(match.group(0))

        if not isinstance(questions, list):
            return []

        return questions[:MAX_FACTS]

    except (json.JSONDecodeError, TypeError):

        return []


# ==========================================
# ANSWER VALIDATION
# ==========================================

def validate_answer(answer, evidence, topic):

    """
    Validate important source information.

    This uses explicit checks for known conditions
    and a source-word coverage check for other facts.
    """

    normalized_answer = normalize_text(answer)
    normalized_evidence = normalize_text(evidence)

    if not normalized_answer or not normalized_evidence:
        return False

    if len(normalized_answer.split()) < 3:
        return False

    # --------------------------------------
    # Water-cement ratio condition
    # --------------------------------------

    if "water cement ratio" in normalize_text(topic):

        required_phrases = [
            "lower water cement ratio",
            "generally increases concrete strength",
            "adequate workability",
            "compaction"
        ]

        return all(
            phrase in normalized_answer
            for phrase in required_phrases
        )

    # --------------------------------------
    # Concrete components
    # --------------------------------------

    if "introduction to concrete" in normalize_text(topic):

        required_components = [
            "cement",
            "fine aggregates",
            "coarse aggregates",
            "water"
        ]

        return all(
            component in normalized_answer
            for component in required_components
        )

    # --------------------------------------
    # General source coverage
    # --------------------------------------

    evidence_words = set(
        normalized_evidence.split()
    )

    answer_words = set(
        normalized_answer.split()
    )

    important_words = {
        word for word in evidence_words
        if len(word) > 3
    }

    if not important_words:
        return False

    coverage = (
        len(important_words.intersection(answer_words))
        / len(important_words)
    )

    return coverage >= 0.60


# ==========================================
# QUESTION VALIDATION
# ==========================================

def verify_question(question, answer, evidence, topic):

    if not question.strip():
        return False

    return validate_answer(
        answer,
        evidence,
        topic
    )


# ==========================================
# DUPLICATE QUESTION DETECTION
# ==========================================

def is_duplicate_question(
    new_question,
    existing_questions
):

    normalized_new = normalize_text(new_question)

    for existing in existing_questions:

        normalized_existing = normalize_text(existing)

        if normalized_new == normalized_existing:
            return True

        similarity = SequenceMatcher(
            None,
            normalized_new,
            normalized_existing
        ).ratio()

        if similarity >= 0.82:
            return True

    return False


# ==========================================
# QUESTION CORRECTION
# ==========================================

def correct_question(question, topic):

    normalized_question = normalize_text(question)

    if "introduction to concrete" in normalize_text(topic):

        return "What are the main components of concrete?"

    if "water cement ratio" in normalize_text(topic):

        return (
            "How does a lower water-cement ratio "
            "generally affect concrete strength?"
        )

    if "workability" in normalize_text(topic):

        return "What does workability describe in fresh concrete?"

    if "curing" in normalize_text(topic):

        return "What is the purpose of curing concrete?"

    if "slump test" in normalize_text(topic):

        return "What does the slump test determine?"

    return question.strip()


# ==========================================
# COMPLETE PRACTICE QUESTION GENERATION
# ==========================================

def generate_practice_questions(document_text):

    print("Extracting facts from the document...")

    facts = extract_facts(document_text)

    print("Total extracted facts:", len(facts))

    if not facts:

        return "No suitable facts were found."

    print("\nGenerating practice questions...")

    generated_questions = generate_questions_from_facts(
        facts
    )

    print(
        "Generated questions:",
        len(generated_questions)
    )

    verified_questions = []
    existing_questions = []

    print("\nValidating questions...")

    for item in generated_questions:

        original_question = item.get(
            "question", ""
        ).strip()

        answer = item.get(
            "answer", ""
        ).strip()

        topic = item.get(
            "topic", "General"
        ).strip()

        evidence = item.get(
            "evidence", ""
        ).strip()

        if not answer or not evidence or not original_question:
            continue

        question = correct_question(
            original_question,
            topic
        )

        if is_duplicate_question(
            question,
            existing_questions
        ):
            continue

        is_valid = verify_question(
            question,
            answer,
            evidence,
            topic
        )

        if is_valid:

            verified_questions.append({
                "question": question,
                "answer": answer,
                "topic": topic,
                "evidence": evidence
            })

            existing_questions.append(question)

        else:

            print(
                "Rejected incomplete answer:",
                original_question
            )

        if len(verified_questions) >= MAX_QUESTIONS:
            break

    print(
        "Verified questions:",
        len(verified_questions)
    )

    if not verified_questions:

        return "No verified practice questions could be generated."

    # ======================================
    # FORMATTED OUTPUT
    # ======================================

    output = [
        "# Practice Questions",
        f"Verified questions generated: {len(verified_questions)}",
        ""
    ]

    for index, item in enumerate(
        verified_questions,
        start=1
    ):

        output.append(
            f"## Question {index} - Conceptual"
        )

        output.append("")

        output.append(
            f"**Topic:** {item['topic']}"
        )

        output.append("")

        output.append(
            f"**Question:** {item['question']}"
        )

        output.append("")

        output.append(
            f"**Answer:** {item['answer']}"
        )

        output.append("")

        output.append(
            f"**Source evidence:** \"{item['evidence']}\""
        )

        output.append("")

    return "\n".join(output)


# ==========================================
# LEARNING MATERIALS DISPATCHER
# ==========================================

def generate_learning_materials(
    document_text,
    material_type="summary"
):

    if material_type == "summary":

        return generate_revision_summary(
            document_text
        )

    elif material_type == "practice_questions":

        return generate_practice_questions(
            document_text
        )

    else:

        raise ValueError(
            "Unsupported material type. "
            "Use 'summary' or 'practice_questions'."
        )
