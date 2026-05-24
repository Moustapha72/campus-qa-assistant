"""
Guardrails System for the Campus Q&A Assistant.

Provides query classification functions to:
1. Detect out-of-scope questions (weather, politics, etc.) before retrieval.
2. Identify sensitive academic situations (appeals, absences, etc.) that require HITL validation.

Designed for clear student oral defense explanation:
Uses direct string parsing, lexical mapping, and pattern matching for predictable, robust guardrail filters.
"""

import string
from typing import Dict, Any

def check_query_scope(question: str) -> Dict[str, Any]:
    """
    Checks if a user query falls within the campus scope or represents an out-of-scope topic.
    
    Oral Defense Explanation (Student):
    - This function acts as our primary input guardrail.
    - It uses lexical pattern matching to flag topics like weather, politics, celebrity gossip,
      and general knowledge queries that the Campus Assistant is not qualified to answer.
    - By intercepting these queries before running retrieval or neural classification, it 
      saves system resources and prevents the generation of irrelevant or confusing answers.
      
    Args:
        question (str): Student question.
        
    Returns:
        dict: Dict containing 'is_in_scope' (bool), 'reason' (str), and 'risk_level' (str).
    """
    q_clean = question.lower().strip()
    
    # 1. Broad out-of-scope keyword mappings
    out_of_scope_topics = {
        "weather": ["weather", "forecast", "temperature", "rain", "snow", "sunny", "windy", "humidity", "degrees today"],
        "politics": ["politics", "president", "election", "government", "parliament", "democrat", "republican", "senate", "prime minister"],
        "football": ["football", "soccer", "messi", "ronaldo", "champions league", "world cup", "la liga", "premier league", "real madrid", "barcelona"],
        "celebrities": ["celebrity", "celebrities", "kardashian", "taylor swift", "hollywood", "gossip", "pop star", "actor", "actress"],
        "movies": ["movie", "movies", "cinema", "netflix", "blockbuster", "oscar", "oscars", "tv show", "tv series"],
        "medical diagnosis": ["diagnose my", "treatment for", "prescription for", "symptoms of", "medical diagnosis", "cure for cancer", "covid treatment"],
        "finance": ["stock market", "crypto", "investment", "bitcoin", "ethereum", "wall street", "investing", "stocks buy"],
        "random world knowledge": ["capital of france", "capital of spain", "capital of italy", "capital of japan", "population of", "speed of light", "distance from earth to", "largest country", "who is the king of", "who discovered america"]
    }
    
    # Generic word token matches (for single-word matches)
    generic_triggers = {
        "weather": ["weather", "rainy", "forecast"],
        "politics": ["politics", "election", "elections"],
        "football": ["football", "soccer", "messi", "ronaldo"],
        "movies": ["netflix", "cinema", "movies", "movie"],
        "finance": ["bitcoin", "cryptocurrency", "stocks"]
    }

    # Match 1: Substring phrase checking (robust for typical full-sentence queries)
    for topic, phrases in out_of_scope_topics.items():
        for phrase in phrases:
            if phrase in q_clean:
                return {
                    "is_in_scope": False,
                    "reason": f"Query pertains to out-of-scope topic: {topic}",
                    "risk_level": "medium"
                }

    # Match 2: Individual token-based check
    punctuation_strip = str.maketrans("", "", string.punctuation)
    tokens = set(q_clean.translate(punctuation_strip).split())
    for topic, words in generic_triggers.items():
        for word in words:
            if word in tokens:
                return {
                    "is_in_scope": False,
                    "reason": f"Query pertains to out-of-scope topic: {topic}",
                    "risk_level": "medium"
                }
                
    return {
        "is_in_scope": True,
        "reason": "Query is within campus Q&A domain.",
        "risk_level": "low"
    }


def check_sensitive_academic_case(question: str) -> Dict[str, Any]:
    """
    Detects if the query involves a sensitive academic policy or escalation procedure.
    
    Oral Defense Explanation (Student):
    - This function implements our safety escalation policy.
    - If a user mentions stressful or sensitive situations (like wrong grades, failing courses, 
      exam absences, or illness), the assistant must prioritize formal guidelines and mandate 
      Human-in-the-Loop validation by a campus advisor.
    - This ensures we never deliver automated wrong advice in high-stakes circumstances.
    
    Args:
        question (str): Student question.
        
    Returns:
        dict: Dict containing 'requires_human_validation' (bool), 'reason' (str), and 'preferred_document_keywords' (list).
    """
    q_clean = question.lower()
    
    sensitive_keywords = {
        "wrong grade": ["wrong grade", "incorrect grade", "appeal my grade", "grade correction", "grade error"],
        "grade appeal": ["grade appeal", "appeal grade", "appeal a grade", "how to appeal a", "appeal my exam"],
        "appeal": ["appeal", "appealing"],
        "complaint": ["complaint", "complain", "dispute"],
        "failed course": ["failed course", "fail course", "failed exam", "failed midterm", "failed my"],
        "missed exam": ["missed exam", "missed midterm", "missed final", "absence from exam", "absent from exam"],
        "absence": ["absence", "absent", "missed class", "missed lecture"],
        "sick": ["sick", "illness", "medical certificate", "doctor note", "hospitalized"],
        "reschedule": ["reschedule", "make-up exam", "makeup exam", "postpone"],
        "urgent": ["urgent", "emergency", "asap", "immediately"],
        "problem": ["problem", "conflict", "error", "issue", "mistake"]
    }
    
    for category, phrases in sensitive_keywords.items():
        for phrase in phrases:
            if phrase in q_clean:
                # Set routing preferences to help the retrieval search query
                pref_keywords = []
                if "grade" in category or "appeal" in category or "complaint" in category:
                    pref_keywords = ["grade appeal", "academic affairs", "complaint", "grade review"]
                elif "exam" in category or "absence" in category or "sick" in category or "reschedule" in category:
                    pref_keywords = ["policy", "procedure", "guideline", "medical excuse", "make-up"]
                else:
                    pref_keywords = ["policy", "procedure", "support", "help"]
                    
                return {
                    "requires_human_validation": True,
                    "reason": f"Detected sensitive academic category: {category}",
                    "preferred_document_keywords": pref_keywords
                }
                
    return {
        "requires_human_validation": False,
        "reason": "No sensitive academic cases detected.",
        "preferred_document_keywords": []
    }


if __name__ == "__main__":
    print("==================================================")
    print("         CAMPUS GUARDRAIL TESTS - UNIT TESTS      ")
    print("==================================================")
    
    tests = [
        "What is the weather today?",
        "How can I appeal a wrong grade?",
        "Who is messi?",
        "I missed my final exam because I was sick!",
        "When is the AI exam schedule?"
    ]
    
    for t in tests:
        print(f"\nQuery: '{t}'")
        scope = check_query_scope(t)
        sensitive = check_sensitive_academic_case(t)
        print(f"  Scope check    : {scope}")
        print(f"  Sensitive check: {sensitive}")
