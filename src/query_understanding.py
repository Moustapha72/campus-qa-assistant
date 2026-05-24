"""
Query Understanding & Normalization Module for the Campus Q&A Assistant.

Enables robust query analysis, typo correction, entity extraction, and 
requested information type detection prior to classification or retrieval.
"""

import string
import re
from typing import Dict, Any, List

def normalize_aliases(text: str) -> str:
    """
    Normalizes general entity aliases and structural terms to standard canonical forms.
    Examples:
        - IA, AI, Artificial Intelligence, intelligence artificial -> artificial intelligence
        - ML, Machine Learning, machin learning, maching learning -> machine learning
        - DL, Deep Learning -> deep learning
        - WiFi, wifi, wi-fi -> wi-fi
        - prof -> professor
    """
    if not text:
        return ""
    
    cleaned = text.lower().strip()
    
    # 1. AI/IA/Artificial Intelligence
    ai_patterns = [
        r"\bartificial\s+intelligence\b",
        r"\bintelligence\s+artificial\b",
        r"\bia\b",
        r"\bai\b"
    ]
    for pattern in ai_patterns:
        cleaned = re.sub(pattern, "artificial intelligence", cleaned)
        
    # 2. ML/Machine Learning
    ml_patterns = [
        r"\bmachine\s+learning\b",
        r"\bmachin\s+learning\b",
        r"\bmaching\s+learning\b",
        r"\bml\b"
    ]
    for pattern in ml_patterns:
        cleaned = re.sub(pattern, "machine learning", cleaned)
        
    # 3. DL/Deep Learning
    dl_patterns = [
        r"\bdeep\s+learning\b",
        r"\bdl\b"
    ]
    for pattern in dl_patterns:
        cleaned = re.sub(pattern, "deep learning", cleaned)
        
    # 4. Wi-Fi
    wifi_patterns = [
        r"\bwi-fi\b",
        r"\bwifi\b"
    ]
    for pattern in wifi_patterns:
        cleaned = re.sub(pattern, "wi-fi", cleaned)
        
    # 5. Professor / prof
    prof_patterns = [
        r"\bprof\b",
        r"\bprofessor\b",
        r"\bteacher\b",
        r"\btecher\b"
    ]
    for pattern in prof_patterns:
        cleaned = re.sub(pattern, "professor", cleaned)
        
    return cleaned

def normalize_question(text: str) -> str:
    """
    Lowercases, strips punctuation, normalizes spaces, and corrects common simple typos/abbreviations.
    
    Args:
        text (str): Raw question from student.
    Returns:
        str: Cleaned, normalized question.
    """
    if not text:
        return ""
    
    # 1. Lowercase
    cleaned = text.lower().strip()
    
    # 2. Normalize common abbreviations and simple typos (handling word boundaries)
    corrections = {
        r"\bwher\b": "where",
        r"\brom\b": "room",
        r"\bprof\b": "professor",
        r"\bwifi\b": "wi-fi",
        r"\bpls\b": "please",
        r"\binfo\b": "information",
        r"\bprereq\b": "prerequisite",
        r"\bprereqs\b": "prerequisites",
        r"\btecher\b": "teacher",
        r"\bexm\b": "exam",
        r"\bshud\b": "should",
        r"\bmenuu\b": "menu",
    }
    for pattern, replacement in corrections.items():
        cleaned = re.sub(pattern, replacement, cleaned)
        
    # 3. Strip punctuation except hyphens/slashes within words (like wi-fi or add/drop)
    # We remove basic trailing punctuation like ?, !, ., ,, ;, etc.
    cleaned = re.sub(r"[?!.,;:\"']", "", cleaned)
    
    # 4. Normalize spaces
    cleaned = " ".join(cleaned.split())
    
    # Apply centralized alias normalization
    cleaned = normalize_aliases(cleaned)
    
    # Final space normalization
    cleaned = " ".join(cleaned.split())
    
    return cleaned

def extract_unknown_entities(norm_q: str) -> List[str]:
    """
    Extracts unknown campus entities using simple, explainable pattern-based phrase matching.
    Supports questions like:
    - What is the swimming pool schedule? -> swimming pool
    - Is the gym open tonight? -> gym
    - What time does the chess club meet? -> chess club
    - What is the robotics lab schedule? -> robotics lab
    """
    # A set of common prefixes to strip
    prefixes = [
        "what is the", "what is a", "what is an", "what is",
        "where is the", "where is a", "where is an", "where is",
        "is the", "is there a", "is there an", "is there",
        "what time does the", "what time does", "what time is the", "what time is",
        "how do i", "how can i", "how to", "please show my", "show my", 
        "check my", "get my", "who is the", "who is", "who teaches", "pls tell me"
    ]
    
    text = norm_q
    for prefix in sorted(prefixes, key=len, reverse=True):
        if text.startswith(prefix + " ") or text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
            
    # A set of suffix indicators to strip along with everything following them
    suffixes = [
        "schedule", "hours", "open", "close", "meet", "meeting", 
        "location", "located", "info", "information", "details", 
        "contact", "support", "prereq", "prerequisite", "prerequisites", 
        "waiver", "procedure", "policy", "regulations", "guidelines", "menu"
    ]
    
    for suffix in sorted(suffixes, key=len, reverse=True):
        pattern = rf"\b{re.escape(suffix)}\b"
        match = re.search(pattern, text)
        if match:
            text = text[:match.start()].strip()
            break
            
    # Clean up any leftover stop words or noise at the beginning/end
    stop_words = {
        "the", "a", "an", "tonight", "today", "tomorrow", "every", "week", 
        "please", "pls", "this", "my", "your", "our", "at", "on", "in", 
        "for", "to", "of", "about", "todays", "tomorrows", "daily"
    }
    
    words = text.split()
    cleaned_words = [w for w in words if w not in stop_words]
    
    if cleaned_words:
        entity = " ".join(cleaned_words)
        return [entity]
    return []

def analyze_query(question: str) -> Dict[str, Any]:
    """
    Analyzes a user's question to extract entities, requested info type, out-of-scope/privacy flags,
    and routing decisions.
    
    Args:
        question (str): Student's raw question.
        
    Returns:
        dict: Detailed question analysis including:
              - 'normalized_question': normalized string
              - 'detected_entities': list of extracted entities
              - 'requested_info_type': inferred category string
              - 'is_out_of_scope': bool
              - 'is_personal_data_request': bool
              - 'is_sensitive_academic_case': bool
              - 'requires_human_validation': bool
              - 'fallback_answer': str or None
    """
    norm_q = normalize_question(question)
    norm_words = norm_q.split()
    
    # 1. High-Priority Sensitive Grade Appeal Override
    grade_issue_keywords = [
        "wrong grade",
        "grade is wrong",
        "appeal grade",
        "appeal my grade",
        "appeal my grades",
        "grade appeal",
        "grades problem",
        "incorrect grade",
        "contest grade",
        "dispute grade",
        "grade wrong",
        "wrong grades",
        "incorrect grades"
    ]
    is_grade_issue = any(phrase in norm_q for phrase in grade_issue_keywords) or (
        ("grade" in norm_q or "grades" in norm_q) and 
        any(word in norm_q for word in ["incorrect", "wrong", "appeal", "dispute", "contest", "problem"])
    )
    
    detected_entities = []
    inferred_type = "unknown"
    
    if is_grade_issue:
        detected_entities = ["grade", "appeal", "academic affairs"]
        inferred_type = "procedure_or_policy"
    else:
        # Standard Entity Extraction
        # Standard entities mapped generally to documents in our knowledge base
        known_entities = {
            "courses": ["artificial intelligence", "ai", "big data", "calculus", "data structures", "deep learning", "machine learning", "computer networks", "software engineering", "math"],
            "professors": ["smith", "davis", "wilson", "martinez", "thomas", "john smith", "sarah davis", "james wilson", "dr martinez", "dr thomas"],
            "locations": ["library", "auditorium", "gymnasium", "gym", "health center", "cafeteria", "block a", "block b", "block c", "block d", "block e", "sports hall", "lab 102", "room b12", "sports complex"],
            "services": ["wi-fi", "wifi", "student card", "scholarship", "shuttle", "book borrowing", "prerequisite waiver", "it support", "registration", "borrow", "borrowing"]
        }
        
        # Check multi-word entities first to prevent sub-phrase fragmentation
        for category, entities in known_entities.items():
            for ent in entities:
                # Use word boundaries to prevent matching 'ai' in 'email' or 'gym' in 'gymnastics'
                pattern = rf"\b{re.escape(ent)}\b"
                if re.search(pattern, norm_q):
                    # Add unique normalized forms
                    clean_ent = ent.replace("wifi", "wi-fi")
                    if clean_ent not in detected_entities:
                        detected_entities.append(clean_ent)
                        
        # Standard Requested Information Type Inference
        # Mapping dynamic user-intent triggers to structured request types
        info_type_keywords = {
            "personal_data": ["my email", "my password", "my grades", "my student id", "my account", "check my", "get my", "show my"],
            "procedure_or_policy": ["how can i", "how do i", "how to", "how can", "what should i do", "procedure", "policy", "appeal", "missed", "reschedule", "absence", "sickness", "sick", "ill", "illness", "escalation", "waiver", "rules", "guidelines"],
            "date_or_schedule": ["when", "date", "time", "schedule", "hours", "deadline", "opening", "open", "calendar", "midterm", "final"],
            "location": ["where", "room", "block", "building", "located", "find", "floor", "office", "address", "directions"],
            "professor_or_instructor": ["professor", "prof", "teacher", "teaches", "instructor", "lecturer", "who teaches", "coordinator", "contact", "email"],
            "prerequisite": ["prerequisite", "requirements", "required before", "need before", "prereq", "prerequisites"],
            "troubleshooting": ["not working", "issue", "cannot connect", "error", "problem", "reset", "connection", "connect", "fail", "failed"],
            "menu_or_daily_dynamic_info": ["menu", "todays menu", "daily menu", "meal today", "food", "serve", "cafeteria menu", "eat today", "lunch", "dinner", "breakfast"]
        }
        
        for info_type, keywords in info_type_keywords.items():
            if any(kw in norm_q for kw in keywords):
                inferred_type = info_type
                break
                
        # Simple pattern-based phrase extraction for unknown entities
        sensitive_academic_keywords = ["missed", "sick", "illness", "absence", "reschedule", "appeal", "complaint", "wrong grade", "failed", "escalation", "waiver"]
        is_sensitive = is_grade_issue or any(kw in norm_q for kw in sensitive_academic_keywords)
        
        if not is_sensitive:
            unknown = extract_unknown_entities(norm_q)
            for u_ent in unknown:
                if u_ent not in detected_entities:
                    detected_entities.append(u_ent)
                
    # 3. Out-of-Scope Detection
    # Catching non-university, generic world knowledge, or external topics
    out_of_scope_topics = {
        "weather": ["weather", "forecast", "temperature", "rain", "snow", "sunny", "windy", "humidity", "degrees today"],
        "politics": ["politics", "president", "election", "government", "parliament", "democrat", "republican", "senate", "prime minister"],
        "football/sports": ["football", "soccer", "messi", "ronaldo", "champions league", "world cup", "la liga", "premier league", "sports news", "celebrities in sports", "barcelona", "real madrid", "play yesterday", "sports news", "sports"],
        "celebrities": ["celebrity", "celebrities", "kardashian", "taylor swift", "hollywood", "gossip", "pop star", "actor", "actress"],
        "movies": ["movie", "movies", "cinema", "netflix", "blockbuster", "oscar", "oscars", "tv show", "tv series"],
        "medical diagnosis": ["diagnose my", "treatment for", "prescription for", "symptoms of", "medical diagnosis", "cure for cancer", "covid treatment"],
        "finance": ["stock market", "crypto", "investment", "bitcoin", "ethereum", "wall street", "investing", "stocks buy"],
        "random world knowledge": ["capital of france", "capital of spain", "capital of italy", "capital of japan", "population of", "speed of light", "distance from earth to", "largest country", "who is the king of", "who discovered america"]
    }
    
    # Exceptions: allow facility complex inquiries
    is_campus_sports = "complex" in norm_q or "facility" in norm_q or "booking" in norm_q or "courts" in norm_q
    
    is_out_of_scope = False
    for topic, phrases in out_of_scope_topics.items():
        for phrase in phrases:
            if phrase in norm_q:
                if topic == "football/sports" and is_campus_sports:
                    continue
                is_out_of_scope = True
                break
        if is_out_of_scope:
            break
            
    # 4. Sensitive Academic Case Detection
    sensitive_academic_keywords = ["missed", "sick", "illness", "absence", "reschedule", "appeal", "complaint", "wrong grade", "failed", "escalation", "waiver"]
    is_sensitive_academic = is_grade_issue or any(kw in norm_q for kw in sensitive_academic_keywords)
    
    # 5. Personal Data Detection (Exclude sensitive academic policy/appeal queries)
    # Check if the query contains personal data indicators generally
    private_nouns = ["email", "password", "grades", "id", "card number", "account", "portal"]
    has_private_noun = any(word in norm_q for word in private_nouns)
    has_personal_pronoun = any(word in norm_q for word in ["my", "get my", "show my", "what is my", "check my"])
    
    is_personal_data = (inferred_type == "personal_data" or (has_personal_pronoun and has_private_noun)) and not is_sensitive_academic
    
    # Override requested info type for sensitive academic cases
    if is_sensitive_academic and inferred_type == "personal_data":
        inferred_type = "procedure_or_policy"
    
    # Determine fallback answers
    fallback_answer = None
    if is_out_of_scope:
        fallback_answer = "I am a Campus Q&A Assistant. I can only answer university-related questions about exams, courses, professors, registration, locations, and campus services."
    elif is_personal_data:
        fallback_answer = "I cannot access personal student information such as your email, password, grades, or student ID. Please check your student portal or contact Student Affairs."
        
    return {
        "normalized_question": norm_q,
        "detected_entities": detected_entities,
        "requested_info_type": inferred_type,
        "requested_answer_type": inferred_type,
        "is_out_of_scope": is_out_of_scope,
        "is_personal_data_request": is_personal_data,
        "is_sensitive_academic_case": is_sensitive_academic,
        "is_grade_issue": is_grade_issue,
        "requires_human_validation": is_sensitive_academic,
        "fallback_answer": fallback_answer
    }

if __name__ == "__main__":
    # Quick sanity test
    test_qs = [
        "Wher is prof Smith located?",
        "what is today's menuu in cafeteria?",
        "How can I appeal my wrong grade?",
        "What is the weather today?",
        "Get my grades please",
        "Who teaches Deep Learning?"
    ]
    for q in test_qs:
        print(f"\nOriginal: '{q}'")
        res = analyze_query(q)
        for k, v in res.items():
            print(f"  {k:<28}: {v}")
