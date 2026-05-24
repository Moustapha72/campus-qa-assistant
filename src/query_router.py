"""
Query Router for the Campus Q&A Assistant.

Provides a unified central decision layer before intent classification and retrieval:
1. Out-of-scope detection: weather, politics, sports, celebrities, etc.
2. Personal data protection: my email, my password, my grades, my student ID, etc.
3. Sensitive academic routing: missed exams, sickness, grade appeals, complaints.

Designed for clear student oral defense explanation:
Deterministic pattern matching ensures 100% predictability and safety without external APIs.
"""

import string
from typing import Dict, Any

try:
    from src.query_understanding import analyze_query
except ModuleNotFoundError:
    from query_understanding import analyze_query

def route_query(question: str) -> Dict[str, Any]:
    """
    Analyzes a user's question and routes it to the correct processing path.
    
    Oral Defense Note (Student Explanation):
    - This is our central Query Router.
    - Instead of letting every question go through expensive classification and retrieval,
      it intercepts queries at the gateway.
    - It delegates logic to our robust Query Understanding module which normalizes the question,
      corrects typos, extracts entities, and flags sensitive/out-of-scope conditions.
    """
    analysis = analyze_query(question)
    
    route = "campus_question"
    should_continue = True
    requires_human_validation = False
    safe_answer = ""
    reasons = []
    
    if analysis.get("is_out_of_scope"):
        route = "out_of_scope"
        should_continue = False
        safe_answer = analysis.get("fallback_answer")
        reasons.append("Query classified as out-of-scope by Query Understanding")
    elif analysis.get("is_personal_data_request"):
        route = "personal_data_request"
        should_continue = False
        safe_answer = analysis.get("fallback_answer")
        reasons.append("Query classified as personal data request by Query Understanding")
    elif analysis.get("is_sensitive_academic_case"):
        route = "sensitive_academic_case"
        should_continue = True
        requires_human_validation = True
        reasons.append("Query classified as sensitive academic case by Query Understanding")
        
    return {
        "route": route,
        "should_continue": should_continue,
        "requires_human_validation": requires_human_validation,
        "safe_answer": safe_answer,
        "reasons": reasons,
        "analysis": analysis  # preserve parsed analysis context
    }


if __name__ == "__main__":
    print("==================================================")
    print("         CAMPUS QUERY ROUTER - UNIT TESTS         ")
    print("==================================================")
    
    test_queries = [
        "What is the weather today?",
        "What is my email?",
        "How can I appeal my grades?",
        "Who teaches Deep Learning?",
        "How do I connect to campus Wi-Fi?",
        "Can I book a campus tennis court?"
    ]
    
    import json
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        res = route_query(query)
        print(json.dumps(res, indent=2))
