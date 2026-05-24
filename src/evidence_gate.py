"""
Evidence Gate Module for the Campus Q&A Assistant.

Implements strict generalizable validation rules to determine if 
retrieved documents provide reliable evidence to answer a question.
"""

from typing import Dict, Any, List

try:
    from src.query_understanding import normalize_question
except ModuleNotFoundError:
    from query_understanding import normalize_question

def validate_evidence(question_analysis: Dict[str, Any], candidate_documents: List[Dict[str, Any]], intent: str = "general") -> Dict[str, Any]:
    """
    Validates retrieved candidate documents against strict evidence guidelines:
    1. Score must be above minimum thresholds.
    2. Document must match the main queried entities if any are present.
    3. Document content/structure must match the requested information type.
    
    Args:
        question_analysis (dict): Output from analyze_query.
        candidate_documents (list): Scored candidate documents from hybrid retrieval.
        intent (str): Predicted intent.
        
    Returns:
        dict: Evidence validation decision:
              - 'is_answerable': bool
              - 'best_documents': list (validated and approved candidate list)
              - 'reason': str (validation notes)
              - 'confidence': float (relevance score)
              - 'evidence_level': 'strong' | 'medium' | 'weak' | 'none'
              - 'requires_human_validation': bool
    """
    if question_analysis.get("retrieval_status") == "missing_entity":
        return {
            "is_answerable": False,
            "best_documents": [],
            "reason": "Requested entity not found in the knowledge base.",
            "confidence": 0.0,
            "evidence_level": "none",
            "requires_human_validation": True
        }
        
    strong_answer_threshold = 0.50
    weak_answer_threshold = 0.30
    
    if not candidate_documents:
        return {
            "is_answerable": False,
            "best_documents": [],
            "reason": "No documents returned from hybrid retrieval",
            "confidence": 0.0,
            "evidence_level": "none",
            "requires_human_validation": False
        }
        
    norm_q = question_analysis.get("normalized_question", "")
    detected_entities = question_analysis.get("detected_entities", [])
    req_info_type = question_analysis.get("requested_info_type", "unknown")
    
    info_type_keywords = {
        "professor_or_instructor": [
            "professor", "instructor", "teaches", "lecturer", "office hours", "email", "contact", "academic profile"
        ],
        "procedure_or_policy": [
            "procedure", "policy", "submit", "request", "appeal", "absence", "medical certificate", "administration", "academic affairs", "registrar", "office", "contact"
        ],
        "troubleshooting": [
            "support", "troubleshooting", "helpdesk", "problem", "issue", "ticket", "contact"
        ],
        "date_or_schedule": [
            "date", "time", "schedule", "deadline", "hours", "calendar"
        ],
        "prerequisite": [
            "prerequisite", "requirements", "required", "before", "dependency"
        ],
        "location": [
            "located", "location", "room", "block", "building", "floor", "directions"
        ],
        "menu_or_daily_dynamic_info": [
            "menu", "meal", "dish", "today", "daily", "food item"
        ]
    }
    
    strong_docs = []
    medium_docs = []
    weak_docs = []
    none_docs = []
    
    is_grade_issue = question_analysis.get("is_grade_issue", False)
    
    # Validation loop
    for doc in candidate_documents:
        doc_id = doc.get("id", "")
        score = doc.get("score", 0.0)
        doc_text = normalize_question(doc.get("title", "") + " " + doc.get("content", ""))
        
        # Rule A: Entity Match Check
        entity_match = True
        if detected_entities:
            entity_match = any(ent in doc_text for ent in detected_entities)
            
        # Rule B: Requested Info Type Validation
        info_type_match = True
        if req_info_type != "unknown" and req_info_type in info_type_keywords:
            keywords = info_type_keywords[req_info_type]
            info_type_match = any(kw in doc_text for kw in keywords)
            
        # Strict Grade Policy Filtering Override
        if is_grade_issue:
            grade_policy_keywords = [
                "grade appeal", "wrong grade", "academic affairs", "grade review", 
                "appeal procedure", "complaint", "registrar", "administration", 
                "grade", "appeal", "appeal procedure"
            ]
            has_grade_keyword = any(kw in doc_text for kw in grade_policy_keywords)
            if not has_grade_keyword:
                entity_match = False
                info_type_match = False
                
        # Rule C: Broad Domain Match Check
        in_domain = (doc.get("intent") == intent or score >= 0.30)
        
        # Categorize candidate quality
        if score >= strong_answer_threshold and entity_match and info_type_match:
            strong_docs.append(doc)
        elif score >= weak_answer_threshold and info_type_match and in_domain:
            medium_docs.append(doc)
        elif doc.get("intent") == intent or score >= 0.15:
            weak_docs.append(doc)
        else:
            none_docs.append(doc)
            
    # Select the optimal evidence tier
    if strong_docs:
        best_doc = strong_docs[0]
        return {
            "is_answerable": True,
            "best_documents": strong_docs,
            "reason": f"Top document approved with strong evidence (score: {best_doc.get('score')})",
            "confidence": best_doc.get("score", 0.0),
            "evidence_level": "strong",
            "requires_human_validation": False
        }
    elif medium_docs:
        best_doc = medium_docs[0]
        return {
            "is_answerable": True,
            "best_documents": medium_docs,
            "reason": f"Top document approved with medium evidence (score: {best_doc.get('score')})",
            "confidence": best_doc.get("score", 0.0),
            "evidence_level": "medium",
            "requires_human_validation": True
        }
    elif weak_docs:
        best_doc = weak_docs[0]
        return {
            "is_answerable": False,
            "best_documents": [],
            "reason": f"Weak evidence only (score: {best_doc.get('score')}). Rejecting to prevent hallucination.",
            "confidence": best_doc.get("score", 0.0),
            "evidence_level": "weak",
            "requires_human_validation": True
        }
    else:
        return {
            "is_answerable": False,
            "best_documents": [],
            "reason": "No matching or relevant evidence found in the knowledge base.",
            "confidence": 0.0,
            "evidence_level": "none",
            "requires_human_validation": False
        }
