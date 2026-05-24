"""
System Tools for the Campus Q&A Assistant.

Contains the executable definitions of the 3 primary tools:
1. intent_classifier_tool: PyTorch-driven intent classifier.
2. retrieval_tool: Keyword overlap search on the Campus Knowledge Base.
3. answer_generator_tool: Custom natural language formatter with HITL risk flag.

Explanatory comments included to facilitate student oral defense explanation.
"""

import os
import json
import string
import pickle
import numpy as np
import torch
from typing import List, Dict, Any

# Robust import handling for package vs direct script executions
try:
    from src.model import IntentClassificationModel
except ModuleNotFoundError:
    from model import IntentClassificationModel


def intent_classifier_tool(question: str) -> Dict[str, Any]:
    """
    Tool 1: Intent Classifier
    Loads the trained PyTorch model and classifies a user's question.
    
    Args:
        question (str): The raw input question from the student.
        
    Returns:
        dict: Predicted intent and confidence score (softmax).
    """
    # 1. Error Handling: Empty or whitespace-only inputs
    if not question or not question.strip():
        return {
            "intent": "general",
            "confidence": 0.0,
            "error": "Empty question provided."
        }

    model_path = os.path.join("models", "intent_model.pt")
    vocab_path = os.path.join("models", "vocab.pkl")
    encoder_path = os.path.join("models", "label_encoder.pkl")

    # 2. Error Handling: Missing training serialization files
    if not (os.path.exists(model_path) and os.path.exists(vocab_path) and os.path.exists(encoder_path)):
        return {
            "intent": "general",
            "confidence": 0.0,
            "error": "Missing model files. Please run the train_intent_model.py script first."
        }

    try:
        # Load vocabulary mapping (Word -> Index)
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)

        # Load class mappings (Label -> Index)
        with open(encoder_path, "rb") as f:
            label_to_idx = pickle.load(f)
        idx_to_label = {idx: label for label, idx in label_to_idx.items()}

        # Re-initialize the model structure
        input_size = len(vocab)
        hidden_size = 16
        num_classes = len(label_to_idx)
        model = IntentClassificationModel(input_size, hidden_size, num_classes)
        
        # Load weights into the model
        model.load_state_dict(torch.load(model_path))
        model.eval()

        # 3. Preprocess Input (Matches the preprocessing pipeline in train_intent_model)
        text = question.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        tokens = text.strip().split()

        # 4. Vectorize question into Bag-of-Words (BoW)
        # Error handling: If all tokens are unknown, vector remains all zeros.
        bow = np.zeros(len(vocab), dtype=np.float32)
        for token in tokens:
            if token in vocab:
                bow[vocab[token]] += 1.0

        # Convert to tensor and add batch dimension (1, vocab_size)
        bow_tensor = torch.tensor(bow, dtype=torch.float32).unsqueeze(0)

        # Run PyTorch inference
        with torch.no_grad():
            outputs = model(bow_tensor)
            # Apply softmax to calculate confidence probabilities
            probabilities = torch.softmax(outputs, dim=1).squeeze(0)

        confidence, predicted_idx = torch.max(probabilities, dim=0)
        predicted_label = idx_to_label[predicted_idx.item()]

        return {
            "intent": predicted_label,
            "confidence": round(confidence.item(), 4)
        }

    except Exception as e:
        return {
            "intent": "general",
            "confidence": 0.0,
            "error": f"Inference failed with error: {str(e)}"
        }


def char_ngram_similarity(s1: str, s2: str, n: int = 3) -> float:
    """
    Computes Jaccard similarity over character n-grams of two strings for typo tolerance.
    """
    if not s1 or not s2:
        return 0.0
    ngrams1 = set([s1[i:i+n] for i in range(len(s1)-n+1)])
    ngrams2 = set([s2[i:i+n] for i in range(len(s2)-n+1)])
    if not ngrams1 or not ngrams2:
        return 0.0
    return len(ngrams1.intersection(ngrams2)) / len(ngrams1.union(ngrams2))

def retrieval_tool(question: str, intent: str) -> Dict[str, Any]:
    """
    Tool 2: Knowledge Base Retrieval Tool
    Ranks entries from the knowledge base using a state-of-the-art Hybrid Retrieval architecture:
    1. Lexical Word Overlap (10 points max)
    2. Scikit-learn TF-IDF Cosine Similarity (20 points max)
    3. Character N-gram typo tolerance similarity (10 points max)
    4. General Entity Match Boost (+50.0 points per entity)
    5. Info Type Compatibility Boost (+40.0 points)
    6. Intent Compatibility Boost (+20.0 points)
    7. Mismatch Penalty (-100.0 points)
    
    Oral Defense Note (Student Explanation):
    This implements a hybrid search engine. Instead of relying solely on exact keywords or a rigid PyTorch intent
    filter, it scores all candidate documents on semantic, lexical, fuzzy, and structural dimensions.
    The scores are scaled to [0.0, 1.0] and returned with metadata so the Evidence Gate can perform validation.
    """
    try:
        from src.query_understanding import analyze_query, normalize_question
    except ModuleNotFoundError:
        from query_understanding import analyze_query, normalize_question
        
    analysis = analyze_query(question)
    if not analysis.get("is_out_of_scope") and analysis.get("fallback_answer"):
        # This is a personal data request, we should exit early
        return {
            "documents_found": [],
            "source": "campus_knowledge_base.json",
            "status": "personal_data_request"
        }
    elif analysis.get("is_out_of_scope"):
        return {
            "documents_found": [],
            "source": "campus_knowledge_base.json",
            "status": "out_of_scope"
        }

    norm_q = analysis.get("normalized_question", "")
    q_words = set(norm_q.split())
    detected_entities = analysis.get("detected_entities", [])
    req_info_type = analysis.get("requested_info_type", "unknown")

    kb_path = os.path.join("data", "campus_knowledge_base.json")

    # 1. Error Handling: Missing Knowledge Base file
    if not os.path.exists(kb_path):
        return {
            "documents_found": [],
            "source": "campus_knowledge_base.json",
            "error": f"Knowledge base file not found at '{kb_path}'."
        }

    # 2. Error Handling: Invalid JSON formatting
    try:
        with open(kb_path, "r", encoding="utf-8") as f:
            kb = json.load(f)
    except Exception as e:
        return {
            "documents_found": [],
            "source": "campus_knowledge_base.json",
            "error": f"Failed to load or parse knowledge base: {str(e)}"
        }

    # 2.5 Strict Metadata Entity Validation
    # Compare detected_entities from query_analysis with known entities/aliases in data/campus_knowledge_base.json
    if detected_entities:
        has_any_match = False
        for ent in detected_entities:
            ent_norm = normalize_question(ent)
            if not ent_norm:
                continue
            
            # Check if ent_norm is present in the normalized title, content, or ID of any document
            for doc in kb:
                doc_title = normalize_question(doc.get("title", ""))
                doc_content = normalize_question(doc.get("content", ""))
                doc_id = doc.get("id", "").lower()
                
                # Check for exact substring match or word boundaries
                if ent_norm in doc_title or ent_norm in doc_content or ent_norm in doc_id:
                    has_any_match = True
                    break
            if has_any_match:
                break
                
        if not has_any_match:
            # None of the detected entities match any document's entity/alias in the knowledge base
            return {
                "documents_found": [],
                "source": "campus_knowledge_base.json",
                "status": "missing_entity",
                "reason": "The requested entity is not present in the campus knowledge base."
            }

    # 3. Fit TF-IDF Vectorizer on full knowledge base
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    doc_texts = [doc.get("title", "") + " " + doc.get("content", "") for doc in kb]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    tfidf_matrix = vectorizer.fit_transform(doc_texts)
    query_vec = vectorizer.transform([norm_q])
    tfidf_similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    scored_docs = []
    for doc_idx, doc in enumerate(kb):
        title = doc.get("title", "")
        title_norm = normalize_question(title)
        
        content = doc.get("content", "")
        content_norm = normalize_question(content)

        doc_text_norm = title_norm + " " + content_norm
        doc_words = set(doc_text_norm.split())

        # A. Lexical Overlap (normalized by query length)
        lexical_score = 0.0
        if q_words:
            lexical_score = (len(q_words.intersection(doc_words)) / len(q_words)) * 10.0

        # B. TF-IDF Cosine Similarity
        tfidf_score = tfidf_similarities[doc_idx] * 20.0

        # C. Typo-Tolerant Character N-gram Similarity (on titles)
        ngram_score = char_ngram_similarity(norm_q, title_norm) * 10.0

        # D. Entity Match check
        entity_match_count = 0
        matched_entities_list = []
        for ent in detected_entities:
            # Check presence in title or content
            if ent in title_norm or ent in content_norm:
                entity_match_count += 1
                matched_entities_list.append(ent)
        
        entity_score = entity_match_count * 50.0

        # E. Info Type Compatibility check
        matched_info_type = False
        info_type_keywords = {
            "professor_or_instructor": ["professor", "instructor", "teaches", "lecturer", "office", "email", "contact"],
            "prerequisite": ["prerequisite", "required before", "requirement", "course dependency", "prereq"],
            "location": ["room", "block", "building", "floor", "located", "address", "directions"],
            "date_or_schedule": ["date", "time", "schedule", "deadline", "hours", "calendar"],
            "procedure_or_policy": ["procedure", "policy", "steps", "office", "contact", "submit", "request", "appeal", "administration"],
            "troubleshooting": ["not working", "issue", "cannot connect", "error", "problem", "reset", "connection", "connect"],
            "menu_or_daily_dynamic_info": ["menu", "meal", "food", "cafeteria menu", "eat today"]
        }

        if req_info_type != "unknown" and req_info_type in info_type_keywords:
            keywords = info_type_keywords[req_info_type]
            # Match if document text contains any of the indicators
            if any(kw in doc_text_norm for kw in keywords):
                matched_info_type = True
                
        info_type_score = 40.0 if matched_info_type else 0.0

        # G. Mismatch Penalty
        mismatch_penalty = 0.0
        if detected_entities and entity_match_count == 0:
            mismatch_penalty = -100.0

        # Grade appeal routing boosts and penalties
        grade_boost = 0.0
        is_grade_issue = analysis.get("is_grade_issue", False)
        if is_grade_issue:
            boost_keywords = [
                "grade appeal procedure", "official grade appeal and review procedure",
                "academic affairs", "grade appeal", "wrong grade", "grade review", "grade wrong"
            ]
            if any(kw in doc_text_norm for kw in boost_keywords):
                grade_boost = 150.0
            
            unrelated_keywords = [
                "deep learning", "artificial intelligence", "machine learning", "professor contact", "professor"
            ]
            # Penalize unrelated professor/course contact documents that lack grade appeal information
            has_unrelated = any(kw in doc_text_norm for kw in unrelated_keywords)
            has_grade = any(kw in doc_text_norm for kw in ["grade appeal", "wrong grade", "grade review", "academic affairs", "grade appeal procedure"])
            if has_unrelated and not has_grade:
                grade_boost = -150.0

        # Strict Subject Matching Check
        # If the query contains any of these highly specific subject terms, the document MUST contain at least one of them exactly.
        import re
        strict_subjects = [
            ["book", "books", "borrow", "borrowing"],
            ["room", "rooms"],
            ["study", "studying"],
            ["yoga"],
            ["bicycle", "bicycles", "bike", "bikes"],
            ["menu", "menus"],
            ["parking", "park"],
            ["wifi", "wi-fi", "internet"]
        ]
        
        strict_mismatch = False
        for subj_list in strict_subjects:
            # Check if query contains any of the subject terms
            query_has_subj = any(re.search(rf"\b{re.escape(term)}\b", norm_q) for term in subj_list)
            if query_has_subj:
                # Document must contain at least one of the subject terms in its normalized text
                doc_has_subj = any(re.search(rf"\b{re.escape(term)}\b", doc_text_norm) for term in subj_list)
                if not doc_has_subj:
                    strict_mismatch = True
                    break
                    
        if strict_mismatch:
            mismatch_penalty = -100.0

        # H. Specific Topic Match Verification
        # If the query mentions a highly specific campus topic, the document must relate to it.
        specific_topics = {
            "wi-fi": ["wi-fi", "wifi", "internet"],
            "wifi": ["wi-fi", "wifi", "internet"],
            "student card": ["student card", "id card", "id cards"],
            "id card": ["student card", "id card", "id cards"],
            "scholarship": ["scholarship", "scholarships"],
            "shuttle": ["shuttle", "bus", "transport"],
            "bus": ["shuttle", "bus", "transport"],
            "library": ["library", "libraries", "book", "books", "borrow"],
            "book": ["book", "books", "library", "borrow"],
            "borrow": ["borrow", "borrowing", "library", "book", "books"],
            "cafeteria": ["cafeteria", "dining", "menu", "meal", "food"],
            "menu": ["menu", "menus", "cafeteria", "dining", "meal", "food"],
            "food": ["menu", "cafeteria", "dining", "meal", "food"],
            "meal": ["menu", "cafeteria", "dining", "meal", "food"],
            "gym": ["gym", "gymnasium", "sports", "hall"],
            "health center": ["health center", "medical", "clinic", "doctor", "nurse"],
            "medical": ["health center", "medical", "clinic", "doctor", "nurse", "excuse", "sickness"],
            "clinic": ["health center", "medical", "clinic", "doctor", "nurse"],
            "security": ["security", "lost", "found", "guard"],
            "lost": ["security", "lost", "found"],
            "found": ["security", "lost", "found"],
            "internship": ["internship", "internships", "career"],
            "career": ["internship", "career", "job"],
            "clubs": ["club", "clubs", "association", "extracurricular"],
            "association": ["club", "clubs", "association"],
            "bicycle": ["bicycle", "bicycles", "bike", "bikes"],
            "yoga": ["yoga", "gym", "fitness"],
            "parking": ["parking", "park"],
            "exam": ["exam", "exams", "midterm", "final", "test"],
            "midterm": ["exam", "exams", "midterm", "test"],
            "final": ["exam", "exams", "final", "test"],
            "reschedule": ["reschedule", "rescheduling", "makeup", "make-up"],
            "absence": ["absence", "absences", "absent", "missed"],
            "sick": ["sick", "sickness", "illness", "medical"],
            "appeal": ["appeal", "appeals", "appealing", "review"],
            "grades": ["grade", "grades", "grading"],
            "prerequisite": ["prerequisite", "prerequisites", "prereq"],
            "waiver": ["waiver", "waivers"],
            "registration": ["registration", "register", "enroll", "enrollment"]
        }

        for topic_word, matching_terms in specific_topics.items():
            pattern = rf"\b{re.escape(topic_word)}\b"
            if re.search(pattern, norm_q):
                if not any(term in doc_text_norm for term in matching_terms):
                    mismatch_penalty = -100.0
                    break

        # F. Intent Compatibility Boost
        intent_score = 20.0 if doc.get("intent") == intent else 0.0

        # Compile final raw and normalized score
        raw_score = lexical_score + tfidf_score + ngram_score + entity_score + info_type_score + intent_score + mismatch_penalty + grade_boost
        
        # Scale to [0.0, 1.0]
        # Maximum possible score (excluding mismatch penalty) is:
        # Lexical (10) + TF-IDF (20) + N-gram (10) + Entity (at least 50) + InfoType (40) + Intent (20) = 150
        max_possible = 150.0
        normalized_score = max(0.0, min(1.0, raw_score / max_possible))

        doc_with_metadata = dict(doc)
        doc_with_metadata["score"] = round(normalized_score, 4)
        doc_with_metadata["matched_entities"] = matched_entities_list
        doc_with_metadata["matched_info_type"] = matched_info_type

        scored_docs.append((normalized_score, doc_with_metadata))

    # Sort documents by descending normalized score
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    ranked_docs = [doc for score, doc in scored_docs]

    return {
        "documents_found": ranked_docs,
        "source": "campus_knowledge_base.json",
        "status": "success"
    }


def answer_generator_tool(question: str, intent: str, documents: List[Dict[str, Any]], status: str = "success") -> Dict[str, Any]:
    """
    Tool 3: Answer Generator Tool
    Formats a natural language response based on validated facts, adding a Human-in-the-Loop flag.
    
    Oral Defense Note (Student Explanation):
    This function acts as our response generation layer. To ensure high stability and safety,
    it implements a robust fallback policy:
    1. Strong Evidence: Formulates a natural language answer from the top approved document.
    2. Weak Evidence: Returns the safe fallback disclaimer but flags needs_human_validation = True
       so the coordinator can provide an override in the CLI.
    3. No Evidence: Returns the safe fallback disclaimer with no override required.
    """
    try:
        from src.query_router import route_query
        from src.query_understanding import analyze_query, normalize_question
        from src.evidence_gate import validate_evidence
    except ModuleNotFoundError:
        from query_router import route_query
        from query_understanding import analyze_query, normalize_question
        from evidence_gate import validate_evidence
        
    router_res = route_query(question)
    route = router_res.get("route")
    should_continue = router_res.get("should_continue", True)
    force_hitl = router_res.get("requires_human_validation", False)

    # Detect out-of-scope or privacy request early exits
    if status == "out_of_scope" or status == "personal_data_request" or not should_continue:
        return {
            "answer": router_res.get("safe_answer"),
            "needs_human_validation": False
        }

    # Validate candidates via Evidence Gate
    analysis = router_res.get("analysis", analyze_query(question))
    gate_res = validate_evidence(analysis, documents, intent)
    
    fallback_answer = (
        "I could not find reliable information about this topic in the campus knowledge base. "
        "Please contact the appropriate campus office or update the knowledge base."
    )

    evidence_level = gate_res.get("evidence_level", "none")
    approved_docs = gate_res.get("best_documents", [])

    if not gate_res.get("is_answerable") or evidence_level in ["weak", "none"] or status == "missing_entity":
        return {
            "answer": fallback_answer,
            "needs_human_validation": True
        }

    is_grade_issue = analysis.get("is_grade_issue", False)
    if is_grade_issue:
        # Strict grade appeal validation: top approved doc MUST relate to grade appeal policy
        has_grade_content = False
        if approved_docs:
            top_doc_text = normalize_question(approved_docs[0].get("title", "") + " " + approved_docs[0].get("content", ""))
            has_grade_content = any(kw in top_doc_text for kw in ["grade appeal", "wrong grade", "grade review", "academic affairs", "grade appeal procedure", "grade", "appeal"])
        if not has_grade_content:
            return {
                "answer": fallback_answer,
                "needs_human_validation": True
            }

    # Generate answer from top approved document (strong or medium evidence)
    best_doc = approved_docs[0]
    title = best_doc.get("title", "Campus Information")
    content = best_doc.get("content", "")

    # Format a professional, facts-guided response utilizing the context
    answer = f"According to campus records for '{title}':\n{content}"

    needs_validation = force_hitl or (evidence_level == "medium")

    if evidence_level == "medium":
        answer += "\n\n*(This answer should be verified by an administrator because the evidence confidence is moderate.)*"

    # Human-in-the-Loop Escalation Rules:
    # Trigger human verification if the user uses urgent/critical words indicating a conflict.
    critical_keywords = ["urgent", "wrong", "error", "appeal", "override", "problem", "fail", "missed", "reschedule", "help"]
    if force_hitl or any(word in question.lower() for word in critical_keywords):
        needs_validation = True
        answer += "\n\n*(Notice: An administrator has been notified to verify this information for your specific case.)*"

    return {
        "answer": answer,
        "needs_human_validation": needs_validation
    }


if __name__ == "__main__":
    print("==================================================")
    print("          CAMPUS SYSTEM TOOLS - UNIT TESTS        ")
    print("==================================================")

    # Test Case 1: Professor inquiry
    q1 = "Who is teaching the Big Data course?"
    print(f"\n>>> TEST CASE 1: '{q1}'")
    
    cls_res = intent_classifier_tool(q1)
    print(f"1. Classifier output: {cls_res}")
    
    if "error" not in cls_res:
        ret_res = retrieval_tool(q1, cls_res["intent"])
        print(f"2. Retrieval output (Found {len(ret_res['documents_found'])} docs):")
        if ret_res["documents_found"]:
            print(f"   Top Match: '{ret_res['documents_found'][0]['title']}' with score {ret_res['documents_found'][0]['score']}")
        
        ans_res = answer_generator_tool(q1, cls_res["intent"], ret_res["documents_found"])
        print(f"3. Answer Generator output:\n{json.dumps(ans_res, indent=2)}")

    # Test Case 2: Urgent schedule query (escalation test)
    q2 = "I missed my AI exam, how can I reschedule it?"
    print(f"\n>>> TEST CASE 2: '{q2}' (Urgent Escalation)")
    
    cls_res2 = intent_classifier_tool(q2)
    print(f"1. Classifier output: {cls_res2}")
    
    if "error" not in cls_res2:
        ret_res2 = retrieval_tool(q2, cls_res2["intent"])
        print(f"2. Retrieval output (Top Match: '{ret_res2['documents_found'][0]['title']}' with score {ret_res2['documents_found'][0]['score']} if found)")
        
        ans_res2 = answer_generator_tool(q2, cls_res2["intent"], ret_res2["documents_found"])
        print(f"3. Answer Generator output:\n{json.dumps(ans_res2, indent=2)}")
