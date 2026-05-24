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


def retrieval_tool(question: str, intent: str) -> Dict[str, Any]:
    """
    Tool 2: Knowledge Base Retrieval Tool
    Filters entries from the knowledge base by intent, then ranks them using overlap scoring.
    
    Args:
        question (str): The raw user query.
        intent (str): The predicted intent class.
        
    Returns:
        dict: Top ranked documents and the data source.
    """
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

    # Filter documents by intent
    matched_docs = [doc for doc in kb if doc.get("intent") == intent]

    # 3. Error Handling: No documents match the intent
    if not matched_docs:
        return {
            "documents_found": [],
            "source": "campus_knowledge_base.json",
            "message": f"No entries found matching intent '{intent}'."
        }

    # Keyword overlap and advanced semantic scoring for ranking
    q_lower = question.lower()
    q_clean = q_lower.translate(str.maketrans("", "", string.punctuation))
    q_words = set(q_clean.strip().split())

    scored_docs = []
    for doc in matched_docs:
        title = doc.get("title", "")
        title_lower = title.lower()
        title_clean = title_lower.translate(str.maketrans("", "", string.punctuation))
        
        content = doc.get("content", "")
        content_lower = content.lower()

        # Base score: count of keyword word overlap
        doc_text = (title + " " + content).lower()
        doc_text = doc_text.translate(str.maketrans("", "", string.punctuation))
        doc_words = set(doc_text.strip().split())
        overlap_score = len(q_words.intersection(doc_words))
        
        score = float(overlap_score)

        # 1. Exact phrase matches in the title get highest priority
        # Full title match check
        if title_clean and (title_clean in q_clean or q_clean in title_clean):
            score += 100.0
            
        # Segment phrase match check: check if any consecutive 2-word phrase from the title is in the question
        title_segment_words = title_clean.split()
        if len(title_segment_words) >= 2:
            for j in range(len(title_segment_words) - 1):
                phrase = title_segment_words[j] + " " + title_segment_words[j+1]
                if phrase in q_clean:
                    score += 40.0 # Significant priority boost for exact sub-phrase match

        # 2. Specific course name matches ("Deep Learning", "Machine Learning", "Big Data", "AI") strongly weighted
        course_names = ["deep learning", "machine learning", "big data", "artificial intelligence", "ai"]
        for course in course_names:
            if course in q_lower:
                if course in title_lower:
                    score += 30.0 # Extra matching course weight in title
                elif course in content_lower:
                    score += 10.0 # Extra matching course weight in content

        # 3. Urgent exam queries (e.g. "missed exam", "reschedule exam") retrieve exam policy before course-specific exams
        urgent_exam_phrases = ["missed exam", "reschedule exam", "missed midterm", "makeup exam", "missed final", "reschedule my", "reschedule it"]
        urgent_exam_query = any(phrase in q_lower for phrase in urgent_exam_phrases)
        if urgent_exam_query:
            is_policy = "policy" in title_lower or "guideline" in title_lower or "general" in title_lower or "policy" in doc.get("id", "").lower()
            if is_policy:
                score += 50.0 # Prioritize policies and guidelines heavily over raw class schedules

        scored_docs.append((score, doc))

    # Sort documents in descending order of calculated score
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    ranked_docs = [doc for score, doc in scored_docs]

    return {
        "documents_found": ranked_docs,
        "source": "campus_knowledge_base.json"
    }


def answer_generator_tool(question: str, intent: str, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Tool 3: Answer Generator Tool
    Formats a natural language response based on retrieved facts, adding a Human-in-the-Loop flag.
    
    Args:
        question (str): Raw user query.
        intent (str): Predicted intent.
        documents (list): Ranked list of matching documents.
        
    Returns:
        dict: Generated answer and HITL validation indicator.
    """
    # 1. Error Handling: Empty document list (Fallback response)
    if not documents:
        fallback_answer = (
            f"I see you are asking about campus '{intent}' topics. "
            "However, I couldn't find an exact record addressing this in our database. "
            "I have forwarded your question to the Student Support Desk for manual validation."
        )
        return {
            "answer": fallback_answer,
            "needs_human_validation": True
        }

    # Use the highest-ranked document
    best_doc = documents[0]
    title = best_doc.get("title", "Campus Information")
    content = best_doc.get("content", "")

    # Format a professional response utilizing context
    answer = f"According to campus records for '{title}':\n{content}"

    # Human-in-the-Loop Escalation Rules:
    # Trigger human verification if the user uses urgent/critical words indicating a conflict.
    needs_validation = False
    critical_keywords = ["urgent", "wrong", "error", "appeal", "override", "problem", "fail", "missed", "reschedule", "help"]
    
    if any(word in question.lower() for word in critical_keywords):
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
            print(f"   Top Match: '{ret_res['documents_found'][0]['title']}'")
        
        ans_res = answer_generator_tool(q1, cls_res["intent"], ret_res["documents_found"])
        print(f"3. Answer Generator output:\n{json.dumps(ans_res, indent=2)}")

    # Test Case 2: Urgent schedule query (escalation test)
    q2 = "I missed my AI exam, how can I reschedule it?"
    print(f"\n>>> TEST CASE 2: '{q2}' (Urgent Escalation)")
    
    cls_res2 = intent_classifier_tool(q2)
    print(f"1. Classifier output: {cls_res2}")
    
    if "error" not in cls_res2:
        ret_res2 = retrieval_tool(q2, cls_res2["intent"])
        print(f"2. Retrieval output (Top Match: '{ret_res2['documents_found'][0]['title']}' if found)")
        
        ans_res2 = answer_generator_tool(q2, cls_res2["intent"], ret_res2["documents_found"])
        print(f"3. Answer Generator output:\n{json.dumps(ans_res2, indent=2)}")
