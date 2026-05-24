"""
Orchestrator System for the Campus Q&A Assistant.

Coordinates the multi-agent reasoning flow:
1. Receives user query.
2. Triggers IntentClassificationAgent to predict question class & confidence.
3. Triggers RetrievalAgent to extract support files from the knowledge base.
4. Triggers ResponseAgent to formulate natural language answers.
5. Evaluates confidence thresholds and flags to trigger Human-in-the-Loop (HITL) validation.
6. Manages interactive human overrides and persists outcomes to 'outputs/final_answer.txt'.

Includes detailed oral defense explanation logging.
"""

import os
from typing import Dict, Any

# Robust import handling for package vs direct script executions
try:
    from src.agents import IntentClassificationAgent, RetrievalAgent, ResponseAgent
    from src.logger import log_event
except ModuleNotFoundError:
    from agents import IntentClassificationAgent, RetrievalAgent, ResponseAgent
    from logger import log_event


class CampusQAOrchestrator:
    """
    Main Orchestrator coordinating the execution of the multi-agent system.
    """
    def __init__(self):
        # Instantiate the specialist agents
        self.classifier = IntentClassificationAgent()
        self.retriever = RetrievalAgent()
        self.responder = ResponseAgent()

    def process_query(self, question: str) -> Dict[str, Any]:
        """
        Processes a student query through the entire multi-agent pipeline.
        
        Args:
            question (str): Student's input.
            
        Returns:
            dict: Pipeline results containing intent, confidence, retrieved documents,
                  final answer, and HITL indicators.
        """
        # A. Validate input
        if not question or not question.strip():
            return {
                "status": "error",
                "message": "Empty query provided."
            }

        # B. Normalize and analyze query
        try:
            from src.query_understanding import analyze_query
            from src.query_router import route_query
            from src.evidence_gate import validate_evidence
        except ModuleNotFoundError:
            from query_understanding import analyze_query
            from query_router import route_query
            from evidence_gate import validate_evidence

        analysis = analyze_query(question)
        norm_q = analysis.get("normalized_question", "")
        detected_entities = analysis.get("detected_entities", [])
        req_info_type = analysis.get("requested_info_type", "unknown")

        # C. Route out-of-scope and personal-data requests immediately
        router_res = route_query(question)
        route = router_res.get("route")
        should_continue = router_res.get("should_continue", True)
        force_hitl = router_res.get("requires_human_validation", False)

        log_event("Orchestrator", "start_pipeline", "success", {"question": question, "analysis": analysis})

        if not should_continue:
            final_answer = router_res.get("safe_answer")
            
            # Log early routing intercept
            log_event(
                agent="Orchestrator",
                action="query_router_intercept",
                status=route,
                details={
                    "question": question,
                    "reasons": router_res.get("reasons", [])
                }
            )

            # Write to final_answer.txt (for compatibility)
            os.makedirs("outputs", exist_ok=True)
            with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                f.write(final_answer)

            # E. Run structured JSON log for early exits
            self.write_execution_json_log(
                original_question=question,
                normalized_question=norm_q,
                detected_entities=detected_entities,
                requested_info_type=req_info_type,
                route_decision=route,
                predicted_intent=route,
                confidence=0.0,
                retrieval_candidate_scores=[],
                evidence_gate_decision={
                    "is_answerable": False,
                    "evidence_level": "none",
                    "reason": "Routed to early exit fallback"
                },
                hitl_decision={
                    "hitl_triggered": False,
                    "reason": "Early exit direct bypass"
                },
                final_answer=final_answer
            )

            return {
                "status": route,
                "intent": route,
                "confidence": 0.0,
                "documents": [],
                "answer": final_answer,
                "hitl_triggered": False,
                "needs_human_validation": False
            }

        intent = "general"
        confidence = 0.0
        retrieval_scores = []
        best_docs = []
        is_answerable = False
        evidence_level = "none"
        gate_reason = "No evidence validated"

        try:
            # D. Run PyTorch intent classifier only if allowed
            cls_out = self.classifier.run(question)
            if cls_out["status"] == "success":
                intent = cls_out["intent"]
                confidence = cls_out["confidence"]
                log_event("Orchestrator", "intent_classified", "success", {
                    "intent": intent, 
                    "confidence": confidence
                })
            else:
                log_event("Orchestrator", "classification_failed", "error", {"error": cls_out.get("message")})

            # E. Run hybrid retrieval
            ret_out = self.retriever.run(question, intent)
            ret_docs = []
            ret_status = ret_out.get("status", "success")
            if ret_status in ["success", "missing_entity"]:
                ret_docs = ret_out.get("documents", [])
                retrieval_scores = [{"id": d.get("id"), "score": d.get("score"), "title": d.get("title")} for d in ret_docs]
                log_event("Orchestrator", "documents_retrieved", "success", {
                    "count": len(ret_docs),
                    "status": ret_status
                })
            else:
                log_event("Orchestrator", "retrieval_failed", "error", {"error": ret_out.get("message")})

            # F. Run Evidence Gate
            analysis["retrieval_status"] = ret_status
            gate_res = validate_evidence(analysis, ret_docs, intent)
            is_answerable = gate_res.get("is_answerable", False)
            best_docs = gate_res.get("best_documents", [])
            evidence_level = gate_res.get("evidence_level", "none")
            gate_reason = gate_res.get("reason", "")
            gate_confidence = gate_res.get("confidence", 0.0)
            
            log_event("Orchestrator", "evidence_gated", "success", {
                "is_answerable": is_answerable,
                "evidence_level": evidence_level,
                "reason": gate_reason
            })

            # G. Generate answer only from validated evidence
            resp_out = self.responder.run(question, intent, best_docs, status=ret_status)
            if resp_out["status"] == "success":
                answer = resp_out["answer"]
                needs_human = resp_out["needs_human_validation"]
                log_event("Orchestrator", "response_synthesized", "success", {
                    "needs_human_validation": needs_human
                })
            else:
                log_event("Orchestrator", "generation_failed", "error", {"error": resp_out.get("message")})
                answer = (
                    "I could not find reliable information about this topic in the campus knowledge base. "
                    "Please contact the appropriate campus office or update the knowledge base."
                )
                needs_human = True

            # H. Trigger HITL if:
            # - sensitive academic case
            # - low classifier confidence (< 0.65)
            # - weak evidence (evidence_level == "weak")
            # - medium evidence (evidence_level == "medium")
            # - missing reliable information (is_answerable == False)
            low_confidence = confidence < 0.65
            weak_evidence = evidence_level == "weak"
            medium_evidence = evidence_level == "medium"
            missing_evidence = not is_answerable
            
            trigger_hitl = force_hitl or low_confidence or weak_evidence or medium_evidence or missing_evidence or needs_human

            final_answer = answer
            validation_details = {
                "triggered_by_confidence": low_confidence,
                "triggered_by_sensitive_case": force_hitl,
                "triggered_by_weak_evidence": weak_evidence,
                "triggered_by_medium_evidence": medium_evidence,
                "triggered_by_missing_evidence": missing_evidence,
                "triggered_by_agent": needs_human,
                "confidence_score": confidence
            }

            if trigger_hitl:
                log_event("Orchestrator", "hitl_triggered", "pending", validation_details)
                print("\n" + "!" * 58)
                print(" [!] HUMAN-IN-THE-LOOP (HITL) VALIDATION REQUIRED ")
                if low_confidence:
                    print(f"  - Cause: Low Neural Classifier Confidence ({confidence*100:.2f}% < 65.00%)")
                if force_hitl:
                    print(f"  - Cause: Sensitive academic issue detected ({analysis.get('requested_info_type')}).")
                if weak_evidence:
                    print(f"  - Cause: Weak evidence matched (score below strong threshold).")
                if medium_evidence:
                    print(f"  - Cause: Medium evidence matched (requires validation).")
                if missing_evidence:
                    print(f"  - Cause: Missing reliable information (evidence rejected by gate).")
                if needs_human and not (low_confidence or force_hitl or weak_evidence or medium_evidence or missing_evidence):
                    print("  - Cause: ResponseAgent proactive safety trigger.")
                print("!" * 58)
                print(f"\nGenerated answer draft:\n---\n{answer}\n---")

                # Interactive prompt for the coordinator
                approved = None
                while approved not in ["yes", "no", "y", "n"]:
                    approved = input("Approve this answer? (yes/no): ").strip().lower()

                if approved in ["yes", "y"]:
                    log_event("Orchestrator", "hitl_approved", "success", {"answer": final_answer})
                    print("[OK] Answer approved directly.")
                else:
                    print("\nEnter the corrected answer text to override the draft:")
                    corrected = input("> ").strip()
                    if corrected:
                        final_answer = corrected
                        log_event("Orchestrator", "hitl_corrected", "success", {
                            "original_draft": answer,
                            "corrected_response": final_answer
                        })
                        print("[OK] Correction recorded and locked.")
                    else:
                        final_answer = (
                            "I could not find reliable information about this topic in the campus knowledge base. "
                            "Please contact the appropriate campus office or update the knowledge base."
                        )
                        log_event("Orchestrator", "empty_human_correction", "warning", {
                            "original_draft": answer,
                            "final_fallback_used": final_answer
                        })
                        print("[INFO] Empty correction submitted. Falling back to safe standard disclaimer.")

            # Save final answer
            os.makedirs("outputs", exist_ok=True)
            with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                f.write(final_answer)

            # I. Run structured JSON log for query execution
            self.write_execution_json_log(
                original_question=question,
                normalized_question=norm_q,
                detected_entities=detected_entities,
                requested_info_type=req_info_type,
                route_decision=route,
                predicted_intent=intent,
                confidence=confidence,
                retrieval_candidate_scores=retrieval_scores,
                evidence_gate_decision={
                    "is_answerable": is_answerable,
                    "evidence_level": evidence_level,
                    "reason": gate_reason,
                    "confidence": gate_confidence,
                    "used_validated_evidence": is_answerable and ("I could not find reliable information" not in final_answer)
                },
                hitl_decision={
                    "hitl_triggered": trigger_hitl,
                    "details": validation_details
                },
                final_answer=final_answer
            )

            return {
                "status": "success",
                "intent": intent,
                "confidence": confidence,
                "documents": best_docs,
                "answer": final_answer,
                "hitl_triggered": trigger_hitl
            }

        except Exception as e:
            error_msg = f"Orchestration pipeline exception: {str(e)}"
            log_event("Orchestrator", "pipeline_failed", "error", {"error": error_msg})
            return {
                "status": "error",
                "message": error_msg
            }

    def write_execution_json_log(self, **kwargs) -> None:
        """
        Appends a structured JSON execution log line to logs/query_execution.jsonl.
        """
        import json
        from datetime import datetime
        log_data = {
            "timestamp": datetime.now().isoformat(),
            **kwargs
        }
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join("logs", "query_execution.jsonl")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_data) + "\n")
        except Exception as e:
            print(f"[WARNING] Failed to write JSON query execution log: {e}")
