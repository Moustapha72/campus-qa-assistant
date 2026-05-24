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
        # Validate input
        if not question or not question.strip():
            return {
                "status": "error",
                "message": "Empty query provided."
            }

        # Log initiation of workflow
        log_event("Orchestrator", "start_pipeline", "success", {"question": question})

        try:
            # ---------------------------------------------------------
            # Agent Phase 1: Intent Classification
            # ---------------------------------------------------------
            cls_out = self.classifier.run(question)
            if cls_out["status"] != "success":
                log_event("Orchestrator", "classification_failed", "error", {"error": cls_out["message"]})
                return cls_out

            intent = cls_out["intent"]
            confidence = cls_out["confidence"]
            log_event("Orchestrator", "intent_classified", "success", {
                "intent": intent, 
                "confidence": confidence
            })

            # ---------------------------------------------------------
            # Agent Phase 2: Information Retrieval
            # ---------------------------------------------------------
            ret_out = self.retriever.run(question, intent)
            if ret_out["status"] != "success":
                log_event("Orchestrator", "retrieval_failed", "error", {"error": ret_out["message"]})
                return ret_out

            documents = ret_out["documents"]
            log_event("Orchestrator", "documents_retrieved", "success", {
                "count": len(documents)
            })

            # ---------------------------------------------------------
            # Agent Phase 3: Response Synthesis
            # ---------------------------------------------------------
            resp_out = self.responder.run(question, intent, documents)
            if resp_out["status"] != "success":
                log_event("Orchestrator", "generation_failed", "error", {"error": resp_out["message"]})
                return resp_out

            answer = resp_out["answer"]
            needs_human = resp_out["needs_human_validation"]
            log_event("Orchestrator", "response_synthesized", "success", {
                "needs_human_validation": needs_human
            })

            # ---------------------------------------------------------
            # Human-in-the-Loop (HITL) Verification Policies
            # ---------------------------------------------------------
            # Trigger rule: Low classification confidence (< 0.65) OR ResponseAgent risk trigger
            low_confidence = confidence < 0.65
            trigger_hitl = needs_human or low_confidence

            final_answer = answer
            validation_details = {
                "triggered_by_agent": needs_human,
                "triggered_by_confidence": low_confidence,
                "confidence_score": confidence
            }

            if trigger_hitl:
                # Log initiation of human validation block
                log_event("Orchestrator", "hitl_triggered", "pending", validation_details)
                
                print("\n" + "!" * 58)
                print(" ⚠️  HUMAN-IN-THE-LOOP (HITL) VALIDATION REQUIRED ")
                if low_confidence:
                    print(f" 👉 Cause: Low Neural Classifier Confidence ({confidence*100:.2f}% < 65.00%)")
                if needs_human:
                    print(" 👉 Cause: Urgent context indicators or missing database records.")
                print("!" * 58)
                print(f"\nGenerated answer draft:\n---\n{answer}\n---")

                # Interactive prompt for the coordinator
                approved = None
                while approved not in ["yes", "no", "y", "n"]:
                    approved = input("Approve this answer? (yes/no): ").strip().lower()

                if approved in ["yes", "y"]:
                    log_event("Orchestrator", "hitl_approved", "success", {"answer": final_answer})
                    print("✅ Answer approved directly.")
                else:
                    # Gather supervisor correction
                    print("\nEnter the corrected answer text to override the draft:")
                    corrected = input("> ").strip()
                    if corrected:
                        final_answer = corrected
                    
                    log_event("Orchestrator", "hitl_corrected", "success", {
                        "original_draft": answer,
                        "corrected_response": final_answer
                    })
                    print("✅ Correction recorded and locked.")

                # Save final answer to files
                os.makedirs("outputs", exist_ok=True)
                with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                    f.write(final_answer)

            else:
                # Direct validation bypass when classifier confidence is high & no agent flags were raised
                log_event("Orchestrator", "direct_approval", "success", {"answer": final_answer})
                os.makedirs("outputs", exist_ok=True)
                with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                    f.write(final_answer)

            return {
                "status": "success",
                "intent": intent,
                "confidence": confidence,
                "documents": documents,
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
