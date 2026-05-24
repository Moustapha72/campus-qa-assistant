"""
Multi-Agent Layer for the Campus Q&A Assistant.

Implements the specialist agent nodes as reusable Python classes:
1. IntentClassificationAgent: Analyzes queries to determine class intent.
2. RetrievalAgent: Searches knowledge database and filters by intent.
3. ResponseAgent: Synthesizes final drafts and handles HITL triggers.

Uses clean Object-Oriented design with exception handling and status dictionaries.
"""

from typing import List, Dict, Any

# Robust import handling for package vs direct script executions
try:
    from src.tools import intent_classifier_tool, retrieval_tool, answer_generator_tool
except ModuleNotFoundError:
    from tools import intent_classifier_tool, retrieval_tool, answer_generator_tool


class BaseAgent:
    """
    Base Agent Template.
    Provides standard attributes (name, role) and defines the run interface.
    """
    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role

    def run(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Executes the agent's core task. Must be overridden by subclasses.
        """
        raise NotImplementedError("Subclasses must implement the run() method.")


class IntentClassificationAgent(BaseAgent):
    """
    Specialist Agent 1: Intent Classification Agent.
    Responsible for interpreting user queries and detecting intent using the PyTorch model.
    """
    def __init__(self):
        super().__init__(
            name="Intent Classification Specialist",
            role="Identifies student question intent (exam, professor, location, course, registration, general)."
        )

    def run(self, question: str) -> Dict[str, Any]:
        """
        Runs intent classification on a question.
        
        Args:
            question (str): Student's input.
        Returns:
            dict: Structured status dictionary with predicted intent.
        """
        try:
            # Execute PyTorch inference tool
            classification = intent_classifier_tool(question)
            
            # Propagate tool errors
            if "error" in classification:
                return {
                    "status": "error",
                    "agent": self.name,
                    "message": classification["error"]
                }
                
            return {
                "status": "success",
                "agent": self.name,
                "intent": classification["intent"],
                "confidence": classification["confidence"]
            }
        except Exception as e:
            return {
                "status": "error",
                "agent": self.name,
                "message": f"Exception during classification: {str(e)}"
            }


class RetrievalAgent(BaseAgent):
    """
    Specialist Agent 2: Knowledge Retrieval Agent.
    Responsible for extracting and ranking relevant records from the JSON database.
    """
    def __init__(self):
        super().__init__(
            name="Knowledge Retrieval Specialist",
            role="Retrieves relevant documents from the campus database based on predicted intent."
        )

    def run(self, question: str, intent: str) -> Dict[str, Any]:
        """
        Retrieves relevant documents for a given intent and question.
        
        Args:
            question (str): Student's raw question.
            intent (str): The predicted intent label.
        Returns:
            dict: Structured status dictionary with matching ranked documents.
        """
        try:
            # Query the database retrieval tool
            retrieval_res = retrieval_tool(question, intent)
            
            # Propagate database/JSON parser errors
            if "error" in retrieval_res:
                return {
                    "status": "error",
                    "agent": self.name,
                    "message": retrieval_res["error"]
                }
                
            retrieval_status = retrieval_res.get("status", "success")
            return {
                "status": retrieval_status,
                "agent": self.name,
                "documents": retrieval_res["documents_found"],
                "source": retrieval_res["source"]
            }
        except Exception as e:
            return {
                "status": "error",
                "agent": self.name,
                "message": f"Exception during retrieval: {str(e)}"
            }


class ResponseAgent(BaseAgent):
    """
    Specialist Agent 3: Response Generation Agent.
    Responsible for formatting natural language answers and enforcing safety escalations (HITL).
    """
    def __init__(self):
        super().__init__(
            name="Response Synthesis Specialist",
            role="Formulates accurate student answers and evaluates the need for Human-in-the-Loop validation."
        )

    def run(self, question: str, intent: str, documents: List[Dict[str, Any]], status: str = "success") -> Dict[str, Any]:
        """
        Synthesizes a response using the retrieved documents.
        
        Args:
            question (str): Student's question.
            intent (str): Predicted intent class.
            documents (list): List of retrieved and ranked document dictionaries.
            status (str): Retrieval execution status.
        Returns:
            dict: Structured status dictionary containing the draft answer and HITL flag.
        """
        try:
            # Format answer and check safety keywords using the generator tool
            generation = answer_generator_tool(question, intent, documents, status)
            
            return {
                "status": "success",
                "agent": self.name,
                "answer": generation["answer"],
                "needs_human_validation": generation["needs_human_validation"]
            }
        except Exception as e:
            return {
                "status": "error",
                "agent": self.name,
                "message": f"Exception during answer generation: {str(e)}"
            }


if __name__ == "__main__":
    print("==================================================")
    print("        CAMPUS MULTI-AGENT LAYER - UNIT TESTS     ")
    print("==================================================")

    # 1. Instantiate the specialist agents
    classifier_agent = IntentClassificationAgent()
    retrieval_agent = RetrievalAgent()
    response_agent = ResponseAgent()

    test_questions = [
        "What are Professor Smith's office hours?",
        "Help! I need to reschedule my final exam, I was sick!",
        "How do I connect my phone to the campus wifi?"
    ]

    for i, q in enumerate(test_questions, 1):
        print(f"\n>>> TEST RUN {i}: '{q}'")
        
        # Step A: Intent Classification Specialist execution
        intent_out = classifier_agent.run(q)
        print(f"   [1] {classifier_agent.name} Output:\n       {intent_out}")
        
        if intent_out["status"] == "success":
            predicted_intent = intent_out["intent"]
            
            # Step B: Knowledge Retrieval Specialist execution
            retrieval_out = retrieval_agent.run(q, predicted_intent)
            docs_found = retrieval_out.get("documents", [])
            print(f"   [2] {retrieval_agent.name} Output: Found {len(docs_found)} documents.")
            
            # Step C: Response Synthesis Specialist execution
            response_out = response_agent.run(q, predicted_intent, docs_found)
            print(f"   [3] {response_agent.name} Output:")
            print(f"       Answer:\n\"\"\"\n{response_out.get('answer')}\n\"\"\"")
            print(f"       Needs HITL Validation: {response_out.get('needs_human_validation')}")
        else:
            print("   Execution aborted due to Classification Agent error.")
