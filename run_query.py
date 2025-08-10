import os
import re
from typing import Dict
from sentence_transformers import SentenceTransformer
from retriever import GRERetriever
from answer import GREAnswerer  # Keeping your existing dependency
from tc_solver import GRETCSolver
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_TC_QUESTION = """The wayfarer, with no companion but his staff, paused to exchange a word with the innkeeper so that the sense of (i) ____________ might not utterly overwhelm him before he could reach the first house in the valley.

A. rancor
B. fatigue
C. seclusion
D. camaraderie
E. companionship"""

def is_question_solving(question: str) -> bool:
    """Enhanced detection for ANY choice format"""
    has_blanks = bool(re.search(r'_+|\(i\)|\(ii\)|\(iii\)|\(A\)|\(B\)|\(C\)|\(D\)|\(E\)', question))
    
    # Enhanced choice detection - supports ALL formats
    choice_patterns = [
        r'\([A-E]\)',                    # (A) format
        r'(^|\n)\s*[A-E][\.\)]\s',      # A. or A) format
        r'(^|\n)\s*[A-E]:\s',           # A: format
        r'(^|\n)\s*[A-E]\]\s',          # A] format
        r'(^|\n)\s*[A-E]-\s',           # A- format
        r'(^|\n)\s*[A-E]\s+[a-zA-Z]',   # A followed by space and letter
    ]
    
    has_choices = any(bool(re.search(pattern, question, re.MULTILINE)) for pattern in choice_patterns)

    solving_keywords = ['solve', 'answer', 'choose', 'select', 'complete', 'fill in', 'blank', 'question:', 'passage:']
    has_solving_keywords = any(keyword in question.lower() for keyword in solving_keywords)

    strategy_keywords = ['how do i', 'what is', 'explain', 'strategy', 'approach', 'framework', 'method', 'technique', 'trap', 'clue']
    has_strategy_keywords = any(keyword in question.lower() for keyword in strategy_keywords)

    if has_blanks or has_choices:
        return True
    elif has_solving_keywords and not has_strategy_keywords:
        return True
    else:
        return False

def format_result_output(result: Dict) -> None:
    """Enhanced result formatting"""
    if not result:
        print("❌ No result returned")
        return

    answer = result.get('answer', None)
    if answer:
        print("\n✅ **Answer:**")
        print("-" * 60)
        print(answer)
        print("-" * 60)
    else:
        print("❌ No answer found in result dictionary.")

    mode = result.get('mode', 'unknown')
    if mode == 'solving':
        final_choice = result.get('final_choice', None)
        if final_choice and final_choice != "Unable to extract final choice":
            print(f"\n🎯 **Final Answer: {final_choice}**")

        choices = result.get('available_choices', [])
        if choices:
            if isinstance(choices[0], list):
                # Multi-blank format
                for i, choice_list in enumerate(choices):
                    print(f"📝 Blank {i+1} Choices: {', '.join(choice_list)}")
            else:
                print(f"📝 Choices: {', '.join(choices)}")

        structure = result.get('detected_structure', {})
        if structure:
            framework = structure.get('suggested_framework', 'Unknown')
            confidence = structure.get('confidence', 0)
            print(f"🏗️ Detected Framework: {framework} (confidence: {confidence:.2f})")

    elif mode == 'explaining':
        confidence = result.get('confidence', 'unknown')
        print(f"\n📘 Strategy Explanation Confidence: {confidence}")

    # Method used (for hybrid solver)
    if 'method_used' in result:
        method = result['method_used']
        print(f"🧠 Method Used: {method.title()}")

    # Enhanced complexity analysis display
    if 'complexity_analysis' in result:
        complexity = result['complexity_analysis']
        print(f"📊 Complexity: {complexity.get('complexity_level', 'unknown')} (score: {complexity.get('total_score', 0)})")
        if 'factors' in complexity:
            print(f"   Factors: {', '.join(complexity['factors'])}")

    print(f"\n📊 Meta:")
    print(f"• Chunks used: {result.get('chunks_used', 0)}")
    print(f"• Framework types: {', '.join(result.get('framework_types', []))}")
    sim = result.get('avg_similarity', None)
    if sim is not None:
        print(f"• Average similarity: {sim:.3f}")

class GREQueryApp:
    def __init__(self):
        print("🚀 Initializing GRE Verbal RAG App...")
        
        # Try to fetch API key from environment (SECURE METHOD)
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key and len(api_key) > 20:
            print("✅ OpenAI API key found in environment")
        else:
            print("⚠️ No OpenAI API key found - will use rule-based fallback")
            api_key = None

        try:
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self.retriever = GRERetriever(
                "/Users/priyaphadtare/Documents/GRE App Project/GRE_Frameworks_Cheatcodes/Frameworks/debug_chunks/vectorized/embeddings.npz",
                "/Users/priyaphadtare/Documents/GRE App Project/GRE_Frameworks_Cheatcodes/Frameworks/debug_chunks/vectorized/metadata.json"
            )
            
            # Keeping your existing dependency
            self.answerer = GREAnswerer()
            
            # Enhanced solver initialization
            self.tc_solver = GRETCSolver(api_key=api_key)
            
            print("✅ App initialized successfully!")
            
            stats = self.retriever.get_framework_stats()
            print(f"📚 Available frameworks: {', '.join(stats['available_frameworks'])}")
            print(f"📊 Total chunks: {stats['total_chunks']}")
            
        except Exception as e:
            print(f"❌ Initialization failure: {e}")
            raise

    def query(self, question: str, top_k: int = 6) -> Dict:
        """Enhanced query processing"""
        print(f"🔍 Processing question: {question[:80]}...")
        
        try:
            if is_question_solving(question):
                # TC Question Solving
                context_chunks = self.retriever.enhanced_tc_query(question, self.embedder, top_k=top_k*2, tc_mode=True)
                print(f"🎯 TC retrieval found {len(context_chunks)} chunks")
                
                # Use the solve method from tc_solver
                result = self.tc_solver.solve(question, context_chunks, mode="auto")
                result['mode'] = 'solving'
                
                # Add metadata
                result['chunks_used'] = len(context_chunks)
                result['framework_types'] = list(set(chunk.get('framework_type', 'unknown') for chunk in context_chunks))
                if context_chunks:
                    result['avg_similarity'] = sum(chunk.get('similarity_score', 0) for chunk in context_chunks) / len(context_chunks)
                
            else:
                # Strategy/Explanation
                context_chunks = self.retriever.query(question, self.embedder, top_k=top_k)
                print(f"📖 Strategy retrieval found {len(context_chunks)} chunks")
                
                result = self.answerer.generate_answer(question, context_chunks)
                result['mode'] = 'explaining'

            return result

        except Exception as e:
            print(f"❌ Query error: {e}")
            return {
                'answer': f"❌ Query failed: {e}",
                'confidence': 'error',
                'mode': 'error',
                'chunks_used': 0,
                'framework_types': []
            }

if __name__ == "__main__":
    app = GREQueryApp()
    
    print("\n📥 Enter your GRE question (press Enter to use default TC example):\n")
    user_input = input(">>> ").strip()
    
    question = user_input if user_input else DEFAULT_TC_QUESTION
    
    if not user_input:
        print("⚠️ No input received — using default GRE TC question.\n")
    
    res = app.query(question)
    format_result_output(res)
