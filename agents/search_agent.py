import time
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from states.data_state import MLState

load_dotenv()


def research_executor_agent_node(state: MLState) -> MLState:
    print("\n" + "=" * 60)
    print("RESEARCH EXECUTOR AGENT - START")
    print("=" * 60)

    start = time.time()

    validation_questions = state.get("validation_questions", {})
    questions = validation_questions.get("questions", [])
    domain = validation_questions.get("domain", "")

    print(f"\nDomain: {domain}")
    print(f"Number of questions: {len(questions)}")

    if not questions:
        print("No questions found in validation_questions")
        return state

    search_tool = TavilySearchResults(max_results=3)

    research_results = []

    for i, question in enumerate(questions, 1):
        print(f"\n{'=' * 60}")
        print(f"[SEARCH {i}/{len(questions)}]")
        print(f"Question: {question}")
        print(f"{'=' * 60}")

        try:
            print(f"Executing web search...")
            search_results = search_tool.invoke({"query": question})

            print(f"Found {len(search_results)} sources")

            sources = []
            for j, result in enumerate(search_results, 1):
                url = result.get('url', 'N/A')
                title = result.get('title', 'N/A')
                snippet = result.get('content', 'N/A')

                print(f"\n  Source {j}:")
                print(f"    Title: {title[:80]}...")
                print(f"    URL: {url}")
                print(f"    Snippet: {snippet[:150]}...")

                sources.append({
                    "url": url,
                    "title": title,
                    "snippet": snippet
                })

            research_results.append({
                "question": question,
                "sources": sources,
                "search_status": "success"
            })

            time.sleep(1)

        except Exception as e:
            print(f"[ERROR] Search failed: {str(e)}")
            research_results.append({
                "question": question,
                "sources": [],
                "search_status": "failed",
                "error": str(e)
            })

    end = time.time()
    duration = end - start

    print(f"\n{'=' * 60}")
    print(f"Research Executor completed")
    print(f"  Total questions: {len(questions)}")
    print(f"  Successful searches: {sum(1 for r in research_results if r['search_status'] == 'success')}")
    print(f"  Failed searches: {sum(1 for r in research_results if r['search_status'] == 'failed')}")
    print(f"  Duration: {duration:.2f}s")
    print("=" * 60)
    print("RESEARCH EXECUTOR AGENT - END")
    print("=" * 60 + "\n")

    return {
        "data_file_path": state.get("data_file_path", ""),
        "data_summary": state.get("data_summary", ""),
        "user_objective": state.get("user_objective", ""),
        "dataset_description": state.get("dataset_description", ""),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "debug_count": state.get("debug_count", 0),
        "dataset_name": state.get("dataset_name", ""),
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": state.get("messages", []),
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time"),
        "total_tokens": state.get("total_tokens", 0),
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": research_results,
        'search_validation_results': state.get("search_validation_results", {}),
    }