import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from mlagents.agent_utils.question_generation_utils import create_question_generation_prompt, \
    create_question_generation_return_state
from mlagents.state import MLState
from mlagents.utils.extract_json import extract_json_from_output
from mlagents.utils.extract_text import get_execution_results_from_messages

load_dotenv()


def question_generator_agent_node(state: MLState) -> MLState:
    print("\n" + "=" * 60)
    print("QUESTION GENERATOR AGENT - START")
    print("=" * 60)

    start = time.time()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    execution_results = get_execution_results_from_messages(state.get("messages", []))
    feature_importance = execution_results.get("feature_importance", {})

    if feature_importance:
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        for feat, imp in sorted_features:
            print(f"  {feat}: {imp:.4f}")
    else:
        print("  No feature importance available")
        sorted_features = []

    prompt = create_question_generation_prompt(state, sorted_features)

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print(f"\n[LLM RAW RESPONSE]:")
    print(result[:500] + "..." if len(result) > 500 else result)

    parsed_result = extract_json_from_output(result)

    print(f"\nDomain: {parsed_result.get('domain', 'N/A')}")
    print(f"Context: {parsed_result.get('dataset_context', 'N/A')[:100]}...")
    print(f"\nGenerated Questions:")
    for i, q in enumerate(parsed_result.get('questions', []), 1):
        print(f"  {i}. {q}")

    print(f"\nFeatures to Validate: {parsed_result.get('features_to_validate', [])}")

    end = time.time()
    duration = end - start

    print(f"\nQuestion Generator took {duration:.2f}s")
    print("=" * 60)
    print("QUESTION GENERATOR AGENT - END")
    print("=" * 60 + "\n")

    total_tokens = response.usage_metadata.get('total_tokens', 0) if response else 0

    return create_question_generation_return_state(state, total_tokens, feature_importance, parsed_result)