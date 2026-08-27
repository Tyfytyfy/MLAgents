import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from mlagents.agent_utils.search_validator_utils import create_search_validator_prompt, create_search_validator_return_state
from mlagents.state import MLState
from mlagents.utils.extract_json import extract_json_from_output

load_dotenv()


def search_validator_agent_node(state: MLState) -> MLState:
    print("\n" + "=" * 60)
    print("SEARCH VALIDATOR AGENT - START")
    print("=" * 60)

    start = time.time()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    research_results = state.get("research_results", [])
    validation_questions = state.get("validation_questions", {})
    domain = validation_questions.get("domain", "")
    feature_importance = state.get("feature_importance", {})

    print(f"\nDomain: {domain}")
    print(f" Number of research results: {len(research_results)}")

    if not research_results:
        print("No research results found")
        return state

    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
    features_to_validate = validation_questions.get("features_to_validate", [])

    print(f"\nFeatures being validated: {features_to_validate}")
    print(f"Model importance rankings:")
    for feat, imp in sorted_features:
        print(f"  {feat}: {imp:.4f}")

    prompt = create_search_validator_prompt(state, domain, sorted_features)

    print("\nCalling LLM to validate research results...")
    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content

    print(f"\nLLM RAW RESPONSE:")
    print(result[:800] + "..." if len(result) > 800 else result)

    parsed_result = extract_json_from_output(result)

    validation_results = parsed_result.get("validation_results", {})

    print(f"\nOverall Alignment: {parsed_result.get('overall_alignment', 'N/A')}")
    print(f"Red Flags: {parsed_result.get('red_flags', [])}")

    print(f"\nFEATURE VALIDATION DETAILS:")
    for feature, details in validation_results.items():
        print(f"\n  Feature: {feature}")
        print(f"    Model Rank: #{details.get('model_rank', 'N/A')}")
        print(f"    Literature Consensus: {details.get('literature_consensus', 'N/A')}")
        print(f"    Confidence: {details.get('confidence', 'N/A')}")
        print(f"    Evidence: {details.get('evidence_summary', 'N/A')[:100]}...")

    end = time.time()
    duration = end - start

    print(f"\nSearch Validator took {duration:.2f}s")
    print("=" * 60)
    print("SEARCH VALIDATOR AGENT - END")
    print("=" * 60 + "\n")

    total_tokens = response.usage_metadata.get('total_tokens', 0) if response else 0

    return create_search_validator_return_state(state, total_tokens, parsed_result)