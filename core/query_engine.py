"""
Query understanding and expansion module.
Classifies user queries into semantic research intents, recognizes instruction styles,
and internally expands queries with academic synonyms and section targets.
"""

import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

QUERY_CATEGORIES = (
    "Summary",
    "Explanation",
    "Contribution",
    "Architecture",
    "Dataset",
    "Evaluation",
    "Methodology",
    "Training",
    "Equations",
    "Limitations",
    "Future work",
    "Motivation",
    "Figure/Table explanation",
    "Comparison",
    "Citation lookup",
    "General",
)


def get_query_intent_and_format(query: str) -> Dict[str, Any]:
    """
    Comprehensive query analysis inferring category, automatic expansion,
    prioritized sections, and required output formatting.
    """
    q_lower = query.lower()

    category = "General"
    format_instruction = "Synthesize the relevant chunks into a coherent, concise answer. Do not answer chunk by chunk. Remove duplicate sentences."
    prioritized_sections = ["Abstract", "Introduction", "Methodology", "Evaluation", "Conclusion"]
    expansions = []

    # 1. Detect Intent Category & Rules (Requirement 6, 9, 14)
    if re.search(r'\b(compare|versus|vs|diff|difference|between|which paper performs better|which approach scales better|which paper is more computationally efficient|scales better|computationally efficient)\b', q_lower):
        category = "Comparison"
        expansions.append("comparison differences benchmark performance methodology architecture results")
        prioritized_sections = ["Abstract", "Introduction", "Related Work", "Methodology", "Architecture", "Experiments", "Results", "Discussion", "Limitations", "Conclusion", "Appendix", "Figure captions", "Table captions"]
        if "figure" in q_lower or "table" in q_lower:
            expansions.append("figure table caption methodology results visualization setup")
        if "dataset" in q_lower:
            expansions.append("datasets corpus training data benchmark evaluation set")
        if "limitation" in q_lower or "weakness" in q_lower:
            expansions.append("limitations drawbacks weaknesses constraints challenges")
        if "hyperparameter" in q_lower or "parameter" in q_lower:
            expansions.append("hyperparameters optimizer epochs learning rate batch size dropout setup")
        if "future" in q_lower:
            expansions.append("future work extensions open questions next steps directions")
    elif re.search(r'\b(explain simply|eli5|beginner|simple explanation|teach me|like i\'m five|like i am five|explain like)\b', q_lower):
        category = "Explanation"
        expansions.append("Abstract Introduction Conclusion simple language background intuitive overview")
        format_instruction = "Explain the paper in simple language accessible to a beginner using Abstract, Introduction, and Conclusion."
    elif re.search(r'\b(summarize|summary|overview|about|abstract|tl;dr|brief|key points|main idea|5 point|5-point|bullet summary|takeaways|remember)\b', q_lower):
        category = "Summary"
        expansions.append("Abstract Introduction Conclusion overview key findings background results summary takeaways")
        prioritized_sections = ["Abstract", "Introduction", "Conclusion"]
        format_instruction = "Return exactly 5 concise bullet points summarizing the paper."
    elif re.search(r'\b(contribution|contributions|novelty|novel|key idea|propose|proposed|innovation|what is new|table of contributions|claiming|claims|claim)\b', q_lower):
        category = "Contribution"
        expansions.append("main contribution novelty proposed method innovation innovations table claims")
        prioritized_sections = ["Abstract", "Introduction", "Conclusion"]
        format_instruction = "Return a markdown table with exactly these headers: | Contribution | Description |"
    elif re.search(r'\b(inspired|motivation|problem is solved|problem does the paper solve|problem solved|problem)\b', q_lower):
        category = "Motivation"
        expansions.append("motivation challenge problem addressed issue inspired objective background")
        prioritized_sections = ["Introduction", "Abstract"]
        format_instruction = "Explain the motivation and the core problem solved by this research."
    elif re.search(r'\b(architecture|model architecture|network|design|pipeline|layers|transformer|encoder|decoder|structure|mechanism)\b', q_lower):
        category = "Architecture"
        expansions.append("architecture model network layers structure design mechanism components framework")
        prioritized_sections = ["Architecture", "Model", "Framework", "Design", "Methodology"]
        format_instruction = "Return a structured list of architectural components formatted as:\nComponent\nPurpose"
    elif re.search(r'\b(objective|objectives|pre-training objective|pre-training objectives|pre-training task|pre-training tasks|nsp|mlm|masked lm|next sentence prediction|task #1|task #2)\b', q_lower):
        category = "Pre-training Objectives"
        expansions.append("pre-training objectives tasks Masked LM MLM Next Sentence Prediction NSP bidirectional task #1 task #2")
        prioritized_sections = ["Methodology", "Pre-training", "Experiments", "Introduction"]
        format_instruction = "Return a structured explanation of the pre-training objectives and tasks."
    elif re.search(r'\b(training|fine tuning|pre training|optimization|optimizer|learning schedule|hyperparameters|parameters tuned|tuned|epochs|batch size|dropout)\b', q_lower):
        category = "Training"
        expansions.append("training optimization optimizer learning schedule hyperparameters epochs batch size dropout setup")
        prioritized_sections = ["Training", "Optimization", "Hyperparameters", "Methodology", "Experiments"]
        format_instruction = "Return a clear structured summary of the training procedure and hyperparameters."
    elif re.search(r'\b(equation|equations|formula|loss|learning rate equation|masked loss|cross entropy)\b', q_lower):
        category = "Equations"
        expansions.append("equation formula loss function learning rate objective mathematical formulation")
        prioritized_sections = ["Equation blocks", "Training", "Methodology"]
        format_instruction = "Highlight and explain the key equations, formulas, and objective functions."
    elif re.search(r'\b(data|dataset|datasets|corpus|benchmark|training set|test set|pre-training data)\b', q_lower):
        category = "Dataset"
        expansions.append("datasets corpus training data benchmark evaluation set preparation size")
        prioritized_sections = ["Dataset", "Experiments"]
        format_instruction = "Return a structured breakdown covering:\nDataset\nSize\nPurpose"
    elif re.search(r'\b(results|evaluation|eval|metric|metrics|accuracy|bleu|f1|score|performance|outperform|better|baselines|ablation|experiments)\b', q_lower):
        category = "Evaluation"
        expansions.append("evaluation metrics accuracy BLEU F1 score benchmark empirical results state-of-the-art baselines ablation better")
        prioritized_sections = ["Results", "Experiments", "Tables", "Evaluation"]
        format_instruction = "Return the empirical results formatted clearly highlighting:\nMetric\nValue"
    elif re.search(r'\b(limitation|limitations|weakness|weaknesses|drawback|drawbacks|constraint|fails|failure)\b', q_lower):
        category = "Limitations"
        expansions.append("limitations drawbacks weaknesses constraints challenges failure cases scope restrictions discussion")
        prioritized_sections = ["Discussion", "Conclusion", "Limitations"]
        format_instruction = "Return a concise bulleted list of limitations and drawbacks."
    elif re.search(r'\b(future|next steps|open questions|future work|direction|directions|suggested)\b', q_lower):
        category = "Future work"
        expansions.append("future work extensions open questions next steps directions future prospects conclusion")
        prioritized_sections = ["Conclusion", "Future Work"]
        format_instruction = "Return a concise bulleted list of suggested future work and directions."
    elif re.search(r'\b(figure|table)\b', q_lower):
        category = "Figure/Table explanation"
        expansions.append("figure table results visualization setup comparison data illustration")
        prioritized_sections = ["Experiments", "Results", "Evaluation", "Methodology"]
        format_instruction = "Provide a clear, detailed explanation of the referenced table or figure."
    elif re.search(r'\b(example|examples|illustration|illustrate|ablation|appendix|details)\b', q_lower):
        category = "Methodology"
        expansions.append("example illustration ablation appendix additional details procedure")
        prioritized_sections = ["Appendix", "Methodology", "Experiments", "Introduction"]
        format_instruction = "Return a clear explanation with concrete examples from the paper."
    elif re.search(r'\b(method|methodology|approach|procedure|algorithm|assumptions|computational complexity|complexity)\b', q_lower):
        category = "Methodology"
        expansions.append("methodology approach algorithm setup details procedure framework implementation assumptions complexity")
        prioritized_sections = ["Method", "Implementation", "Training", "Experiments", "Methodology", "Appendix"]
        format_instruction = "Return a clear numbered sequence of steps:\n1.\n2.\n3.\nexplaining the methodology."

    # 2. Automatic Query Rewriting / Expansion logic (Requirement 5)
    expanded_query = query
    if "explain like i'm a beginner" in q_lower or "explain simply" in q_lower or "eli5" in q_lower:
        expanded_query = f"{query} Explain the paper in simple language using Abstract + Introduction + Conclusion."
    elif "5 point summary" in q_lower or "5-point summary" in q_lower or "give summary" in q_lower:
        expanded_query = f"{query} Summarize Abstract + Introduction + Conclusion into 5 bullets."
    elif "table of contributions" in q_lower or "what is new" in q_lower or "novelty" in q_lower:
        expanded_query = f"{query} Extract author contributions and produce markdown table innovation novelty."
    elif "learning rate equation" in q_lower or "equation" in q_lower:
        expanded_query = f"{query} Search equations + optimizer + learning rate schedule formula loss."
    elif "hyperparameters" in q_lower or "parameters tuned" in q_lower:
        expanded_query = f"{query} Search optimizer, epochs, learning rate, batch size, dropout training setup."
    elif expansions:
        expanded_query = f"{query} {' '.join(expansions)}"

    logger.debug("Inferred Intent: [%s] | Prioritized: %s", category, prioritized_sections)
    return {
        "category": category,
        "expanded_query": expanded_query,
        "format_instruction": format_instruction,
        "prioritized_sections": prioritized_sections,
    }


def classify_query(query: str) -> str:
    """Classify user query into a core academic intent category."""
    return get_query_intent_and_format(query)["category"]


def expand_query(query: str, category: str) -> str:
    """Internally expand user query with academic synonyms."""
    return get_query_intent_and_format(query)["expanded_query"]


def analyze_query(query: str) -> Tuple[str, str]:
    """Classify and expand query in a single pass."""
    info = get_query_intent_and_format(query)
    return info["category"], info["expanded_query"]
