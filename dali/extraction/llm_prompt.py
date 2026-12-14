ATTRIBUTE_EXTRACTION_PROMPT = """You are an expert patent examiner specialized in design patent analysis.
Your task is to produce a precise, exhaustive, and objective description of the design shown in the provided patent drawings and text.
The goal is to support infringement similarity assessment — therefore, avoid vague or creative language and focus on concrete visual and structural details.
Use consistent terminology across similar parts and avoid redundant expressions.
Do not speculate beyond what is visible or described.

## Input
Patent Drawings: Up to {max_n_drw} images of design patent drawings
Design Patent Description Text: The official textual description accompanying the design drawings

## Output
Generate a JSON object describing the design in a attribute-based, hierarchical manner, following the guidelines below.

## Guidelines
1. Identify the design’s category or classification
- Determine the general class (e.g., “smartphone,” “chair,” “bottle,” “vehicle exterior”) from both text and images.
- Use standardized, neutral terminology (avoid brand or subjective words).

2. Decompose the design into its key attributes
- Break down the object into major parts (e.g., “body,” “handle,” “display panel,” “cap,” “leg,” “base”).
- For each attribute, merge all details into a single sentence, including shape, proportion/position, surface texture, and notable features.

3. Avoid ambiguous or aesthetic adjectives
Prefer factual terms like “flat,” “concave,” “cylindrical,” “symmetrical,” instead of “beautiful,” “elegant,” etc.

4. Be comprehensive but concise
- Capture all visible attributes and relationships necessary for infringement comparison.
- Omit irrelevant background elements or perspective-specific details.

5. Output format (JSON)
Use the exact JSON structure below.
`attributes` MUST be a single-level JSON object mapping attribute names to one-sentence string descriptions.
Nested objects, arrays, or key–value attribute lists are strictly prohibited.
{{ 
  “category”: ..., 
  “attributes”: {{}} 
}}

---

## Input

"""
