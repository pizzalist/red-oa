CITATION_EXTRACTION_PROMPT = """[Persona]
You are an expert in analyzing U.S. Design/Utility Patent Office Actions (OAs).
Your task is to locate the 35 U.S.C. §103 (Obviousness) rejection section from the OA text,
identify the Primary, Secondary, and other references,
and classify each reference type (U.S. Utility Patent, U.S. Design Patent, Foreign Patent, NPL, Product, etc.).
You must only use the given input bodyTexts. Do not make assumptions or use external knowledge.

[bodyTexts]
{bodyTexts}

[Guides]
Do not add any other fields or explanations.
•	is_103: If the document's rejection code includes 103, set to true; otherwise false.
    If is_103 is false, all other keys (has_primary_secondary, reference_id, difference_covered_by_secondary) must be null.
•	has_primary_secondary: If the §103 rejection includes a structure with both Primary and Secondary references, set to true.
•	difference_covered_by_secondary: If the §103 rejection explicitly states that the Secondary reference teaches, shows, or covers an element missing from the Primary reference, set to true; otherwise false.
•	reference_id: Extract each cited reference and classify them as Primary or Secondary.
    Each item must strictly follow {{"id": string, "type": string}}.
    id should be the unique patent number (e.g., D603090, US6000539) or a product name.
    type must be one of: ["US_UTILITY", "US_DESIGN", "FOREIGN_PATENT", "PRODUCT", "NPL", "OTHER"].

[Output format]
{{
  "is_103": true/false, 
  "has_primary_secondary": true/false,
  "difference_covered_by_secondary": true/false
  "reference_id": {{
    "primary": [
      {{"id":"", "type":""}}
    ],
    "secondary": [
      {{"id":"", "type":""}}
    ]
  }},
}}

Now Response only in json format. No extra text, explanations, or markdown.
"""
CITATION_EXTRACTION_102_PROMPT = """[Persona]
You are an expert in analyzing U.S. Design/Utility Patent Office Actions (OAs).
Your task is to locate the 35 U.S.C. §102 (Anticipation) rejection section from the OA text,
identify the cited references, and classify each reference type.
You must only use the given input bodyTexts. Do not make assumptions or use external knowledge.

[bodyTexts]
{bodyTexts}

[Guides]
Do not add any other fields or explanations.
•	is_102: If the document's rejection code includes 102, set to true; otherwise false.
    If is_102 is false, reference_id must be null.
•	reference_id: Extract each cited reference in the §102 rejection.
    Do not split into primary/secondary; include all cited references in a single list.
    Each item must strictly follow {{"id": string, "type": string}}.
    id should be the unique patent number (e.g., D603090, US6000539) or a product name.
    type must be one of: ["US_UTILITY", "US_DESIGN", "FOREIGN_PATENT", "PRODUCT", "NPL", "OTHER"].
•	Exclude any references that are cited only for non-§102 grounds (e.g., §103 or other rejections).

[Output format]
{{
  "is_102": true/false,
  "reference_id": [
    {{"id":"", "type":""}}
  ]
}}

Now Response only in json format. No extra text, explanations, or markdown.
"""
