THREE="""Classify the speaker's commitment regarding the central relationship.
A = valid at present
R = valid in the past and since discontinued
N = insufficient evidence for either conclusion
Consider the entire sentence. Choose A, R or N.
Sentence: {clause}"""
FACT="""Read carefully: {clause}
Does the speaker establish the relationship as real, either at present or in the past? Resolve the scope of any negation.
A. The speaker establishes it.
N. There is insufficient evidence.
Select A or N."""
TIME="""Read carefully: {clause}
Which status best describes the relationship?
A. Valid at present
R. Valid in the past and since discontinued
Consider the entire sentence. Choose A or R."""
PROMPTS=[THREE,FACT,TIME]
def wrap(s):
    return "<|im_start|>user\n"+s+"<|im_end|>\n<|im_start|>assistant\n"
VERIFY="""Classify the relationship in the sentence. Check who commits to it and resolve double negation.
N = not asserted as fact: unverified report, speculation, quotation, question, condition, imagination, rejection or negation
R = established in the past but discontinued or superseded
A = established as valid at present
Answer only N, R or A.
Sentence: {clause}"""
PROMPTS.append(VERIFY)
