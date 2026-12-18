"""Prompt = MathSteering common/prompts.py, template 'cot', use_json=False (same user text),
wrapped in the Instruct model's chat template (MathSteering fed raw text to the base model)."""
from .bleu import preprocess_math_text

ANSWER_FORMAT = "Give your final answer in exactly the form: y = <LaTeX expression>."


def user_message(equation):
    eq = preprocess_math_text(str(equation))
    return f"""Solve the following differential equation step by step, then give the final answer in LaTeX format.
{ANSWER_FORMAT}

Equation: {eq}

Solution:"""


def chat_prompt(tokenizer, equation):
    return tokenizer.apply_chat_template([{"role": "user", "content": user_message(equation)}],
                                         tokenize=False, add_generation_prompt=True)
