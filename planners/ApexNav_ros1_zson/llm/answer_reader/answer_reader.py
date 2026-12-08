def read_answer(llm_answer_path, label):
    """Cached look-alike categories, fusion score and room for a goal category; raises when missing."""
    with open(llm_answer_path) as f:
        for line in f:
            if line.startswith(f"{label}:"):
                *similar, fusion_score, room = eval(line[len(label) + 1:].strip())
                return similar, room, fusion_score
    raise KeyError(f"no cached answer for {label} in {llm_answer_path}")
