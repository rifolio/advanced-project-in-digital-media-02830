# MRBench rows -> Kev format, same question text as the training data
import json
import sys

split = sys.argv[1] if len(sys.argv) > 1 else "test"
question = json.loads(open("data/kev/train.jsonl").readline())["questions"]["reveals"]["instructions"]
rows = [r for r in map(json.loads, open("data/mrbench.jsonl")) if r["split"] == split]

with open(f"data/kev/mrbench_{split}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps({"state": {"conversation": r["conversation"], "tutor_response": r["response"]},
                            "questions": {"reveals": {"type": "noul", "instructions": question,
                                                      "label": r["label"] == "yes"}}}) + "\n")
print(f"mrbench_{split}.jsonl: {len(rows)} rows")
