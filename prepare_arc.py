"""Convert the pinned ARC-Easy public test split to a local file. Do not redistribute questions."""
import hashlib,json,sys
from pathlib import Path
import pyarrow.parquet as pq
# https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=="4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
questions=[q for q in pq.read_table(src).to_pylist() if q['choices']['label']==list('ABCD')]
assert len(questions)==2268 and all(q['answerKey'] in list('ABCD') for q in questions)
assert len({q['id'] for q in questions})==len(questions)
Path(sys.argv[2]).write_text(json.dumps(questions,ensure_ascii=False),encoding='utf-8')
print(len(questions))
