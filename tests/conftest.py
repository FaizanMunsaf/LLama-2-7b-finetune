import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_ROWS = [
    "<s>[INST] What is the bootcamp structure? [/INST] It is a 5 day, 40 hour program.</s>",
    "<s>[INST] What coding level is required? [/INST] No prior coding experience.</s>",
    "<s>[INST] Will I need to bring my own laptop? [/INST] Yes, bring your own laptop.</s>",
    "<s>[INST] What frameworks are covered? [/INST] PyTorch and Hugging Face.</s>",
    "<s>[INST] Is there a certificate? [/INST] Yes, you get a certificate at the end.</s>",
    "<s>[INST] Are classes recorded? [/INST] Yes, recordings are shared after each day.</s>",
    "<s>[INST] Is lunch included? [/INST] Yes, breakfast and lunch are included.</s>",
    "<s>[INST] Can I pay in installments? [/INST] Yes, two installments are possible.</s>",
    "<s>[INST] What is the capstone? [/INST] A project on a dataset of your choice.</s>",
    "<s>[INST] Who are the instructors? [/INST] Industry practitioners.</s>",
]


@pytest.fixture
def sample_jsonl(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text("\n".join(json.dumps({"text": t}) for t in SAMPLE_ROWS) + "\n")
    return path
