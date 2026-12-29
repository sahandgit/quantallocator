import json
from quantalloc.cli import main

def test_cli(tmp_path):
    main(["run","--out",str(tmp_path)])
    x=json.loads((tmp_path/"summary.json").read_text())
    assert x["data"]=="synthetic"
    assert x["selected"] in x["splits"]["final_holdout"]
    assert (tmp_path/"holdout.png").stat().st_size>0
    assert len(x["cost_sensitivity"])==4
