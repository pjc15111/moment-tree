"""Run offline in the staged directory, with the input-cache path as argument."""
import tempfile
from fraction import *
with tempfile.TemporaryDirectory() as tmp:
    for i in (0,1,8,9,16,17,24,25):
        run(i,Path(tmp),Path(sys.argv[1]),Path('mini-bytes.pt'),stop=5)
        rows=[json.loads(line) for line in (Path(tmp)/f'{i:04d}.jsonl').read_text().splitlines()]
        assert rows[-1]['event']=='smoke'
        r=rows[-2]
        print(r['work'],r['rule'],r['targets'],round(r['train_s']/5,4),r['val'],r['map'],round(r['wall'],3))
