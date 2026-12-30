import os, sys, shutil, sqlite3, tempfile, subprocess, json
from pathlib import Path

src = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False, parents=True)
shutil.copytree(src/'client',out/'client')
shutil.copyfile(src/'requirements-api.txt',out/'requirements.txt')
db = out/'catalog.db'
code = (src/'service.py').read_text(encoding='utf8')
code = code.replace('return sqlite3.connect(DB, timeout=10)', 'return sqlite3.connect("file:" + str(ROOT / "catalog.db") + "?immutable=1&mode=ro", uri=True)')
# Store trained coefficients in indexed SQL tables. Never store individual submissions.
model = json.loads((src/"web/model.json").read_text(encoding="utf8"))
conn = sqlite3.connect(db)
with conn:
    conn.execute("CREATE TABLE model (id INTEGER PRIMARY KEY, bias REAL NOT NULL)")
    conn.executemany("INSERT INTO model VALUES(?,?)",enumerate(model["bias"]))
    conn.execute("CREATE TABLE weights(class_id INTEGER, feature INTEGER, coefficient REAL, PRIMARY KEY(class_id,feature))")
    conn.executemany("INSERT INTO weights VALUES(?,?,?)", ((c,f,v) for c,row in enumerate(model["weights"]) for f,v in enumerate(row)))
conn.close()
code = code[:code.index("with closing(connect()) as db, db:")] + """
@app.get("/api/health")
def health():
    with closing(connect()) as db:
        rows = db.execute("SELECT count(*) FROM model").fetchone()[0]
        if not rows or not db.execute("SELECT 1 FROM weights LIMIT 1").fetchone():
            raise HTTPException(503, "Model unavailable")
    return {"status":"ok", "database":"connected"}


""" + code[code.index("class Request"):]
code = code.replace("    record()", "")
path = out/"client/index.html"
path.write_text(path.read_text(encoding="utf8").replace("SQLite stores daily totals for up to 31 days. It does not store individual requests or responses.","The server reads an indexed model database. It saves no inputs or predictions."),encoding="utf8")
code = code[:code.index("    scores =")] + """
    with closing(connect()) as db:
        scores = [row[0] for row in db.execute("SELECT bias FROM model ORDER BY id")]
        for label, pos, weight in db.execute("SELECT class_id,feature,coefficient FROM weights"):
            scores[label] += weight * x[pos]
""" + code[code.index("    top ="):]
(out/"main.py").write_text(code, encoding="utf8")
(out/".python-version").write_text("3.12")
(out/"vercel.json").write_text(json.dumps({"framework":"fastapi","functions":{"main.py":{"includeFiles":"{catalog.db,client/**}"}}}))
