"""Browser interface for local independent assessments. Binds to loopback only."""
import argparse
import csv
import json
import re
import subprocess
import sys
import threading
import datetime
import shutil
import io
import zipfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ROOT / "Saved_Results")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--open", action="store_true")
parser.add_argument("--new-reviewer", action="store_true")
args = parser.parse_args()
if args.new_reviewer:
    reviewer = input("Unique reviewer code (letters, numbers, underscores, hyphens): ").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", reviewer):
        parser.error("Invalid reviewer code.")
    args.output = args.output / reviewer
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "session.json"
LOCK = threading.RLock()
ROUTING = threading.Lock()
CROSS = {x["IPC section"]:x["BNS section"] for x in csv.DictReader((ROOT/"data/concord.csv").open(encoding="utf-8-sig"))}
ORIGIN = f"http://127.0.0.1:{args.port}"

def write(name, value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)

def state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"legal":[],"route":[],"locked":False}

def export_csv(name, entries):
    if not entries:
        return
    fields = list(dict.fromkeys(k for row in entries for k in row))
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        # Prevent spreadsheet formula interpretation of free-text data.
        writer.writerows({k:("'"+v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v)
                          for k,v in row.items()} for row in entries)

def check_legal(entries):
    required={"reviewer","ipc","ipc_version","target","relation","evidence","reason"}
    if not isinstance(entries,list) or not entries:
        raise ValueError("Save at least one completed legal assessment.")
    if any(not required <= set(x) or str(x["ipc"]) not in CROSS or
           not all(isinstance(x[k],str) and x[k].strip() for k in required) for x in entries):
        raise ValueError("Each assessment requires a reviewer, an IPC key, a version, target, judgment and cited evidence.")
    if len({(x["reviewer"],x["ipc"]) for x in entries}) != len(entries):
        raise ValueError("Duplicate reviewer/key assessment.")
    norm=lambda v:re.sub(r"\s+","",v.lower().replace("bns","").replace("section","").replace("sec.",""))
    results=[]
    for x in entries:
        recorded=CROSS[x["ipc"]]
        match=norm(x["target"])==norm(recorded)
        results.append({"reviewer":x["reviewer"],"ipc":x["ipc"],"independent_target":x["target"],
                        "recorded_target":recorded,"exact_string_match":match,"judgment":x["relation"],
                        "requires_review":not match or x["relation"]!="Equivalent"})
    return {"scope":"Comparison with the secondary crosswalk. The independent legal judgment remains the reviewer’s assessment.",
            "assessments":len(results),"distinct_ipc_keys":len({x["ipc"] for x in results}),
            "exact_string_matches":sum(x["exact_string_match"] for x in results),
            "requiring_review":sum(x["requires_review"] for x in results),"rows":results}

class Handler(BaseHTTPRequestHandler):
    def respond(self, data, code=200):
        payload=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(code);self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(payload)
    def valid_host(self):
        return self.headers.get("Host")==f"127.0.0.1:{args.port}"
    def do_GET(self):
        if not self.valid_host():
            self.respond({"error":"Open the local 127.0.0.1 address."},403);return
        if self.path=="/":
            self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Cache-Control","no-store");self.end_headers()
            self.wfile.write((ROOT/"Review_Interface.html").read_bytes())
        elif self.path=="/api/state":
            with LOCK:self.respond(state())
        elif self.path=="/api/download":
            with LOCK:
                buffer=io.BytesIO()
                with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
                    for f in OUT.iterdir():
                        if f.is_file() and f.suffix in (".json",".csv"):z.write(f,f.name)
                data=buffer.getvalue()
            self.send_response(200);self.send_header("Content-Type","application/zip")
            self.send_header("Content-Disposition",'attachment; filename="review_reports.zip"')
            self.end_headers();self.wfile.write(data)
        else:self.respond({"error":"Unknown path."},404)
    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin")!=ORIGIN:
            self.respond({"error":"Only the local review page may send requests."},403);return
        try:
            n=int(self.headers.get("Content-Length",0))
            if not 0<n<=2000000:raise ValueError("Invalid request size.")
            body=json.loads(self.rfile.read(n))
            if self.path=="/api/new":
                if not body.get("confirm"):raise ValueError("Confirmation required.")
                if not ROUTING.acquire(blocking=False):raise ValueError("Wait for routing validation to finish.")
                try:
                    with LOCK:
                        archive=OUT/"archive"/datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        archive.mkdir(parents=True)
                        for f in OUT.iterdir():
                            if f.is_file() and f.suffix in (".csv",".json"):shutil.move(str(f),str(archive/f.name))
                        write("session.json",{"legal":[],"route":[],"locked":False})
                    self.respond({"new_session":True})
                finally:ROUTING.release()
            elif self.path=="/api/save":
                with LOCK:
                    prior=state()
                    legal=prior["legal"] if prior.get("locked") else body["legal"]
                    route=body["route"]
                    current={"legal":legal,"route":route,"locked":prior.get("locked",False)}
                    if "report" in prior:current["report"]=prior["report"]
                    write("session.json",current)
                    write("legal_review.json",legal);write("practitioner_queries.json",route)
                    export_csv("legal_review.csv",legal);export_csv("practitioner_queries.csv",route)
                self.respond({"saved":True})
            elif self.path=="/api/legal":
                with LOCK:
                    prior=state()
                    legal=prior["legal"] if prior.get("locked") else body["legal"]
                    report=check_legal(legal)
                    prior.update(legal=legal,locked=True,report=report)
                    write("session.json",prior);write("legal_review.json",legal)
                    export_csv("legal_review.csv",legal);write("legal_validation.json",report)
                self.respond(report)
            elif self.path=="/api/route":
                if not ROUTING.acquire(blocking=False):raise ValueError("A routing evaluation is already running.")
                try:
                    route=body["route"]
                    write("practitioner_queries.json",route);export_csv("practitioner_queries.csv",route)
                    result=subprocess.run([sys.executable,str(ROOT/"evaluate_practitioner_queries.py"),str(OUT/"practitioner_queries.json"),"--output",str(OUT/"routing_validation.json")],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=300)
                    if result.returncode:
                        raise ValueError("Local evaluation failed: "+result.stderr[-550:])
                    report=json.loads((OUT/"routing_validation.json").read_text(encoding="utf-8"))
                    with LOCK:
                        prior=state();prior.update(route=route,report=report);write("session.json",prior)
                    self.respond(report)
                finally:ROUTING.release()
            else:self.respond({"error":"Unknown path."},404)
        except (ValueError,KeyError,TypeError,subprocess.TimeoutExpired) as e:self.respond({"error":str(e)},400)
        except Exception:self.respond({"error":"Local validation failed. Check the saved files and restart the app."},500)
    def log_message(self,*args):pass

if __name__=="__main__":
    print("Review app:",ORIGIN,flush=True)
    print("Saved files:",OUT,flush=True)
    server = ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    if args.open:
        import webbrowser
        threading.Timer(.5,lambda: webbrowser.open(ORIGIN)).start()
    server.serve_forever()
