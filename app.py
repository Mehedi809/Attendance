"""স্কুল অ্যাটেন্ডেন্স (টেস্ট সংস্করণ): রেজিস্ট্রেশন, ক্যামেরায় হাজিরা, রিপোর্ট।

ছবি কোথাও সেভ হয় না, শুধু মুখের সংখ্যাগত তথ্য (embedding) ডাটাবেসে থাকে।
"""
import base64
import csv
import hmac
import io
import os
import threading
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request
from sqlalchemy import (Column, Integer, LargeBinary, MetaData, String, Table,
                        create_engine, delete, insert, select)

BASE = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Dhaka")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
ON_RENDER = bool(os.environ.get("RENDER"))

THRESHOLD = 0.40  # মিলের ন্যূনতম স্কোর
MARGIN = 0.05     # দ্বিতীয় জনের চেয়ে অন্তত এতটা বেশি হতে হবে
MIN_FACE = 80     # মুখের ন্যূনতম প্রস্থ (পিক্সেল)
REPEAT_GAP = 60   # একই হাজিরা এত সেকেন্ডের মধ্যে আবার লিখবে না

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# ---------- ডাটাবেস: Render-এ PostgreSQL, ল্যাপটপে SQLite ----------
db_url = os.environ.get("DATABASE_URL") or f"sqlite:///{BASE / 'attendance.db'}"
for prefix in ("postgres://", "postgresql://"):
    if db_url.startswith(prefix):
        db_url = "postgresql+psycopg://" + db_url[len(prefix):]

meta = MetaData()
people = Table("people", meta,
               Column("pid", String(30), primary_key=True),
               Column("name", String(120), nullable=False),
               Column("role", String(20), nullable=False),
               Column("class_name", String(60)))
faces = Table("faces", meta,
              Column("id", Integer, primary_key=True),
              Column("pid", String(30), index=True, nullable=False),
              Column("vector", LargeBinary, nullable=False))
logs = Table("attendance", meta,
             Column("id", Integer, primary_key=True),
             Column("pid", String(30), index=True, nullable=False),
             Column("day", String(10), index=True, nullable=False),
             Column("time", String(8), nullable=False),
             Column("type", String(3), nullable=False))
_db = None
lock = threading.Lock()


def db():
    global _db
    if _db is None:
        engine_ = create_engine(db_url, pool_pre_ping=True)
        meta.create_all(engine_)
        _db = engine_
    return _db


# ---------- মুখ চেনার মডেল ----------
MODEL_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
_models = None


def model_file(folder, name):
    path = BASE / "models" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{MODEL_URL}{folder}/{name}", tmp)
        tmp.replace(path)
    return str(path)


def models():
    global _models
    if _models is None:
        detector = cv2.FaceDetectorYN.create(model_file(
            "face_detection_yunet", "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)
        recognizer = cv2.FaceRecognizerSF.create(model_file(
            "face_recognition_sface", "face_recognition_sface_2021dec.onnx"), "")
        _models = detector, recognizer
    return _models


def face_vector(data_url, largest=False, min_face=MIN_FACE):
    """ছবি থেকে embedding বের করে। ছবিটা শুধু মেমরিতে থাকে।"""
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
    except Exception:
        raise ValueError("ছবি পড়া যায়নি।")
    scale = 1280 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    with lock:  # মডেল একসাথে দুই অনুরোধে চালানো নিরাপদ নয়
        detector, recognizer = models()
        detector.setInputSize((img.shape[1], img.shape[0]))
        _, found = detector.detect(img)
        if found is None:
            raise ValueError("কোনো মুখ পাওয়া যায়নি।")
        if len(found) > 1:
            if not largest:
                raise ValueError("ফ্রেমে একজন থাকুন।")
            found = sorted(found, key=lambda f: f[2], reverse=True)  # সবচেয়ে কাছের জন
        if found[0][2] < min_face:
            raise ValueError("ক্যামেরার আরেকটু কাছে আসুন।")
        vec = recognizer.feature(recognizer.alignCrop(img, found[0])).flatten()
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def match(vec):
    with db().connect() as c:
        rows = c.execute(select(faces.c.pid, faces.c.vector)).all()
    best = {}
    for pid, blob in rows:
        score = float(np.frombuffer(blob, np.float32) @ vec)
        best[pid] = max(score, best.get(pid, -1.0))
    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
    if not ranked or ranked[0][1] < THRESHOLD:
        return None, ranked[0][1] if ranked else 0.0
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < MARGIN:
        return None, ranked[0][1]  # দুজনের সাথে প্রায় সমান মিল, তাই গ্রহণ নয়
    return ranked[0]


# ---------- নিরাপত্তা ----------
@app.before_request
def protect():
    if not ADMIN_PASSWORD:
        if ON_RENDER:
            return Response("Render-এ ADMIN_PASSWORD সেট করুন।", 503)
        return None
    auth = request.authorization
    if auth and auth.password and hmac.compare_digest(
            auth.password.encode(), ADMIN_PASSWORD.encode()):
        return None
    return Response("লগইন দরকার", 401, {"WWW-Authenticate": 'Basic realm="Attendance"'})


def body():
    data = request.get_json(silent=True)  # শুধু JSON গ্রহণ করা হয়
    if not isinstance(data, dict):
        raise ValueError("ভুল অনুরোধ।")
    return data


@app.errorhandler(ValueError)
def bad_input(err):
    return jsonify(ok=False, message=str(err)), 400


# ---------- পেজ ----------
LAYOUT = """<!doctype html><html lang="bn"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>স্কুল অ্যাটেন্ডেন্স</title><style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:auto;padding:16px}
nav a{margin-right:16px}input,select,button{font-size:16px;padding:8px;margin:4px 4px 4px 0}
video{width:100%;max-width:640px;background:#000;border-radius:8px;transform:scaleX(-1)}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;text-align:left}
#msg{font-size:20px;font-weight:bold;min-height:28px}</style></head><body>
<nav><a href="/">হাজিরা</a><a href="/register">রেজিস্ট্রেশন</a><a href="/report">রিপোর্ট</a></nav>
<script>
const $=id=>document.getElementById(id);
function say(text,good){$('msg').textContent=text;$('msg').style.color=good?'green':'crimson'}
async function startCamera(){
  try{$('cam').srcObject=await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720}})}
  catch(e){say('ক্যামেরা চালু হয়নি। ব্রাউজারে ক্যামেরার অনুমতি দিন।')}}
function snap(width){const v=$('cam');if(!v.videoWidth){say('ক্যামেরা এখনো তৈরি হয়নি।');return null}
  const c=document.createElement('canvas');c.width=Math.min(width||v.videoWidth,v.videoWidth);
  c.height=v.videoHeight*c.width/v.videoWidth;c.getContext('2d').drawImage(v,0,0,c.width,c.height);return c.toDataURL('image/jpeg',0.92)}
async function post(url,data){
  let status=0;
  try{const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    status=r.status;return await r.json()}
  catch(e){return{ok:false,message:'সার্ভারে সমস্যা (কোড '+status+')'}}}
</script>%s</body></html>"""

HOME = """<h2>অটো হাজিরা</h2><video id="cam" autoplay playsinline muted></video><br>
<select id="type"><option value="IN">ইন (ঢুকছেন)</option><option value="OUT">আউট (বের হচ্ছেন)</option></select>
<button id="go">বন্ধ করুন</button><p id="msg"></p><ul id="done"></ul>
<script>startCamera();let running=true;
$('go').onclick=()=>{running=!running;$('go').textContent=running?'বন্ধ করুন':'চালু করুন';if(!running)say('বন্ধ আছে।')};
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function loop(){
  while(true){
    if(running&&$('cam').videoWidth&&!document.hidden){
      const r=await post('/api/auto',{image:snap(640),type:$('type').value});
      if(running){say(r.message,r.ok);
        if(r.logged){const li=document.createElement('li');li.textContent=r.message;$('done').prepend(li)}}}
    await wait(300)}}
loop();
</script>"""

REGISTER = """<h2>নতুন অ্যাকাউন্ট</h2>
<input id="pid" placeholder="আইডি / রোল"><input id="name" placeholder="নাম">
<select id="role"><option>Student</option><option>Teacher</option><option>Staff</option></select>
<input id="class_name" placeholder="ক্লাস (যেমন 6A)"><br>
<label><input type="checkbox" id="consent"> অভিভাবক/ব্যক্তির সম্মতি নেওয়া হয়েছে</label><br>
<video id="cam" autoplay playsinline muted></video><br>
<button id="shot">অটো ছবি তোলা শুরু (<span id="n">0</span>/5)</button><button id="reset">আবার শুরু</button>
<button id="save" disabled>সেভ করুন</button><p id="msg"></p>
<p>৫টা ছবিতে মুখ একটু ডানে, বাঁয়ে, উপরে, নিচে ও সোজা রাখুন।</p>
<h3>রেজিস্টার করা (%COUNT%)</h3><table><tr><th>আইডি</th><th>নাম</th><th>ধরন</th><th>ক্লাস</th><th></th></tr>
{% for p in people %}<tr><td>{{p.pid}}</td><td>{{p.name}}</td><td>{{p.role}}</td><td>{{p.class_name}}</td>
<td><button data-del="{{p.pid}}">মুছুন</button></td></tr>{% endfor %}</table>
<script>startCamera();let shots=[],run=0,busy=false;
const show=()=>{$('n').textContent=shots.length;$('save').disabled=shots.length<5;$('shot').disabled=busy||shots.length>=5};
const tips=['সোজা তাকান','মুখ একটু ডানে','মুখ একটু বাঁয়ে','মুখ একটু উপরে','মুখ একটু নিচে'];
const wait=ms=>new Promise(r=>setTimeout(r,ms));
$('shot').onclick=async()=>{const mine=++run;busy=true;show();let problem='';
  for(let tries=0;tries<40&&shots.length<5&&mine===run;tries++){
    const tip=tips[shots.length]+(problem?' (আগেরটা হয়নি: '+problem+')':'');say(tip,!problem);await wait(1200);
    const image=snap(640);if(!image){await wait(500);continue}
    say(tip+' · যাচাই হচ্ছে...',true);const r=await post('/api/check',{image});if(mine!==run)return;
    if(r.ok){shots.push(image);problem='';show()}else{problem=r.message}}
  if(mine!==run)return;busy=false;show();
  say(shots.length>=5?'৫টা ছবি হয়েছে। এখন সেভ করুন।':'ছবি তোলা গেল না। কারণ: '+(problem||'ক্যামেরা তৈরি হয়নি'),shots.length>=5)};
$('reset').onclick=()=>{run++;busy=false;shots=[];show();say('',true)};
$('save').onclick=async()=>{$('save').disabled=true;
  const r=await post('/api/register',{pid:$('pid').value,name:$('name').value,role:$('role').value,
    class_name:$('class_name').value,consent:$('consent').checked,images:shots});
  if(r.ok){location.reload()}else{say(r.message);show()}};
document.querySelectorAll('[data-del]').forEach(b=>b.onclick=async()=>{
  if(!confirm('এই অ্যাকাউন্ট, মুখের তথ্য ও হাজিরা মুছে যাবে। নিশ্চিত?'))return;
  const r=await post('/api/delete',{pid:b.dataset.del});if(r.ok)location.reload();else say(r.message)});
</script>"""

REPORT = """<h2>রিপোর্ট</h2><form><input type="date" name="day" value="{{day}}"><button>দেখুন</button>
<a href="/report.csv?day={{day}}">CSV ডাউনলোড</a></form>
<p>উপস্থিত: <b>{{present}}</b> | অনুপস্থিত: <b>{{rows|length - present}}</b></p>
<table><tr><th>আইডি</th><th>নাম</th><th>ধরন</th><th>ক্লাস</th><th>অবস্থা</th><th>ইন-আউট</th></tr>
{% for r in rows %}<tr><td>{{r.pid}}</td><td>{{r.name}}</td><td>{{r.role}}</td><td>{{r.class_name}}</td>
<td>{{'উপস্থিত' if r.times else 'অনুপস্থিত'}}</td><td>{{r.times}}</td></tr>{% endfor %}</table>"""


def page(content, **kw):
    return render_template_string(LAYOUT.replace("%s", content), **kw)


def report_rows(day):
    with db().connect() as c:
        everyone = c.execute(select(people).order_by(people.c.class_name, people.c.pid)).all()
        records = c.execute(select(logs).where(logs.c.day == day).order_by(logs.c.time)).all()
    times = {}
    for r in records:
        times.setdefault(r.pid, []).append(f"{r.type} {r.time}")
    return [dict(pid=p.pid, name=p.name, role=p.role, class_name=p.class_name or "",
                 times=", ".join(times.get(p.pid, []))) for p in everyone]


def chosen_day():
    today = datetime.now(TZ).date().isoformat()
    try:
        return date.fromisoformat(request.args.get("day", today)).isoformat()
    except ValueError:
        return today


@app.get("/")
def home():
    return page(HOME)


@app.get("/register")
def register_page():
    with db().connect() as c:
        everyone = c.execute(select(people).order_by(people.c.pid)).all()
    return page(REGISTER.replace("%COUNT%", str(len(everyone))), people=everyone)


@app.get("/report")
def report():
    day = chosen_day()
    rows = report_rows(day)
    return page(REPORT, day=day, rows=rows, present=sum(bool(r["times"]) for r in rows))


@app.get("/report.csv")
def report_csv():
    day = chosen_day()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "name", "role", "class", "status", "in_out"])
    for r in report_rows(day):
        cells = [r["pid"], r["name"], r["role"], r["class_name"],
                 "Present" if r["times"] else "Absent", r["times"]]
        # Excel যেন লেখাকে ফর্মুলা হিসেবে না চালায়
        w.writerow(["'" + v if v.startswith(("=", "+", "-", "@")) else v for v in cells])
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{day}.csv"})


# ---------- API ----------
@app.post("/api/check")
def check():
    face_vector(body().get("image", ""), min_face=60)
    return jsonify(ok=True, message="ছবি ঠিক আছে।")


@app.post("/api/register")
def register():
    data = body()
    pid = str(data.get("pid", "")).strip()[:30]
    name = str(data.get("name", "")).strip()[:120]
    role = data.get("role") if data.get("role") in ("Student", "Teacher", "Staff") else "Student"
    class_name = str(data.get("class_name", "")).strip()[:60]
    images = data.get("images")
    if not pid or not name:
        raise ValueError("আইডি ও নাম দিন।")
    if data.get("consent") is not True:
        raise ValueError("সম্মতির ঘরে টিক দিন।")
    if not isinstance(images, list) or len(images) != 5:
        raise ValueError("৫টা ছবি লাগবে।")
    vectors = [face_vector(i, min_face=60) for i in images]
    if min(float(vectors[0] @ v) for v in vectors[1:]) < THRESHOLD:
        raise ValueError("ছবিগুলো একই মানুষের মনে হচ্ছে না। আবার তুলুন।")
    with db().begin() as c:
        if c.execute(select(people.c.pid).where(people.c.pid == pid)).first():
            raise ValueError("এই আইডি আগে থেকেই আছে।")
        c.execute(insert(people).values(pid=pid, name=name, role=role, class_name=class_name))
        c.execute(insert(faces), [{"pid": pid, "vector": v.tobytes()} for v in vectors])
    return jsonify(ok=True, message="সেভ হয়েছে।")


def record(pid, kind):
    """হাজিরা লেখে। ফল: (নাম, সময়, নতুন লেখা হলো কিনা)।"""
    now = datetime.now(TZ)
    day, clock = now.date().isoformat(), now.strftime("%H:%M:%S")
    with db().begin() as c:
        person = c.execute(select(people).where(people.c.pid == pid)).one()
        last = c.execute(select(logs).where(logs.c.pid == pid, logs.c.day == day)
                         .order_by(logs.c.id.desc())).first()
        if last and last.type == kind:
            seconds = (datetime.strptime(clock, "%H:%M:%S")
                       - datetime.strptime(last.time, "%H:%M:%S")).total_seconds()
            if seconds < REPEAT_GAP:
                return person.name, last.time, False
        c.execute(insert(logs).values(pid=pid, day=day, time=clock, type=kind))
    return person.name, clock, True


seen = {}  # (pid, IN/OUT) -> (শেষ কখন দেখা গেছে, পরপর কতবার)


@app.post("/api/auto")
def auto():
    data = body()
    kind = "OUT" if data.get("type") == "OUT" else "IN"
    try:
        # ৬৪০ পিক্সেলের ছোট ছবি, তাই মুখের ন্যূনতম মাপও ছোট
        vec = face_vector(data.get("image", ""), largest=True, min_face=60)
    except ValueError as err:
        return jsonify(ok=False, message=str(err))
    pid, score = match(vec)
    if pid is None:
        return jsonify(ok=False, message=f"চেনা যায়নি (স্কোর {score:.2f})")
    now = time.monotonic()
    last, count = seen.get((pid, kind), (0.0, 0))
    count = count + 1 if now - last < 10 else 1
    seen[(pid, kind)] = (now, count)
    if count < 2:  # পরপর দুই ফ্রেমে মিললে তবেই হাজিরা
        return jsonify(ok=True, message="যাচাই হচ্ছে...")
    if count > 2:  # একই জায়গায় দাঁড়িয়ে আছেন, আবার লিখবে না
        return jsonify(ok=True, message="হাজিরা হয়ে গেছে।")
    name, clock, new = record(pid, kind)
    if not new:
        return jsonify(ok=True, message=f"{name}: আগেই নেওয়া হয়েছে ({clock})")
    return jsonify(ok=True, logged=True, message=f"{name} ({pid}) {kind} {clock}")


@app.post("/api/delete")
def remove():
    pid = str(body().get("pid", ""))
    with db().begin() as c:
        for table in (faces, logs, people):
            c.execute(delete(table).where(table.c.pid == pid))
    return jsonify(ok=True, message="মুছে ফেলা হয়েছে।")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
