"""
People tracking in video sequences: cat timp sunt oamenii plecati de la birou.

Pentru fiecare persoana urmarita (definita in desks.json prin zona ei de birou):
  - VERDE  : persoana este la birou (dreptunghi verde pe persoana)
  - ROSU   : persoana a plecat de la birou, dar este inca in cadru (dreptunghi rosu pe persoana)
  - GALBEN : persoana nu mai este in cadru (dreptunghi galben pe zona biroului)
Timpul de absenta se cronometreaza si se salveaza in CSV + grafic timeline.

Pipeline:
  1. Detectie persoane: YOLO11 (clasa "person").
  2. Tracking multi-obiect: BoT-SORT (ID persistent intre cadre).
  3. Compensarea miscarii camerei: omografie SIFT + RANSAC fata de cadrul de referinta,
     folosita pentru a muta zonele de birou odata cu camera.
  4. Asociere persoana <-> birou: suprapunere detectie-zona birou + similaritate de aspect.
     Un birou gol la inceput isi "adopta" proprietarul cand cineva sta stabil pe el.
  5. Re-identificare (histograma HSV) cand persoana reapare cu alt ID de track.
  6. Masina de stari cu debounce + cronometru.

Procesam un cadru din `--stride` si refolosim adnotarile pentru cele sarite.
Toti parametrii de timp sunt in secunde de video, independenti de fps si de stride.
"""
import argparse
import csv
import json
import os
import pickle

import cv2
import numpy as np
from ultralytics import YOLO

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
GRAY = (160, 160, 160)

NO_DESC = object()  # marcaj: track fara descriptor de aspect
WINDOW = "People tracking - prezenta la birou (q = stop)"
AT_DESK, AWAY, GONE ="LA BIROU", "PLECAT", "IN AFARA CADRULUI"
STATE_COLOR = {AT_DESK: GREEN, AWAY: RED, GONE: YELLOW}


# ----------------------------------------------------------------------------- utilitare
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def seat_overlap(det, seat):
    """Cat din zona mai mica e acoperita (tolerant la postura: aplecat, ridicat partial)."""
    x1, y1 = max(det[0], seat[0]), max(det[1], seat[1])
    x2, y2 = min(det[2], seat[2]), min(det[3], seat[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a_det = (det[2] - det[0]) * (det[3] - det[1])
    a_seat = (seat[2] - seat[0]) * (seat[3] - seat[1])
    return inter / max(1.0, min(a_det, a_seat))


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def plausible(p, box, uidx, args):
    """Persoana nu se poate teleporta: deplasarea trebuie sa fie compatibila cu timpul scurs."""
    if p.box is None:
        return False
    (x0, y0), (x1, y1) = center(p.box), center(box)
    steps = min(args.step_cap, max(1, uidx - p.last_seen))
    return np.hypot(x1 - x0, y1 - y0) <= args.step_px * steps + args.step_margin


def project_box(box, H):
    """Proiecteaza un dreptunghi din cadrul de referinta in cadrul curent."""
    x1, y1, x2, y2 = box
    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def appearance(frame, box, stripes=4):
    """Descriptor de aspect pe benzi orizontale (cap / trunchi / sold / picioare).
    Pentru fiecare banda: histograma Hue-Saturation + histograma de luminozitate (V).
    Pastreaza si informatia spatiala (ex. maneci galbene sus, pantaloni negri jos),
    spre deosebire de o singura histograma pe toata persoana."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    H = hsv.shape[0]
    parts = []
    for i in range(stripes):
        s = hsv[i * H // stripes:(i + 1) * H // stripes]
        hs = cv2.calcHist([s], [0, 1], None, [16, 4], [0, 180, 0, 256]).flatten()
        v = cv2.calcHist([s], [2], None, [8], [0, 256]).flatten()
        # radacina patrata (Hellinger) -> produsul scalar devine similaritate Bhattacharyya
        parts.append(np.sqrt(np.concatenate([hs / max(1.0, hs.sum()), v / max(1.0, v.sum())])))
    d = np.concatenate(parts)
    return d / (np.linalg.norm(d) + 1e-9)


def gray_patch(frame, box, size=(24, 32)):
    """Patch mic, in tonuri de gri, al zonei (pentru comparatie pixel cu pixel)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    g = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, size)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def similarity(gallery, d):
    """Similaritatea maxima intre descriptor si galeria de aspecte ale persoanei (0..1)."""
    if d is None or not gallery:
        return 0.0
    return float(max(g @ d for g in gallery))


class CameraMotion:
    """Estimeaza omografia cadru_referinta -> cadru_curent (camera se misca lent)."""

    def __init__(self, ref_frame, scale=None):
        # SIFT pe ~960px latime: destul de rapid la 1080p, fara sa micsoram video-urile mici
        self.scale = scale or min(1.0, 960 / ref_frame.shape[1])
        scale = self.scale
        self.sift = cv2.SIFT_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ref_kp, self.ref_des = self._features(ref_frame)
        self.S = np.diag([scale, scale, 1.0])
        self.S_inv = np.linalg.inv(self.S)
        self.H = np.eye(3)

    def _features(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, None, fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
        return self.sift.detectAndCompute(g, None)

    def update(self, frame):
        kp, des = self._features(frame)
        if des is None or len(kp) < 20:
            return self.H
        matches = self.matcher.knnMatch(self.ref_des, des, k=2)
        good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 20:
            return self.H
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is not None and mask.sum() >= 15:
            self.H = self.S_inv @ H @ self.S
        return self.H


# ----------------------------------------------------------------------------- persoana
class Person:
    def __init__(self, name, seat_ref, hidden=False):
        self.name = name
        # "hidden": persoana sta la birou de la inceput, dar e ascunsa (ex. doar crestetul peste
        # paravan) si nu poate fi detectata; o consideram la birou pana devine vizibila
        self.hidden = hidden
        self.seat_ref = seat_ref       # zona biroului in cadrul de referinta
        self.seat = seat_ref           # zona biroului in cadrul curent
        self.track_id = None
        self.hist = []                 # galerie de descriptori de aspect (primul = referinta)
        self.hist_src = []             # de unde vine fiecare aspect (t, track) - pentru debug
        # constrangere "cannot-link": track-uri vazute IN ACELASI CADRU cu persoana deja
        # identificata nu pot fi persoana (doi oameni diferiti), oricat de similar ar arata
        self.not_me = {}               # track_id -> aspectul acelei persoane cand a fost vazuta
        self.box = None                # unde desenam dreptunghiul persoanei
        self.state = AT_DESK           # stare confirmata (dupa debounce)
        self.candidate, self.candidate_count, self.candidate_t = None, 0, 0.0
        self.lost_since = None         # indexul cadrului unic de cand nu mai e la birou
        self.last_seen = 0             # ultimul cadru procesat in care am vazut persoana
        self.adopt_tid, self.adopt_count = None, 0   # birou gol: candidat la "proprietar"
        self.desk_patch, self.desk_box, self.desk_t = None, None, 0.0   # ultima imagine la birou
        self.away_start = None
        self.away_total = 0.0
        self.absences = []             # (plecare_s, revenire_s, durata_s)
        self.timeline = []             # (t, stare)

    def is_not_me(self, d, same_look=0.85):
        """Track-ul a fost vazut simultan cu persoana? Daca intre timp arata altfel,
        trackerul a facut un ID switch si constrangerea nu se mai aplica."""
        other = self.not_me.get(d[0])
        if other is None:
            return False
        if other is NO_DESC or d[2] is None:
            return True
        return float(other @ d[2]) >= same_look

    def update_hist(self, d, sim, src="", min_sim=0.90, size=20):
        """Adauga un aspect nou in galerie doar cand suntem siguri ca e persoana noastra.
        Referinta initiala ramane mereu (galeria nu poate 'deriva' spre alta persoana)."""
        if d is None or sim < min_sim or similarity(self.hist, d) > 0.97:   # nesigur sau redundant
            return
        self.hist.append(d)
        self.hist_src.append(src)
        if len(self.hist) > size:
            del self.hist[1], self.hist_src[1]

    def best_match_src(self, d):
        if d is None or not self.hist:
            return ""
        i = int(np.argmax([g @ d for g in self.hist]))
        return self.hist_src[i]

    def away_now(self, t):
        return self.away_total + (t - self.away_start if self.away_start is not None else 0.0)


# ----------------------------------------------------------------------------- desen
def draw_box(img, box, color, label, thick=3):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(y1, th + 8)
    cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
    cv2.putText(img, label, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_hud(img, people, t):
    pad, line = 12, 32
    w, h = 470, pad * 2 + line * (len(people) + 1)
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + w, 10 + h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.putText(img, f"t = {t:6.1f}s   timp absenta", (20, 10 + pad + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)
    for i, p in enumerate(people):
        y = 10 + pad + 20 + line * (i + 1)
        unknown = not p.hist and p.state == AT_DESK and not p.hidden   # birou inca neidentificat (inceputul video-ului)
        cv2.rectangle(img, (20, y - 16), (38, y + 2), GRAY if unknown else STATE_COLOR[p.state], -1)
        txt = f"{p.name}  {'NEIDENTIFICAT' if unknown else p.state:<17} {p.away_now(t):6.1f}s  ({len(p.absences) + (p.away_start is not None)}x)"
        cv2.putText(img, txt, (48, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=None, help="implicit: singurul .mp4 din folder")
    ap.add_argument("--desks", default="desks.json")
    ap.add_argument("--model", default="models/yolo11s.pt")
    ap.add_argument("--tracker", default="trackers/botsort_office.yaml")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=2, help="procesam un cadru din N (restul refolosesc adnotarile)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--seat-overlap", type=float, default=0.5, help="suprapunere minima detectie-zona birou")
    ap.add_argument("--desk-sim", type=float, default=0.65, help="similaritate minima ca sa fie 'proprietarul' biroului")
    ap.add_argument("--track-sim", type=float, default=0.60, help="similaritate minima ca acelasi ID sa fie aceeasi persoana")
    ap.add_argument("--reid-sim", type=float, default=0.78, help="similaritate minima pentru re-identificare")
    ap.add_argument("--reid-margin", type=float, default=0.03, help="cat de clar trebuie sa castige cel mai bun candidat")
    ap.add_argument("--reid-window", type=float, default=5.0, help="secunde dupa care nu mai incercam re-ID")
    ap.add_argument("--max-speed", type=float, default=0.6, help="viteza maxima, in latimi de cadru pe secunda")
    ap.add_argument("--debounce-leave", type=float, default=1.5, help="secunde pana confirmam plecarea")
    ap.add_argument("--debounce-return", type=float, default=0.7, help="secunde pana confirmam revenirea")
    ap.add_argument("--adopt", type=float, default=1.0,
                    help="birou gol: secunde de stat pe loc pana devii proprietarul lui")
    ap.add_argument("--hold-ncc", type=float, default=0.8,
                    help="corelatie minima ca o persoana nedetectata sa fie considerata tot la birou")
    ap.add_argument("--hold-max", type=float, default=10.0,
                    help="cat timp (s) putem tine o persoana la birou fara nicio detectie")
    ap.add_argument("--init-window", type=float, default=10.0,
                    help="secunde de la inceput in care un birou neidentificat nu e considerat gol "
                         "(persoanele mici/ascunse pot fi detectate abia dupa cateva secunde)")
    ap.add_argument("--no-cache", action="store_true", help="recalculeaza detectiile (ignora cache-ul)")
    ap.add_argument("--max-frames", type=int, default=0, help="opreste dupa N cadre (test rapid)")
    ap.add_argument("--no-show", action="store_true", help="nu deschide fereastra live")
    args = ap.parse_args()

    if args.video is None:
        vids = sorted(f for f in os.listdir(".") if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))
        assert len(vids) == 1, f"Specifica video-ul cu --video (gasite: {vids})"
        args.video = vids[0]

    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.desks, encoding="utf-8"))
    people = [Person(d["name"], d["seat"], d.get("hidden", False)) for d in cfg["desks"]]

    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"Nu pot deschide {args.video}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H_ = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # parametrii in secunde -> cadre procesate
    proc_fps = fps / args.stride
    nf = lambda sec: max(1, round(sec * proc_fps))
    args.step_px = args.max_speed * W / proc_fps   # deplasare maxima pe cadru procesat
    args.step_cap = nf(1.0)
    args.step_margin = 0.05 * W                    # zgomotul cutiei de detectie
    need_leave, need_return = nf(args.debounce_leave), nf(args.debounce_return)
    reid_window, cont_window, need_adopt = nf(args.reid_window), nf(0.2), nf(args.adopt)

    # video-urile mici le marim la iesire, ca textul sa fie lizibil
    oscale = max(1.0, 1280 / W)
    out_size = (round(W * oscale), round(H_ * oscale))
    writer = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)
    print(f"Video: {args.video}  {W}x{H_} @ {fps:.1f}fps, {n_total} cadre; procesam 1 din {args.stride}")

    if not args.no_show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, round(1280 * H_ / W))

    # cache cu detectiile + tracking-ul (partea lenta); il folosim doar daca e complet si
    # a fost calculat cu aceiasi parametri, ca ID-urile de track sa fie consistente
    cache_path = os.path.join(args.out, "detections_cache.pkl")
    cache_key = (os.path.abspath(args.video), args.model, args.tracker, args.imgsz, args.conf, args.stride,
                 open(args.tracker, encoding="utf-8").read())
    cache = {"key": cache_key, "complete": False, "frames": []}
    if not args.no_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            c = pickle.load(f)
        if c.get("key") == cache_key and c.get("complete"):
            cache = c
            print(f"Folosesc detectiile salvate ({len(cache['frames'])} cadre) - rulare rapida.")
    cache_dirty = False
    reached_end = False

    model = YOLO(args.model) if not cache["complete"] else None
    cam = None
    first_frame = None
    first_seen = {}          # track_id -> indexul cadrului procesat in care a aparut prima data
    overlays = []
    init_done = False
    debug_rows = []
    events = []              # (t, persoana, stare_veche, stare_noua): tot ce s-a vazut live
    uidx = -1
    fidx = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            reached_end = True
            break
        if first_frame is None:
            first_frame = frame
        fidx += 1
        if args.max_frames and fidx >= args.max_frames:
            break
        t = fidx / fps

        if fidx % args.stride == 0:
            uidx += 1
            if uidx < len(cache["frames"]):           # detectii deja calculate (rulare anterioara)
                Hm, tracks = cache["frames"][uidx]
            else:
                if cam is None:
                    cam = CameraMotion(first_frame)
                Hm = cam.update(frame)
                res = model.track(frame, persist=True, classes=[0], imgsz=args.imgsz, conf=args.conf,
                                  tracker=args.tracker, verbose=False)[0]
                tracks = []
                if res.boxes.id is not None:
                    tracks = list(zip(res.boxes.id.int().tolist(), res.boxes.xyxy.tolist()))
                cache["frames"].append((Hm, tracks))
                cache_dirty = True

            dets = []
            for tid, b in tracks:
                dets.append((tid, b, appearance(frame, b)))
                first_seen.setdefault(tid, uidx)
            det_by_id = {d[0]: d for d in dets}

            for p in people:
                p.seat = project_box(p.seat_ref, Hm)

            def on_seat(d, s):
                """Detectia acopera locul si e centrata pe el (nu doar il atinge)."""
                cx, cy = center(d[1])
                mx, my = 0.25 * (s[2] - s[0]), 0.25 * (s[3] - s[1])   # toleranta la erori de omografie
                return seat_overlap(d[1], s) >= args.seat_overlap and \
                    s[0] - mx <= cx <= s[2] + mx and s[1] - my <= cy <= s[3] + my

            # --- 0) proprietarul fiecarui birou: cine sta pe el in primul cadru, sau (birou gol
            # la inceput) primul om care sta stabil pe el; nu poate fi o persoana deja urmarita
            owned = {p.track_id for p in people if p.track_id is not None}
            for p in people:
                if p.hist:
                    continue
                cands = [d for d in dets if d[2] is not None and d[0] not in owned and on_seat(d, p.seat)]
                best = max(cands, key=lambda d: seat_overlap(d[1], p.seat), default=None)
                if best is None:   # cadru fara detectie pe loc: nu resetam numaratoarea
                    continue
                p.adopt_count = p.adopt_count + 1 if best[0] == p.adopt_tid else 1
                p.adopt_tid = best[0]
                if uidx == 0 or p.adopt_count >= need_adopt:
                    p.track_id, p.hist, p.hist_src = best[0], [best[2]], [f"{t:.1f}s#{best[0]}"]
                    p.box, p.last_seen = best[1], uidx
                    owned.add(best[0])
                    if t >= args.init_window:
                        print(f"  {p.name}: biroul gol a fost ocupat la {t:.1f}s (track {best[0]})")
            if t >= args.init_window and not init_done:
                init_done = True
                for p in people:
                    if not p.hist and not p.hidden:   # birou gol de la inceput: absent din t=0
                        p.state, p.away_start = GONE, 0.0
                        p.timeline = [(tt, GONE) for tt, _ in p.timeline]
                        print(f"  {p.name}: biroul e gol la inceput, asteptam sa se aseze cineva")

            # --- 1) cine e la birou: asociere greedy dupa suprapunerea cu zona biroului
            pairs = []
            for pi, p in enumerate(people):
                for d in dets:
                    if p.is_not_me(d) or not on_seat(d, p.seat):
                        continue
                    ov = seat_overlap(d[1], p.seat)
                    sim = similarity(p.hist, d[2])
                    same = d[0] == p.track_id
                    # un vecin care se apleaca peste birou nu trebuie sa devina "proprietarul":
                    # cerem aspect foarte similar (sau acelasi track cu aspect plauzibil)
                    if sim >= args.desk_sim or (same and sim >= args.track_sim):
                        pairs.append((ov + sim + (0.5 if same else 0), pi, d, sim))
            pairs.sort(key=lambda x: -x[0])
            at_desk, used = {}, set()
            for _, pi, d, sim in pairs:
                if pi in at_desk or d[0] in used:
                    continue
                at_desk[pi] = (d, sim)
                used.add(d[0])

            # --- 2) cei care nu sunt la birou: ii cautam in cadru (acelasi ID sau re-ID local)
            owned = {p.track_id for p in people if p.track_id is not None}
            raw = {}
            for pi, p in enumerate(people):
                sim_dbg, held = "", False
                if pi in at_desk:
                    d, sim = at_desk[pi]
                    p.track_id, p.box, p.last_seen = d[0], d[1], uidx
                    sim_dbg = f"{sim:.3f} ~{p.best_match_src(d[2])}"
                    p.update_hist(d[2], sim, f"{t:.1f}s#{d[0]}")
                    p.lost_since = None
                    p.desk_patch, p.desk_box, p.desk_t = gray_patch(frame, d[1]), d[1], t
                    raw[pi] = AT_DESK
                else:
                    if p.lost_since is None:
                        p.lost_since = uidx
                    found = None
                    d = det_by_id.get(p.track_id)
                    # acelasi ID de track: il acceptam doar daca e plauzibil (aspect + deplasare)
                    if d is not None and d[0] not in used and not p.is_not_me(d) \
                            and plausible(p, d[1], uidx, args):
                        s = similarity(p.hist, d[2])
                        if s >= args.track_sim:
                            found, sim_dbg = d, round(s, 3)
                    if found is None and p.box is not None and uidx - p.last_seen <= cont_window:
                        # continuitate spatiala: trackerul a schimbat ID-ul, dar exista o detectie
                        # exact unde era persoana adineauri (ex. corp intreg in loc de bust)
                        conts = [(seat_overlap(c[1], p.box), c) for c in dets
                                 if c[0] not in used and c[0] not in owned and not p.is_not_me(c)
                                 and similarity(p.hist, c[2]) >= args.track_sim]
                        best = max(conts, key=lambda x: x[0], default=None)
                        if best and best[0] >= 0.6:
                            found, sim_dbg = best[1], f"cont {best[0]:.2f}"
                    if found is None and p.box is not None and uidx - p.last_seen <= reid_window:
                        # re-identificare: track nou, liber, aproape de ultima pozitie, cu aspect
                        # suficient de similar SI clar mai similar decat ceilalti candidati
                        cands = sorted(((similarity(p.hist, c[2]), c) for c in dets
                                        if c[0] not in used and c[0] not in owned and not p.is_not_me(c)
                                        and plausible(p, c[1], uidx, args)),
                                       key=lambda x: -x[0])
                        if cands:
                            margin = cands[0][0] - (cands[1][0] if len(cands) > 1 else 0.0)
                            if cands[0][0] >= args.reid_sim and margin >= args.reid_margin:
                                found, sim_dbg = cands[0][1], f"reid {cands[0][0]:.3f}"
                    hold = None
                    if found is None and p.state == AT_DESK and p.desk_patch is not None \
                            and t - p.desk_t <= args.hold_max and p.desk_box[3] - p.desk_box[1] >= 30:
                        # (doar pentru cutii destul de mari: pe cateva zeci de pixeli comparatia nu e sigura)
                        # detectorul a ratat persoana (ex. ascunsa de monitor), dar camera e fixa:
                        # daca zona arata la fel ca ultima data cand era la birou, e tot acolo
                        g = gray_patch(frame, p.desk_box)
                        hold = float(g.ravel() @ p.desk_patch.ravel()) if g is not None else 0.0
                    if found is not None:
                        p.track_id, p.box, p.last_seen = found[0], found[1], uidx
                        owned.add(p.track_id)
                        used.add(p.track_id)
                        raw[pi] = AWAY
                    elif hold is not None and hold >= args.hold_ncc:
                        p.box = p.desk_box
                        sim_dbg, held = f"hold {hold:.2f}", True
                        raw[pi] = AT_DESK
                    else:
                        raw[pi] = GONE
                if raw[pi] != GONE and not held:   # "tinut" fara detectie = nu l-am vazut de fapt
                    # ceilalti oameni din cadru sunt sigur altcineva; exceptie: detectiile care se
                    # suprapun mult cu persoana (pot fi dubluri ale ei, ex. corp intreg + bust)
                    for tid, b, desc in dets:
                        if tid != p.track_id and seat_overlap(b, p.box) < 0.25:
                            p.not_me[tid] = desc if desc is not None else NO_DESC
                debug_rows.append([uidx, fidx, round(t, 2), p.name, raw[pi], p.track_id, sim_dbg])

            # --- 3) debounce + cronometru
            for pi, p in enumerate(people):
                r = raw[pi]
                if not p.hist and (p.hidden or not init_done):
                    r = p.state          # birou inca neidentificat / persoana ascunsa: nu decidem nimic
                at_now, at_before = r == AT_DESK, p.state == AT_DESK
                if r == p.state:
                    p.candidate, p.candidate_count = r, 0
                else:
                    # "plecat" vs "la birou": comparam doar prezenta (rosu/galben conteaza la fel)
                    if p.candidate is not None and (p.candidate == AT_DESK) == at_now:
                        p.candidate_count += 1
                    else:
                        p.candidate, p.candidate_count, p.candidate_t = r, 1, t
                    need = need_return if at_now else need_leave
                    # trecerea ROSU <-> GALBEN nu afecteaza cronometrul, deci e imediata
                    both_away = not at_now and not at_before
                    if both_away or p.candidate_count >= need:
                        t_change = t if both_away else p.candidate_t   # momentul real al schimbarii
                        if at_before and not at_now:
                            p.away_start = t_change
                        elif not at_before and at_now:
                            dur = t_change - p.away_start
                            p.absences.append((round(p.away_start, 2), round(t_change, 2), round(dur, 2)))
                            p.away_total += dur
                            p.away_start = None
                        events.append((round(t_change, 2), p.name, p.state, r))
                        p.state = r
                        p.candidate_count = 0
                p.timeline.append((t, p.state))

            # --- 4) ce desenam
            overlays = []
            for p in people:
                if not p.hist and p.hidden:
                    overlays.append((p.seat, GREEN, f"{p.name} la birou (ascuns)"))
                elif not p.hist and p.state == AT_DESK:
                    overlays.append((p.seat, GRAY, f"{p.name} ?"))
                elif p.state == AT_DESK:
                    box = p.box if p.box is not None and raw[people.index(p)] == AT_DESK else p.seat
                    overlays.append((box, GREEN, f"{p.name} la birou"))
                elif p.state == AWAY and p.box is not None:
                    overlays.append((p.box, RED, f"{p.name} plecat"))
                else:
                    overlays.append((p.seat, YELLOW, f"{p.name} lipsa"))

            if uidx % nf(5.0) == 0:
                print(f"cadru {fidx}/{n_total}  ({t:5.1f}s)  " +
                      "  ".join(f"{p.name}:{p.state[:6]}" for p in people), flush=True)

        out = cv2.resize(frame, out_size, interpolation=cv2.INTER_CUBIC) if oscale > 1 else frame.copy()
        for box, color, label in overlays:
            p = next(pp for pp in people if label.startswith(pp.name + " "))
            if color in (RED, YELLOW):
                label += f" {p.away_now(t):.1f}s"
            draw_box(out, [v * oscale for v in box], color, label)
        draw_hud(out, people, t)
        writer.write(out)

        if not args.no_show:
            cv2.imshow(WINDOW, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):   # q / ESC: opreste mai devreme, dar salveaza raportul
                print("Oprit de utilizator.")
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # fereastra inchisa cu X
                print("Fereastra inchisa.")
                break

    t_end = fidx / fps
    if cache_dirty and not cache["complete"]:
        cache["complete"] = reached_end
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)
    cap.release()
    writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    # absente inca deschise la final
    for p in people:
        if p.away_start is not None:
            p.absences.append((round(p.away_start, 2), None, round(t_end - p.away_start, 2)))
            p.away_total += t_end - p.away_start
            p.away_start = None

    with open(os.path.join(args.out, "absences.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["persoana", "plecare_s", "revenire_s", "durata_s"])
        for p in people:
            for a in p.absences:
                w.writerow([p.name, a[0], a[1] if a[1] is not None else "nu a revenit", a[2]])

    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["persoana", "nr_absente", "timp_total_absent_s", "procent_absent"])
        for p in people:
            w.writerow([p.name, len(p.absences), round(p.away_total, 2), round(100 * p.away_total / t_end, 1)])

    with open(os.path.join(args.out, "debug_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cadru_unic", "cadru", "t", "persoana", "stare_bruta", "track_id", "reid_sim"])
        w.writerows(debug_rows)

    plot_timeline(people, t_end, os.path.join(args.out, "timeline.png"))
    write_report(people, events, t_end, args, os.path.join(args.out, "raport.txt"))

    print("\nRezumat:")
    for p in people:
        print(f"  {p.name}: {len(p.absences)} absente, total {p.away_total:.1f}s")
    print(f"Rezultate in: {os.path.abspath(args.out)}")


def state_durations(timeline, t0, t1):
    """Cate secunde a stat persoana in fiecare stare in intervalul [t0, t1]."""
    out = {AT_DESK: 0.0, AWAY: 0.0, GONE: 0.0}
    tl = timeline + [(t1, timeline[-1][1])]
    for (a, s), (b, _) in zip(tl[:-1], tl[1:]):
        lo, hi = max(a, t0), min(b, t1)
        if hi > lo:
            out[s] += hi - lo
    return out


def write_report(people, events, t_end, args, path):
    """Raport text cu tot ce s-a afisat live pe video."""
    import datetime
    L = []
    L.append("RAPORT - PREZENTA LA BIROU (people tracking)")
    L.append("=" * 60)
    L.append(f"Generat:        {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    L.append(f"Video:          {args.video}")
    L.append(f"Durata analizata: {t_end:.1f} s (timp video)")
    L.append(f"Model / tracker:  {args.model} / {args.tracker}")
    L.append("")
    L.append("Legenda: VERDE = la birou, ROSU = plecat dar in cadru, GALBEN = in afara cadrului")
    L.append("")
    L.append("REZUMAT PE PERSOANA")
    L.append("-" * 60)
    L.append(f"{'Pers.':<6}{'Absente':>8}{'Total absent':>14}{'% absent':>10}{'rosu':>9}{'galben':>9}")
    for p in people:
        d = state_durations(p.timeline, 0, t_end)
        L.append(f"{p.name:<6}{len(p.absences):>8}{p.away_total:>13.1f}s{100 * p.away_total / t_end:>9.1f}%"
                 f"{d[AWAY]:>8.1f}s{d[GONE]:>8.1f}s")
    L.append("")
    L.append("ABSENTE DETALIATE")
    L.append("-" * 60)
    for p in people:
        L.append(f"{p.name}:")
        if not p.absences:
            L.append("   nicio absenta - a stat la birou tot timpul")
        for i, (a, b, dur) in enumerate(p.absences, 1):
            d = state_durations(p.timeline, a, b if b is not None else t_end)
            ret = f"revenit la {b:.1f}s" if b is not None else "nu a revenit pana la final"
            L.append(f"   {i}. plecat la {a:.1f}s, {ret}  ->  {dur:.1f}s "
                     f"(in cadru {d[AWAY]:.1f}s, in afara cadrului {d[GONE]:.1f}s)")
    L.append("")
    L.append("JURNAL SCHIMBARI DE STARE (in ordinea din video)")
    L.append("-" * 60)
    if not events:
        L.append("   nicio schimbare")
    for t, name, old, new in events:
        L.append(f"   {t:7.1f}s  {name}: {old} -> {new}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def plot_timeline(people, t_end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {AT_DESK: "#2e9e44", AWAY: "#d62728", GONE: "#f2c200"}
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(people) + 1.5))
    for i, p in enumerate(people):
        tl = p.timeline + [(t_end, p.timeline[-1][1])]
        for (t0, s), (t1, _) in zip(tl[:-1], tl[1:]):
            ax.broken_barh([(t0, t1 - t0)], (i - 0.35, 0.7), color=colors[s])
    ax.set_yticks(range(len(people)))
    ax.set_yticklabels([p.name for p in people])
    ax.invert_yaxis()
    ax.set_xlim(0, t_end)
    ax.set_xlabel("timp in video (s)")
    ax.set_title("Prezenta la birou")
    ax.legend(handles=[Patch(color=c, label=s.lower()) for s, c in colors.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
