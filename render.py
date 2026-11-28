"""Chameleon-catches-fly explainer: numpy ray tracer -> ffmpeg MP4 (1080x1920, 30fps, 15s).
Usage: python render.py [--test SECONDS]  (test writes single PNG frames)"""
import sys, os, subprocess, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, OW, OH, FPS, DUR = 540, 960, 1080, 1920, 30, 15.0  # trace at half res, upscale
import shutil
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FONT = ImageFont.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Poppins-Bold.ttf"), 84)
YEL = np.array([1.0, 0.839, 0.0])  # #FFD600
v = lambda *a: np.array(a, float)
nrm = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ramp = lambda t, a, b: sm((t - a) / (b - a))

KEY, FILL = nrm(v(0.6, 0.9, 0.55)), nrm(v(-0.8, 0.4, 0.6))
FLOOR_Y = -1.6
MOUTH, FLY0 = v(1.78, 0.6, 0.0), v(3.65, 0.95, 0.0)

# ---------- timeline ----------
def tongue_ext(t):  # 0 = in mouth, 1 = at fly
    if t < 8.3: return 0.0
    if t < 9.7: return float(ramp(t, 8.3, 9.7))
    if t < 11.9: return 1.0
    return float(1 - ramp(t, 11.9, 13.7))

def xray(t): return float(ramp(t, 4.0, 4.6) * (1 - ramp(t, 8.2, 8.8)))

def fly_pos(t):
    if t < 9.7: return FLY0 + 0.03 * v(math.sin(t * 7), math.sin(t * 11), math.sin(t * 5))
    return MOUTH + tongue_ext(t) * (FLY0 - MOUTH) + v(0.0, 0.0, 0.0)

# (start, end, group) highlights; (start,end,text) captions
HL = [(0.0, 2.0, "cham"), (2.0, 3.0, "eye"), (3.0, 4.0, "fly"), (4.0, 6.0, "hyoid"), (6.0, 8.0, "tongue"), (10.0, 12.0, "tip")]
CAP = [(0, 1, "Meet Cam the"), (1, 2, "chameleon"), (2, 3, "His eye locks on"), (3, 4, "a buzzing fly"),
       (4, 5, "Inside: a bone"), (5, 6, "launch rod"), (6, 7, "Elastic tongue"), (7, 8, "loads energy"),
       (8, 9, "SNAP! in 0.07"), (9, 10, "seconds"), (10, 11, "Sticky tip"), (11, 12, "grabs it"),
       (12, 13, "and reels it"), (13, 14, "right back"), (14, 15, "Lunch served!")]

# camera keyframes: time, position, target  (Catmull-Rom => continuous floating motion)
CK = [(0.0, v(1.6, 2.6, 10.5), v(0.1, 0.1, 0)), (2.0, v(2.6, 1.8, 6.5), v(0.6, 0.4, 0)),
      (2.8, v(2.3, 1.45, 2.3), v(1.2, 0.95, 0.35)), (3.6, v(4.2, 1.3, 2.6), v(3.4, 0.95, 0)),
      (4.6, v(2.2, 1.1, 2.6), v(1.25, 0.65, 0)), (6.4, v(2.5, 1.9, 2.0), v(1.3, 0.62, 0)),
      (8.3, v(2.0, 1.4, 3.4), v(2.0, 0.7, 0)), (9.7, v(3.3, 1.3, 3.0), v(3.2, 0.85, 0)),
      (11.3, v(4.0, 1.2, 1.7), v(3.6, 0.95, 0)), (13.4, v(1.8, 2.2, 8.4), v(0.8, 0.2, 0)),
      (15.0, v(-0.8, 2.4, 8.4), v(0.4, 0.2, 0))]

def cam_at(t):
    ts = [k[0] for k in CK]
    i = max(0, min(len(CK) - 2, np.searchsorted(ts, t) - 1))
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    def cr(j):
        p = [CK[max(0, min(len(CK) - 1, i + k))][j] for k in (-1, 0, 1, 2)]
        return 0.5 * (2 * p[1] + (-p[0] + p[2]) * u + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * u * u
                      + (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * u ** 3)
    drift = 0.05 * v(math.sin(t * 0.9), math.sin(t * 1.3), math.cos(t * 0.7))  # never static
    return cr(1) + drift, cr(2)

# ---------- scene ----------
GREEN, BELLY, PINK, BONE = v(0.16, 0.72, 0.22), v(0.85, 0.82, 0.25), v(0.98, 0.42, 0.55), v(0.93, 0.92, 0.88)
def scene(t):
    """list of (center, radii, color, group, material) ; material: 'skin','shell','solid','fly','wing'"""
    O = []
    s, xr = tongue_ext(t), xray(t)
    skin = "shell" if xr > 0 else "skin"
    for x, y, r in [(-1.1, 0.55, 0.42), (-0.6, 0.62, 0.55), (-0.05, 0.66, 0.6), (0.45, 0.68, 0.55), (0.85, 0.72, 0.45)]:
        O.append((v(x, y, 0), v(r * 1.05, r, r * 0.62), GREEN, "cham", skin))
    O.append((v(0.0, 0.95, 0), v(1.05, 0.12, 0.12), v(0.1, 0.55, 0.18), "cham", skin))  # dorsal crest
    O.append((v(1.2, 0.78, 0), v(0.48, 0.4, 0.36), GREEN, "cham", skin))  # head
    O.append((v(1.0, 1.12, 0), v(0.42, 0.25, 0.14), v(0.12, 0.6, 0.2), "cham", skin))  # casque
    O.append((v(1.58, 0.68, 0), v(0.25, 0.18, 0.22), GREEN, "cham", skin))  # snout
    jaw = 0.12 * ramp(t, 8.0, 8.3) * (1 - ramp(t, 13.8, 14.3))
    O.append((v(1.45, 0.5 - jaw, 0), v(0.38, 0.12, 0.26), BELLY, "cham", skin))  # lower jaw
    # eyes: turret + pupil aimed at the fly once locked
    tgt = fly_pos(t)
    for zs in (1, -1):
        ec = v(1.32, 0.92, 0.3 * zs)
        idle = nrm(v(0.2, 0.3, zs))
        g = nrm(idle + (nrm(tgt - ec) - idle) * ramp(t, 2.1, 2.7))
        O.append((ec, v(0.19, 0.19, 0.19), v(0.2, 0.75, 0.25), "eye", "solid"))
        O.append((ec + g * 0.15, v(0.065, 0.065, 0.065), v(0.03, 0.03, 0.03), "eye", "solid"))
    for x in (0.45, -0.75):  # legs gripping the branch
        for zs in (1, -1):
            O.append((v(x, 0.25, 0.28 * zs), v(0.12, 0.3, 0.12), GREEN, "cham", skin))
            O.append((v(x + 0.05, 0.0, 0.2 * zs), v(0.12, 0.07, 0.1), BELLY, "cham", skin))
    for k in range(12):  # prehensile tail curling below the branch
        a = k / 11 * 4.2
        rr = 0.55 * (1 - k / 16)
        O.append((v(-1.55 - 0.35 * math.sin(a) * (1 - k / 20), 0.15 - 0.45 * (1 - math.cos(a)) * 0.6, 0),
                  v(0.2 * (1 - k / 14), 0.2 * (1 - k / 14), 0.16 * (1 - k / 14)), GREEN, "cham", skin))
    # internals (visible through X-ray): hyoid bone + bunched tongue sleeve
    if s < 0.05:
        O.append((v(1.3, 0.55, 0), v(0.38, 0.045, 0.045), BONE, "hyoid", "solid"))
        load = ramp(t, 6.0, 7.6)
        for k in range(7):
            x = 1.08 + k * (0.075 - 0.02 * load)
            O.append((v(x, 0.55, 0), v(0.03, 0.1, 0.1), PINK if k % 2 else v(0.85, 0.2, 0.3), "tongue", "solid"))
    else:  # fired tongue: chain from mouth to sticky tip
        tip = MOUTH + s * (FLY0 - MOUTH)
        n = 18
        for k in range(n):
            O.append((MOUTH + (tip - MOUTH) * k / n, v(0.06, 0.06, 0.06), PINK, "tongue", "solid"))
        O.append((tip, v(0.16, 0.13, 0.13), v(0.95, 0.3, 0.45), "tip", "solid"))
    # fly
    fp = fly_pos(t)
    if t < 13.7:
        O.append((fp, v(0.15, 0.09, 0.09), v(0.08, 0.1, 0.16), "fly", "solid"))
        O.append((fp + v(0.13, 0.02, 0), v(0.07, 0.07, 0.08), v(0.75, 0.08, 0.05), "fly", "solid"))
        flap = 0.6 + 0.4 * math.sin(t * 120) if t < 10.2 else 0.15  # wings stop once caught
        for zs in (1, -1):
            O.append((fp + v(-0.04, 0.09, 0.13 * zs), v(0.13, 0.025 + 0.03 * flap, 0.07), v(0.8, 0.88, 0.95), "fly", "wing"))
    return O

def hit_ell(Oo, D, c, r):
    oc, d = (Oo - c) / r, D / r
    a = (d * d).sum(-1); b = 2 * (oc * d).sum(-1); cc = (oc * oc).sum(-1) - 1
    disc = b * b - 4 * a * cc
    sq = np.sqrt(np.maximum(disc, 0))
    t0 = (-b - sq) / (2 * a); t1 = (-b + sq) / (2 * a)
    t = np.where(t0 > 1e-3, t0, t1)
    return np.where((disc > 0) & (t > 1e-3), t, np.inf)

BR_Y, BR_R = -0.1, 0.17
def hit_branch(Oo, D):  # cylinder along x, |x|<3.4
    oy, oz = Oo[..., 1] - BR_Y, Oo[..., 2]
    a = D[..., 1] ** 2 + D[..., 2] ** 2; b = 2 * (oy * D[..., 1] + oz * D[..., 2]); cc = oy * oy + oz * oz - BR_R ** 2
    disc = b * b - 4 * a * cc
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-9)
    x = Oo[..., 0] + t * D[..., 0]
    return np.where((disc > 0) & (t > 1e-3) & (np.abs(x) < 3.4), t, np.inf)

def shade(base, N, P, V, shadow, ao=1.0):
    dk = np.clip((N * KEY).sum(-1), 0, 1); df = np.clip((N * FILL).sum(-1), 0, 1)
    hv = nrm(KEY - V); spec = np.clip((N * hv).sum(-1), 0, 1) ** 40
    rim = (1 - np.clip(-(N * V).sum(-1), 0, 1)) ** 3
    hemi = 0.55 + 0.45 * (N[:, 1] * 0.5 + 0.5)
    c = base * (0.22 * hemi * ao + 0.95 * dk * shadow + 0.3 * df)[:, None] + (0.35 * spec * shadow + 0.25 * rim)[:, None]
    return c

def tex(P, base, grp):  # procedural scales / bark
    if grp in ("cham",):
        sc = np.sin(P[:, 0] * 55) * np.sin(P[:, 1] * 55) * np.sin(P[:, 2] * 55)
        band = 0.12 * np.sin(P[:, 0] * 9)
        return base[None] * (0.9 + 0.1 * sc + band)[:, None] + v(0.06, 0.05, 0)[None] * (band > 0.08)[:, None]
    return np.repeat(base[None], len(P), 0)

def render(t):
    cp, ct = cam_at(t)
    f = nrm(ct - cp); r = nrm(np.cross(f, v(0, 1, 0))); u = np.cross(r, f)
    th = math.tan(math.radians(48) / 2)
    ys, xs = np.mgrid[0:H, 0:W]
    sx = ((xs + 0.5) / W * 2 - 1) * th * W / H; sy = (1 - (ys + 0.5) / H * 2) * th
    D = nrm(f[None, None] + sx[..., None] * r + sy[..., None] * u).reshape(-1, 3)
    n = len(D); O = scene(t); xr = xray(t)
    tbest = np.full(n, np.inf); ibest = np.full(n, -1); tsh = np.full(n, np.inf); ish = np.full(n, -1)
    for i, (c, rr, col, g, m) in enumerate(O):
        th_ = hit_ell(cp, D, c, rr)
        if m == "shell":
            b = th_ < tsh; tsh[b] = th_[b]; ish[b] = i
        else:
            b = th_ < tbest; tbest[b] = th_[b]; ibest[b] = i
    tb = hit_branch(cp, D); b = tb < tbest; tbest[b] = tb[b]; ibest[b] = -2
    tf = np.where(D[:, 1] < 0, (FLOOR_Y - cp[1]) / np.minimum(D[:, 1], -1e-9), np.inf)
    b = tf < tbest; tbest[b] = tf[b]; ibest[b] = -3
    if xr == 0:  # skin opaque: merge shell hits as solid
        b = tsh < tbest; tbest[b] = tsh[b]; ibest[b] = ish[b]
    # background studio sweep
    img = (v(0.80, 0.88, 0.97)[None] * (0.75 + 0.25 * np.clip(D[:, 1] + 0.5, 0, 1))[:, None]).copy()
    gid = np.full(n, "", dtype=object)
    hitm = np.isfinite(tbest); P = cp + D * tbest[:, None]
    # shadows toward key light
    sh = np.ones(n); idx = np.where(hitm)[0]
    So = P[idx] + KEY * 2e-3
    occ = np.zeros(len(idx), bool)
    for (c, rr, col, g, m) in O:
        if m != "wing": occ |= np.isfinite(hit_ell(So, KEY[None], c, rr))
    occ |= np.isfinite(hit_branch(So, np.broadcast_to(KEY, So.shape)))
    sh[idx] = np.where(occ, 0.25, 1.0)
    for i in np.unique(ibest[hitm]):
        m = ibest == i; Pm = P[m]
        if i == -3:
            g = np.sin(Pm[:, 0] * 3.1) * 0.015 + np.sin(Pm[:, 2] * 2.3) * 0.015
            dist = np.hypot(Pm[:, 2], np.maximum(np.abs(Pm[:, 0]) - 1, 0))
            ao = 1 - 0.18 * np.exp(-dist * 0.8)
            base = v(0.9, 0.88, 0.84)[None] + g[:, None]
            img[m] = base * (0.3 + 0.7 * sh[m] * ao)[:, None]
            continue
        if i == -2:
            N = nrm(np.stack([np.zeros(len(Pm)), Pm[:, 1] - BR_Y, Pm[:, 2]], -1))
            ang = np.arctan2(N[:, 2], N[:, 1])
            bark = 0.85 + 0.15 * np.sin(Pm[:, 0] * 18 + np.sin(ang * 6) * 2) * np.sin(ang * 14)
            base = v(0.45, 0.3, 0.18)[None] * bark[:, None]
            img[m] = shade(base, N, Pm, D[m], sh[m]); gid[m] = "branch"; continue
        c, rr, col, g, mat = O[i]
        N = nrm((Pm - c) / rr ** 2)
        base = tex(Pm, col, g)
        cc = shade(base, N, Pm, D[m], sh[m])
        if mat == "wing": cc = 0.45 * cc + 0.55 * img[m]
        img[m] = cc; gid[m] = g
    if xr > 0:  # translucent cyan fresnel shell over interior
        m = tsh < tbest
        for i in np.unique(ish[m]):
            mm = m & (ish == i); c, rr = O[i][0], O[i][1]
            Pm = cp + D[mm] * tsh[mm, None]; N = nrm((Pm - c) / rr ** 2)
            fr = (1 - np.abs((N * D[mm]).sum(-1))) ** 2.5
            skin = shade(tex(Pm, O[i][2], "cham"), N, Pm, D[mm], 1.0)
            glass = img[mm] * 0.75 + v(0.55, 0.95, 1.0)[None] * (0.08 + 0.9 * fr)[:, None]
            img[mm] = skin * (1 - xr) + glass * xr
            gid[mm] = np.where(xr < 0.5, "cham", gid[mm])
    img = np.clip(img, 0, 1) ** (1 / 1.1)
    return img.reshape(H, W, 3), gid.reshape(H, W), (cp, f, r, u, th)

def project(p, cam):
    cp, f, r, u, th = cam; d = p - cp; z = d @ f
    return ((d @ r / z / (th * W / H) + 1) / 2 * OW, (1 - d @ u / z / th) / 2 * OH)

def caption(im, text):
    size = 84
    while FONT.font_variant(size=size).getlength(text) > OW - 320: size -= 4
    fnt = FONT.font_variant(size=size)
    cx, cy = OW / 2, 1344
    sh = Image.new("L", im.size, 0)
    ImageDraw.Draw(sh).text((cx, cy + 5), text, font=fnt, anchor="mm", fill=128, stroke_width=4)
    sh = sh.filter(ImageFilter.GaussianBlur(5))  # 10px blur, 50% black
    im.paste(Image.new("RGB", im.size, 0), (0, 0), sh)
    ImageDraw.Draw(im).text((cx, cy), text, font=fnt, anchor="mm", fill="#FFFFFF", stroke_width=4, stroke_fill="#000000")

def frame(t):
    img, gid, cam = render(t)
    im = Image.fromarray((img * 255).astype(np.uint8)).resize((OW, OH), Image.LANCZOS)
    arr = np.asarray(im).astype(float) / 255
    for a, b, g in HL:  # yellow glow: 0.3s fade in/out
        al = min(ramp(t, a, a + 0.3), 1 - ramp(t, b - 0.3, b)) if a <= t <= b else 0
        if al > 0:
            mk = Image.fromarray(((gid == g) * 255).astype(np.uint8)).resize((OW, OH), Image.BILINEAR)
            bl = np.asarray(mk.filter(ImageFilter.GaussianBlur(16))).astype(float) / 255
            inner = np.asarray(mk).astype(float) / 255
            glow = np.clip(bl * 2.0 - inner, 0, 1)  # bloom around edges only
            arr = arr + YEL * (glow * 0.95 + inner * 0.12)[..., None] * al
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im, "RGBA")
    if 6.0 <= t < 8.3:  # elastic energy rings in X-ray
        x, y = project(v(1.3, 0.55, 0), cam)
        for k in range(3):
            ph = ((t * 1.5 + k / 3) % 1); R = 30 + ph * 140; a = int(220 * (1 - ph) * xray(t))
            d.ellipse([x - R, y - R * 0.6, x + R, y + R * 0.6], outline=(255, 140, 0, a), width=6)
    if 8.3 <= t < 9.7:  # air streaks behind the moving tip
        tip = MOUTH + tongue_ext(t) * (FLY0 - MOUTH)
        for k, dz in enumerate((-0.12, 0, 0.12)):
            x0, y0 = project(tip + v(-0.25, dz * 0.6 + 0.12 * (k - 1), dz), cam)
            x1, y1 = project(tip + v(-0.9, dz * 0.6 + 0.12 * (k - 1), dz), cam)
            d.line([x0, y0, x1, y1], fill=(255, 255, 255, 170), width=5)
    for a, b, txt in CAP:
        if a <= t < b: caption(im, txt)
    return im

if __name__ == "__main__":
    if "--test" in sys.argv:
        for s in sys.argv[sys.argv.index("--test") + 1:]:
            frame(float(s)).save(f"test_{s}.png")
        sys.exit()
    p = subprocess.Popen([FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", "chameleon.mp4"],
                         stdin=subprocess.PIPE)
    for k in range(int(DUR * FPS)):
        p.stdin.write(frame(k / FPS).tobytes())
        if k % 30 == 0: print("frame", k, flush=True)
    p.stdin.close(); p.wait()
