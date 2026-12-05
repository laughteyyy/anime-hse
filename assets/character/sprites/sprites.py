"""Potong gambar pasangan (2 atau 3 panel) jadi sprite PNG transparan yang sejajar + laporan QA.
Pakai: python3 sprites.py <file.jpg> <nama>   -> assets/char/<nama>_closed|open|blink.png
Otomatis: label di atas (kalau ada), celah antar-panel (bukan tebakan tengah gambar), buang noda kecil."""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi

STATES = {2: ["closed", "open"], 3: ["closed", "open", "blink"]}

def segments(flags, min_gap):
    idx = np.where(flags)[0]; out = []; s = p = idx[0]
    for i in idx[1:]:
        if i - p > min_gap: out.append((s, p)); s = i
        p = i
    out.append((s, p)); return out

def remove_white(rgb, thr=236):
    a = np.asarray(rgb).astype(np.int16)
    lab, _ = ndi.label(a.min(2) >= thr)
    border = (set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])) - {0}
    bg = ndi.binary_dilation(np.isin(lab, list(border)), iterations=1)
    al = ndi.gaussian_filter((~bg).astype(np.float32), 0.8)
    return Image.fromarray(np.dstack([np.asarray(rgb), (al*255).astype(np.uint8)]), "RGBA")


def patch_face(A, B):
    """A=closed, B=state lain (RGBA int, sudah sejajar). Kembalikan B' = A dengan HANYA area wajah diganti dari B -> badan/helm/tangan identik, tanpa jitter."""
    h, w = A.shape[:2]
    al = A[:, :, 3] > 128
    top = al[:int(h*.25)]; rw = top.sum(1); hw = int(rw.max())                  # lebar helm = baris terlebar di 25% atas
    ys0 = np.where(al.any(1))[0][0]; hx = np.where(top[rw > 0.6*hw].any(0))[0]; xa, xb = hx.min(), hx.max()
    y0, y1 = int(ys0 + 0.38*hw), int(ys0 + 1.08*hw)                              # zona wajah: bawah brim sampai dagu
    d = np.abs(A[:, :, :3]-B[:, :, :3]).sum(2) * ((A[:, :, 3] > 128) | (B[:, :, 3] > 128))
    zone = np.zeros_like(d, bool); zone[y0:y1, xa:xb+1] = True
    m = (d > 120) & zone
    lab, n = ndi.label(ndi.binary_dilation(m, iterations=3))
    keep = [i+1 for i in range(n) if (m & (lab == i+1)).sum() >= 40]
    m = np.isin(lab, keep) & zone
    yy, xx = np.where(m); pad = int(0.05*hw)
    bx0, bx1, by0, by1 = max(xx.min()-pad, xa), min(xx.max()+pad, xb), max(yy.min()-pad, y0), min(yy.max()+pad, y1)
    mask = np.zeros((h, w), np.float32); mask[by0:by1+1, bx0:bx1+1] = 1
    mask = ndi.gaussian_filter(mask, max(2, 0.025*hw))[:, :, None]
    out = A*(1-mask) + B*mask
    return np.clip(out, 0, 255).astype(np.uint8), (bx0, by0, bx1, by1, hw)

def cut(src, name):
    im = Image.open(src).convert("RGB"); a = np.asarray(im).astype(int); H, W = a.shape[:2]
    nw = a.min(2) < 236
    lab, n = ndi.label(nw, structure=np.ones((3, 3)))                  # buang noda kecil (<300px)
    sizes = ndi.sum(nw, lab, range(1, n+1)); nw = np.isin(lab, [i+1 for i, s in enumerate(sizes) if s >= 300])
    rows = segments(nw.any(1), 5)
    ch = max(rows, key=lambda r: r[1]-r[0])                           # karakter = blok baris terpanjang
    has_label = ch[0] > 0.03*H                                         # semua yang di atasnya = label (bisa 2 baris)
    label_end = ch[0]-1 if has_label else -1
    body = nw.copy(); body[:label_end+1] = False
    cols = segments(body.any(0), 20); n = len(cols)
    assert n in STATES, f"terdeteksi {n} panel (harus 2 atau 3)"
    ys, xs = np.where(body)
    rep = {"panel": n, "label": bool(has_label), "res": f"{W}x{H}",
           "margin_kiri": int(xs.min()), "margin_kanan": int(W-1-xs.max()), "margin_bawah": int(H-1-ys.max()),
           "celah_antarpanel": [int(cols[i+1][0]-cols[i][1]-1) for i in range(n-1)]}
    cuts = [0] + [(cols[i][1]+cols[i+1][0])//2 for i in range(n-1)] + [W]
    sp = {}
    for i, st in enumerate(STATES[n]):
        rg = remove_white(im.crop((cuts[i], label_end+1, cuts[i+1], H)))
        al = np.asarray(rg)[:, :, 3]; yy, xx = np.where(al > 40)
        sp[st] = (rg, (xx.min(), yy.min(), xx.max(), yy.max()))
    w = max(b[2]-b[0] for _, b in sp.values()) + 1; h = max(b[3]-b[1] for _, b in sp.values()) + 1
    base = None; out = {}
    for st, (rg, b) in sp.items():
        c = rg.crop((b[0], b[1], b[0]+w, b[1]+h)); hh = int(h*.22)
        if base is None: base = np.asarray(c)[:hh, :, :3].astype(float).mean(2); rep["galat_helm"] = {}
        else:
            g = np.asarray(rg)[:, :, :3].astype(float).mean(2)
            def err(dx, dy, f=1):                                    # galat region helm untuk geser (dx,dy)
                x0, y0 = b[0]+dx, b[1]+dy
                if x0 < 0 or y0 < 0 or x0+w > g.shape[1] or y0+hh > g.shape[0]: return 1e9
                return np.abs(base[::f, ::f] - g[y0:y0+hh:f, x0:x0+w:f][:base[::f, ::f].shape[0], :base[::f, ::f].shape[1]]).mean()
            R = max(8, int(w*0.08)); bc = min(((err(dx, dy, 4), dx, dy) for dy in range(-R, R+1, 4) for dx in range(-R, R+1, 4)))   # kasar
            best = min(((err(dx, dy), dx, dy) for dy in range(bc[2]-4, bc[2]+5) for dx in range(bc[1]-4, bc[1]+5)))              # halus
            c = rg.crop((b[0]+best[1], b[1]+best[2], b[0]+best[1]+w, b[1]+best[2]+h))
            rep["galat_helm"][st] = (round(float(best[0]), 2), int(best[1]), int(best[2]))
        c.save(f"assets/char/{name}_{st}.png"); out[st] = np.asarray(c).astype(int)
    k = list(out)
    rep["wajah_patch"] = {}
    for st in k[1:]:                                        # simpan versi mentah, lalu ganti dengan versi patch-wajah
        Image.fromarray(out[st].astype(np.uint8), "RGBA").save(f"build/raw/{name}_{st}.png")
        pa, box = patch_face(out[k[0]], out[st]); out[st] = pa.astype(int)
        Image.fromarray(pa, "RGBA").save(f"assets/char/{name}_{st}.png")
        rep["wajah_patch"][st] = tuple(int(v) for v in box)
    rep["ukuran_sprite"] = (int(w), int(h))
    rep["beda_badan_persen"] = {s: round(100*float(((np.abs(out[k[0]][:, :, :3]-out[s][:, :, :3]).sum(2)*(out[k[0]][:, :, 3] > 128))[int(h*.55):] > 120).mean()), 2) for s in k[1:]}
    return rep

if __name__ == "__main__":
    print(sys.argv[2], cut(sys.argv[1], sys.argv[2]))
