"""Exact optimal 4x4 sliding 15-puzzle solver.

Uses strictly admissible, consistent heuristics:
  h(s) = max(PDB_555(s), PDB_555(mirror(s)), WD(s))
with three precomputed 5-tile additive pattern databases (direct 20-bit indexing)
and the exact 24,964-state Walking Distance (WD) transition graph loaded from
pdb.txt. Search is exact bucketed A* with consistent-heuristic optimality.
"""

import binascii
import os
import struct
import zlib

GOAL = 0
for _p in range(15):
    GOAL |= (_p + 1) << (_p * 4)

_RP = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
_RT = tuple(0 if _t == 0 else _RP[_t - 1] + 1 for _t in range(16))
_GR = tuple((_t - 1) // 4 if _t else 0 for _t in range(16))
_GC = tuple((_t - 1) % 4 if _t else 0 for _t in range(16))

_G0 = (1, 2, 3, 5, 6)
_G1 = (4, 7, 8, 11, 12)
_G2 = (9, 10, 13, 14, 15)

_T_GRP = [0] * 16
_T_SH = [0] * 16
for _gi, _g in enumerate((_G0, _G1, _G2)):
    for _si, _t in enumerate(_g):
        _T_GRP[_t] = _gi
        _T_SH[_t] = (4 - _si) * 4
_MT_GRP = tuple(_T_GRP[_RT[_t]] for _t in range(16))
_MT_SH = tuple(_T_SH[_RT[_t]] for _t in range(16))
_T_GRP = tuple(_T_GRP)
_T_SH = tuple(_T_SH)

# Precompute moves per blank position z:
# (nb, sh_nb, mask_nb, sh_d, is_rsh, dt, nb_xor_z, m_xor) where dt: 0=up, 1=down, 2=left, 3=right
_MOV = []
for _z in range(16):
    _r, _c = divmod(_z, 4)
    _mz = _RP[_z]
    _m = []
    if _r > 0:
        _nb = _z - 4
        _m.append((_nb, _nb * 4, 15 << (_nb * 4), 16, False, 0, _nb ^ _z, _RP[_nb] ^ _mz))
    if _r < 3:
        _nb = _z + 4
        _m.append((_nb, _nb * 4, 15 << (_nb * 4), 16, True, 1, _nb ^ _z, _RP[_nb] ^ _mz))
    if _c > 0:
        _nb = _z - 1
        _m.append((_nb, _nb * 4, 15 << (_nb * 4), 4, False, 2, _nb ^ _z, _RP[_nb] ^ _mz))
    if _c < 3:
        _nb = _z + 1
        _m.append((_nb, _nb * 4, 15 << (_nb * 4), 4, True, 3, _nb ^ _z, _RP[_nb] ^ _mz))
    _MOV.append(tuple(_m))
_MOV = tuple(_MOV)

_WD_N = 24964


def _load_tables():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "pdb.txt"), "rb") as f:
        lines = f.read().splitlines()
    a2b = binascii.a2b_base64
    dec = zlib.decompress
    t0 = dec(a2b(lines[0]))
    t1 = dec(a2b(lines[1]))
    t2 = dec(a2b(lines[2]))
    wd_raw = dec(a2b(lines[3]))

    n = _WD_N
    wd_d = wd_raw[:n]
    off = n
    # up_lo (4*n), up_hi (4*n), dn_lo (4*n), dn_hi (4*n), keys (7*n)
    up_lo = wd_raw[off : off + 4 * n]
    off += 4 * n
    up_hi = wd_raw[off : off + 4 * n]
    off += 4 * n
    dn_lo = wd_raw[off : off + 4 * n]
    off += 4 * n
    dn_hi = wd_raw[off : off + 4 * n]
    off += 4 * n
    kb = wd_raw[off : off + 7 * n]

    # Reconstruct fast transition tuples in C using bytearray slice-assignment + struct.unpack
    wd_up = []
    wd_dn = []
    unpack_h = struct.Struct(f"<{n}H").unpack
    buf = bytearray(2 * n)
    for c in range(4):
        s = c * n
        e = s + n
        buf[0::2] = up_lo[s:e]
        buf[1::2] = up_hi[s:e]
        wd_up.append(unpack_h(buf))
        buf[0::2] = dn_lo[s:e]
        buf[1::2] = dn_hi[s:e]
        wd_dn.append(unpack_h(buf))

    wup_c = tuple(wd_up[_GC[t]] for t in range(16))
    wdn_c = tuple(wd_dn[_GC[t]] for t in range(16))
    wup_r = tuple(wd_up[_GR[t]] for t in range(16))
    wdn_r = tuple(wd_dn[_GR[t]] for t in range(16))
    return t0, t1, t2, wd_d, wup_r, wdn_r, wup_c, wdn_c, kb


def _wd_pack_key(counts, br):
    k = br
    sh = 2
    for row in counts:
        for v in row:
            k |= v << sh
            sh += 3
    return k


def _find_wd_ids(targets, kb):
    """Map a small list of packed 50-bit WD keys to their indices in kb (7 byte planes)."""
    n = _WD_N
    # Pack 7 bytes per target for fast bytes comparison
    need = {}
    for k in targets:
        if k not in need:
            need[k] = [
                k & 255,
                (k >> 8) & 255,
                (k >> 16) & 255,
                (k >> 24) & 255,
                (k >> 32) & 255,
                (k >> 40) & 255,
                (k >> 48) & 255,
            ]
    # Group needed keys by byte 0 -> fast scan!
    p0 = kb[:n]
    p1 = kb[n : 2 * n]
    p2 = kb[2 * n : 3 * n]
    p3 = kb[3 * n : 4 * n]
    p4 = kb[4 * n : 5 * n]
    p5 = kb[5 * n : 6 * n]
    p6 = kb[6 * n : 7 * n]
    by_b0 = {}
    for k, bs in need.items():
        by_b0.setdefault(bs[0], []).append((k, bs[1], bs[2], bs[3], bs[4], bs[5], bs[6]))
    found = {}
    rem = len(need)
    for b0, cands in by_b0.items():
        pos = p0.find(b0)
        while pos != -1:
            v1 = p1[pos]
            for k, c1, c2, c3, c4, c5, c6 in cands:
                if v1 == c1 and p2[pos] == c2 and p3[pos] == c3 and p4[pos] == c4 and p5[pos] == c5 and p6[pos] == c6:
                    found[k] = pos
                    rem -= 1
                    if rem == 0:
                        return found
                    break
            pos = p0.find(b0, pos + 1)
    return found


def solve_board(b, wr, wc, t0, t1, t2, wd_d, wup_r, wdn_r, wup_c, wdn_c):
    s0 = 0
    for p, t in enumerate(b):
        s0 |= t << (p * 4)
    if s0 == GOAL:
        return 0
    z0 = b.index(0)

    rp = _RP
    rt = _RT
    pos = [0] * 16
    mpos = [0] * 16
    for p, t in enumerate(b):
        pos[t] = p
        mpos[rt[t]] = rp[p]

    gp0 = (pos[1] << 16) | (pos[2] << 12) | (pos[3] << 8) | (pos[5] << 4) | pos[6]
    gp1 = (pos[4] << 16) | (pos[7] << 12) | (pos[8] << 8) | (pos[11] << 4) | pos[12]
    gp2 = (pos[9] << 16) | (pos[10] << 12) | (pos[13] << 8) | (pos[14] << 4) | pos[15]
    h0 = t0[gp0]
    h1 = t1[gp1]
    h2 = t2[gp2]
    hp = h0 + h1 + h2

    mgp0 = (mpos[1] << 16) | (mpos[2] << 12) | (mpos[3] << 8) | (mpos[5] << 4) | mpos[6]
    mgp1 = (mpos[4] << 16) | (mpos[7] << 12) | (mpos[8] << 8) | (mpos[11] << 4) | mpos[12]
    mgp2 = (mpos[9] << 16) | (mpos[10] << 12) | (mpos[13] << 8) | (mpos[14] << 4) | mpos[15]
    mh0 = t0[mgp0]
    mh1 = t1[mgp1]
    mh2 = t2[mgp2]
    hm = mh0 + mh1 + mh2

    hw = wd_d[wr] + wd_d[wc]
    h_init = hp if hp >= hm else hm
    if hw > h_init:
        h_init = hw

    # Bucketed exact A* with consistent heuristic h = max(PDB, PDB_mirror, WD).
    # Within the active f-bucket, expand nodes with g <= 6 first, then highest g.
    best_g = {s0: 0}
    bg_get = best_g.get
    early = [[] for _ in range(84)]
    deep = [None] * 84
    max_g = [0] * 84
    early[h_init].append(
        (s0, z0, -1, 0, gp0, gp1, gp2, h0, h1, h2, mgp0, mgp1, mgp2, mh0, mh1, mh2, wr, wc)
    )
    cur_f = h_init

    tg = _T_GRP
    ts = _T_SH
    mtg = _MT_GRP
    mts = _MT_SH
    mov = _MOV
    goal = GOAL
    bg = best_g
    _wd_d = wd_d

    while True:
        ef = early[cur_f]
        if ef:
            s, z, pz, g, gp0, gp1, gp2, h0, h1, h2, mgp0, mgp1, mgp2, mh0, mh1, mh2, wr, wc = ef.pop()
        else:
            df = deep[cur_f]
            if df is None:
                cur_f += 2
                continue
            mg = max_g[cur_f]
            while mg > 6 and not df[mg]:
                mg -= 1
            if mg <= 6:
                cur_f += 2
                continue
            max_g[cur_f] = mg
            s, z, pz, g, gp0, gp1, gp2, h0, h1, h2, mgp0, mgp1, mgp2, mh0, mh1, mh2, wr, wc = df[mg].pop()
        if g != bg[s]:
            continue
        ng = g + 1
        for nb, sh_nb, mask_nb, sh_d, is_rsh, dt, xz, mxz in mov[z]:
            if nb == pz:
                continue
            bits = s & mask_nb
            ns = s ^ bits ^ (bits >> sh_d if is_rsh else bits << sh_d)
            if ns == goal and ng == cur_f:
                return ng
            if bg_get(ns, 99) <= ng:
                continue
            t = bits >> sh_nb
            grp = tg[t]
            x = xz << ts[t]
            if grp == 0:
                ngp0 = gp0 ^ x
                ngp1 = gp1
                ngp2 = gp2
                nh0 = t0[ngp0]
                nh1 = h1
                nh2 = h2
            elif grp == 1:
                ngp0 = gp0
                ngp1 = gp1 ^ x
                ngp2 = gp2
                nh0 = h0
                nh1 = t1[ngp1]
                nh2 = h2
            else:
                ngp0 = gp0
                ngp1 = gp1
                ngp2 = gp2 ^ x
                nh0 = h0
                nh1 = h1
                nh2 = t2[ngp2]
            nh = nh0 + nh1 + nh2

            mgrp = mtg[t]
            mx = mxz << mts[t]
            if mgrp == 0:
                nmgp0 = mgp0 ^ mx
                nmgp1 = mgp1
                nmgp2 = mgp2
                nmh0 = t0[nmgp0]
                nmh1 = mh1
                nmh2 = mh2
            elif mgrp == 1:
                nmgp0 = mgp0
                nmgp1 = mgp1 ^ mx
                nmgp2 = mgp2
                nmh0 = mh0
                nmh1 = t1[nmgp1]
                nmh2 = mh2
            else:
                nmgp0 = mgp0
                nmgp1 = mgp1
                nmgp2 = mgp2 ^ mx
                nmh0 = mh0
                nmh1 = mh1
                nmh2 = t2[nmgp2]
            nhb = nmh0 + nmh1 + nmh2
            if nhb > nh:
                nh = nhb

            if dt == 0:
                nwr = wup_r[t][wr]
                nwc = wc
            elif dt == 1:
                nwr = wdn_r[t][wr]
                nwc = wc
            elif dt == 2:
                nwr = wr
                nwc = wup_c[t][wc]
            else:
                nwr = wr
                nwc = wdn_c[t][wc]
            nhw = _wd_d[nwr] + _wd_d[nwc]
            if nhw > nh:
                nh = nhw

            nf = ng + nh
            bg[ns] = ng
            nn = (ns, nb, z, ng, ngp0, ngp1, ngp2, nh0, nh1, nh2, nmgp0, nmgp1, nmgp2, nmh0, nmh1, nmh2, nwr, nwc)
            if ng <= 6:
                early[nf].append(nn)
            else:
                df_n = deep[nf]
                if df_n is None:
                    df_n = [[] for _ in range(nf + 1)]
                    deep[nf] = df_n
                df_n[ng].append(nn)
                if ng > max_g[nf]:
                    max_g[nf] = ng


def main():
    in_dir = "/input"
    out_dir = "/output"
    files = os.listdir(in_dir)
    if len(files) != 1:
        raise RuntimeError(f"Expected 1 file in {in_dir}, got {files!r}")
    in_name = files[0]
    in_path = os.path.join(in_dir, in_name)
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    out_path = os.path.join(out_dir, stem + ".out")

    with open(in_path, "r", encoding="utf-8") as f:
        nums = [int(tok) for tok in f.read().split()]
    n_boards = len(nums) // 16
    boards = [tuple(nums[i * 16 : (i + 1) * 16]) for i in range(n_boards)]

    t0, t1, t2, wd_d, wup_r, wdn_r, wup_c, wdn_c, kb = _load_tables()

    # Compute packed WD keys for all boards and locate their indices in a single pass
    board_keys = []
    targets = []
    for b in boards:
        rows = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        cols = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        br = bc = 0
        for p, t in enumerate(b):
            r, c = divmod(p, 4)
            if t == 0:
                br, bc = r, c
            else:
                rows[r][_GR[t]] += 1
                cols[c][_GC[t]] += 1
        kr = _wd_pack_key(rows, br)
        kc = _wd_pack_key(cols, bc)
        board_keys.append((kr, kc))
        targets.append(kr)
        targets.append(kc)

    wd_map = _find_wd_ids(targets, kb)

    answers = []
    for b, (kr, kc) in zip(boards, board_keys):
        answers.append(str(solve_board(b, wd_map[kr], wd_map[kc], t0, t1, t2, wd_d, wup_r, wdn_r, wup_c, wdn_c)))

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
